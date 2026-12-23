"""OpenAI-compatible note generation for local or explicitly remote endpoints.

This module owns the connection and sends one request at a time. `note_review` decides
which requests a note needs.
"""

from time import perf_counter
from typing import TYPE_CHECKING

from ..artifacts import Artifact, DiarizedTranscript, StepOutput, Transcript
from ..config import StepConfig
from ..downloads import PreparedStep
from ..notes import format_conversation
from ..telemetry import tracer
from .connection import OpenAIConnection
from .note_review import Answer, ModelRequest, NotePasses, first_request, write_note
from .read_ahead import PromptReader

if TYPE_CHECKING:
    from openai import APIStatusError, OpenAI
    from openai.types.chat import ChatCompletion

DEFAULT_MAX_TOKENS = 2048
_NO_PENALTIES = {
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repeat_penalty": 1.0,
}


class OpenAIChat:
    """Generate notes through Chat Completions, retaining one connection per session."""

    def __init__(self, step: StepConfig, prepared: PreparedStep) -> None:
        """Configure weights, service and note settings without loading resources."""
        self.step = step
        self.connection = OpenAIConnection(step, prepared)
        self.model = str(step.model.settings.get("served_model", step.model.name))
        self.max_tokens = int(step.model.settings.get("max_tokens", DEFAULT_MAX_TOKENS))
        self._reader: PromptReader | None = None
        if step.runtime.settings.get("read_ahead", False):
            self._reader = PromptReader(
                self._post,
                lambda conversation: self._chat(first_request(step, conversation)),
            )

    @property
    def client(self) -> "OpenAI | None":
        """Expose the initialized protocol client, or None before startup."""
        return self.connection.client

    def start(self) -> float:
        """Load/check the configured service once and return initial startup time."""
        started = perf_counter()
        elapsed = self.connection.start()
        if elapsed:
            try:
                self._check_available()
            except ValueError:
                self.close()
                raise
        return perf_counter() - started if elapsed else 0.0

    def _check_available(self) -> None:
        """Verify the selected model ID through the service model inventory."""
        self.connection.check_model(self.model)

    def read_ahead(self, conversation: str) -> None:
        """Start reading a conversation whose words will not change.

        Returns at once. It does nothing before `start` or unless the runtime sets
        `read_ahead`.

        Args:
            conversation: The transcript so far, as `run` will receive its beginning.
        """
        if self._reader is not None and self.client is not None:
            self._reader.offer(conversation)

    def _post(self, path: str, body: dict[str, object]) -> dict[str, object]:
        """Call a llama-server address outside the OpenAI protocol."""
        url = str(self.client.base_url.join(f"/{path}"))
        return self.client.post(url, cast_to=object, body=body)

    def _chat(self, request: ModelRequest) -> dict[str, object]:
        """Return the messages of a request and the options that shape its prompt."""
        chat: dict[str, object] = {"messages": list(request.messages)}
        thinking = self.step.model.settings.get("thinking")
        if thinking is not None:
            chat["chat_template_kwargs"] = {"enable_thinking": thinking}
        if request.schema is not None:
            chat["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": request.schema,
                },
            }
        return chat

    def _check_length(self, conversation: str) -> None:
        """Apply the optional limit in characters before loading the model.

        The model context limits the input, and the server checks it with its own
        tokenizer. The optional max_input_chars setting adds a cap in characters.
        """
        maximum = self.step.model.settings.get("max_input_chars")
        if maximum is not None and len(conversation) > maximum:
            raise ValueError(
                f"Transcript has {len(conversation)} characters; max_input_chars is "
                f"{maximum}. Nothing was truncated. Raise or remove max_input_chars "
                f"in [steps.{self.step.name}.model_settings]."
            )

    def _sampling(self, request: ModelRequest) -> dict[str, object]:
        """Return the model's settings, made neutral for a closed answer.

        Penalties push the model away from words it has just written. In a list of
        present/absent answers that would favor the label it has used less.
        """
        settings = self.step.model.settings
        if not request.closed:
            return settings
        penalties = {
            key: value for key, value in _NO_PENALTIES.items() if key in settings
        }
        return settings | penalties | {"temperature": 0.0}

    def _request(self, request: ModelRequest) -> dict[str, object]:
        """Build the arguments of a chat completion with explicit sampling settings."""
        settings = self._sampling(request)
        chat = self._chat(request)
        arguments = {
            "model": self.model,
            "messages": chat.pop("messages"),
            "max_tokens": self.max_tokens,
        }
        for key in (
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "seed",
        ):
            if key in settings:
                arguments[key] = settings[key]
        extra = dict(self.step.runtime.settings.get("request_extra", {}))
        for key in ("top_k", "min_p", "repeat_penalty", "repeat_last_n"):
            if key in settings:
                extra[key] = settings[key]
        arguments["extra_body"] = extra | chat
        return arguments

    def _send(self, request: ModelRequest) -> Answer:
        """Send one request to the loaded service and return its complete answer.

        Raises:
            ValueError: If the service fails or the answer is missing or incomplete.
        """
        from openai import APIStatusError, APITimeoutError, OpenAIError

        try:
            with tracer().start_as_current_span(
                "scribnic.note.request",
                attributes={
                    "scribnic.model.name": self.step.model.name,
                    "scribnic.note.pass": request.name,
                },
            ):
                response = self.client.chat.completions.create(**self._request(request))
        except APITimeoutError as error:
            raise ValueError(
                f"The {request.writes} was not finished within the request timeout. "
                f"Raise timeout in [steps.{self.step.name}.runtime_settings]."
            ) from error
        except APIStatusError as error:
            message = (
                self._oversize_message(error, request.writes)
                or f"Note generation failed: {error}"
            )
            raise ValueError(message) from error
        except OpenAIError as error:
            raise ValueError(f"Note generation failed: {error}") from error
        return Answer(
            self._content(response, request.writes),
            response.model,
            response.usage.model_dump() if response.usage else None,
            (response.model_extra or {}).get("timings"),
        )

    def run(self, source: Artifact) -> StepOutput:
        """Generate from supplied text, loading a deferred service only when needed."""
        if not isinstance(source, (Transcript, DiarizedTranscript)):
            raise ValueError(
                "HTTP note generation expects a plain or diarized transcript."
            )
        conversation = format_conversation(source)
        if not conversation.strip():
            raise ValueError("Cannot generate a note from an empty transcript.")
        self._check_length(conversation)
        load_seconds = self.start()
        if self._reader is not None:
            self._reader.settle()
        passes = NotePasses(self._send)
        note = write_note(self.step, conversation, passes)
        metadata = {
            "model": passes.model,
            "base_url": str(self.client.base_url),
            "runtime": self.connection.runtime.metadata(),
            "usage": passes.usage(),
            "timings": passes.timings(),
            "load_seconds": load_seconds,
            "server_metrics": self.connection.runtime.metrics(),
        }
        if note.review is not None:
            metadata["passes"] = passes.records
            if note.review.error is not None:
                self._release_dead_service()
        return StepOutput(note, metadata)

    def _release_dead_service(self) -> None:
        """Let the next note start a new service if this one died in a review.

        The draft was saved, so nobody sees a failure that would reload the model.
        """
        owned = self.step.runtime.engine != "external_endpoint"
        if owned and not self.process_ids():
            self.close()

    def process_ids(self) -> tuple[int, ...]:
        """Expose only the service processes owned by this session."""
        return self.connection.runtime.process_ids()

    def _context_advice(self, needed_tokens: int) -> str:
        """Name the setting that makes room for an input and its longest note."""
        if self.step.runtime.engine == "external_endpoint":
            return (
                f"Serve the model with a context of at least {needed_tokens} tokens; "
                "this endpoint is not started by Scribnic."
            )
        return (
            f"Set context_size to at least {needed_tokens} in "
            f"[steps.{self.step.name}.runtime_settings]; memory use grows with it."
        )

    def _oversize_message(self, error: "APIStatusError", writes: str) -> str | None:
        """Explain a rejected oversize input, or return None for any other failure.

        llama-server refuses a prompt that does not fit its context before
        generating, and reports both token counts.
        """
        body = error.body if isinstance(error.body, dict) else {}
        if body.get("type") != "exceed_context_size_error":
            return None
        prompt_tokens = int(body["n_prompt_tokens"])
        return (
            f"The transcript is too long for the model context: the request needs "
            f"{prompt_tokens} tokens and the context holds {body['n_ctx']}. Nothing "
            f"was truncated and no {writes} was generated. "
            + self._context_advice(prompt_tokens + self.max_tokens)
        )

    def _length_message(self, response: "ChatCompletion", writes: str) -> str:
        """Tell a full context from a reached output limit in an incomplete answer."""
        usage = response.usage
        if usage is not None and usage.completion_tokens < self.max_tokens:
            return (
                f"The {writes} filled the model context before it ended "
                f"({usage.prompt_tokens} input and {usage.completion_tokens} output "
                f"tokens); incomplete {writes} rejected. "
                + self._context_advice(usage.prompt_tokens + self.max_tokens)
            )
        return (
            f"The {writes} reached its output limit of {self.max_tokens} tokens; "
            f"incomplete {writes} rejected. Raise max_tokens in "
            f"[steps.{self.step.name}.model_settings] unless the text is repeating."
        )

    def _content(self, response: "ChatCompletion", writes: str) -> str:
        """Reject missing, truncated or thinking output instead of a partial answer."""
        if not response.choices:
            raise ValueError("The note model returned no choices.")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ValueError(self._length_message(response, writes))
        text = choice.message.content
        if not text or not text.strip():
            raise ValueError("The note model returned an empty response.")
        if "<think>" in text or "</think>" in text:
            raise ValueError(
                f"Thinking text appeared in the {writes}. Check the runtime profile."
            )
        return text.strip()

    def close(self) -> None:
        """Release the client and the service processes owned by this session."""
        self.connection.close()
