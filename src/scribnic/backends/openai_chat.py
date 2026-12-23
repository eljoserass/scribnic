"""OpenAI-compatible note generation for local or explicitly remote endpoints."""

from time import perf_counter
from typing import TYPE_CHECKING

from ..artifacts import Artifact, DiarizedTranscript, Note, StepOutput, Transcript
from ..config import StepConfig
from ..downloads import PreparedStep
from ..notes import format_conversation, note_instruction
from ..telemetry import tracer
from .connection import OpenAIConnection
from .read_ahead import PromptReader

if TYPE_CHECKING:
    from openai import APIStatusError, OpenAI
    from openai.types.chat import ChatCompletion

DEFAULT_MAX_TOKENS = 2048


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
            self._reader = PromptReader(self._post, self._chat)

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

    def _chat(self, conversation: str) -> dict[str, object]:
        """Return the messages of the note and the options that shape its prompt."""
        chat: dict[str, object] = {
            "messages": [
                {"role": "system", "content": note_instruction(self.step)},
                {"role": "user", "content": "TRANSCRIPCIÓN:\n" + conversation},
            ]
        }
        thinking = self.step.model.settings.get("thinking")
        if thinking is not None:
            chat["chat_template_kwargs"] = {"enable_thinking": thinking}
        return chat

    def _request(self, conversation: str) -> dict[str, object]:
        """Build a note request with explicit model sampling settings.

        The model context limits the input, and the server checks it with its own
        tokenizer. The optional max_input_chars setting adds a cap in characters.
        """
        settings = self.step.model.settings
        maximum = settings.get("max_input_chars")
        if maximum is not None and len(conversation) > maximum:
            raise ValueError(
                f"Transcript has {len(conversation)} characters; max_input_chars is "
                f"{maximum}. Nothing was truncated. Raise or remove max_input_chars "
                f"in [steps.{self.step.name}.model_settings]."
            )
        chat = self._chat(conversation)
        request = {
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
                request[key] = settings[key]
        extra = dict(self.step.runtime.settings.get("request_extra", {}))
        for key in ("top_k", "min_p", "repeat_penalty", "repeat_last_n"):
            if key in settings:
                extra[key] = settings[key]
        request["extra_body"] = extra | chat
        return request

    def run(self, source: Artifact) -> StepOutput:
        """Generate from supplied text, loading a deferred service only when needed."""
        from openai import APIStatusError, APITimeoutError, OpenAIError

        if not isinstance(source, (Transcript, DiarizedTranscript)):
            raise ValueError(
                "HTTP note generation expects a plain or diarized transcript."
            )
        conversation = format_conversation(source)
        if not conversation.strip():
            raise ValueError("Cannot generate a note from an empty transcript.")
        request = self._request(conversation)
        load_seconds = self.start()
        if self._reader is not None:
            self._reader.settle()
        try:
            with tracer().start_as_current_span(
                "scribnic.note.request",
                attributes={"scribnic.model.name": self.step.model.name},
            ):
                response = self.client.chat.completions.create(**request)
        except APITimeoutError as error:
            raise ValueError(
                "The note was not finished within the request timeout. Raise timeout "
                f"in [steps.{self.step.name}.runtime_settings]."
            ) from error
        except APIStatusError as error:
            message = (
                self._oversize_message(error) or f"Note generation failed: {error}"
            )
            raise ValueError(message) from error
        except OpenAIError as error:
            raise ValueError(f"Note generation failed: {error}") from error
        note = self._content(response)
        metadata = {
            "model": response.model,
            "base_url": str(self.client.base_url),
            "runtime": self.connection.runtime.metadata(),
            "usage": response.usage.model_dump() if response.usage else None,
            "timings": (response.model_extra or {}).get("timings"),
            "load_seconds": load_seconds,
            "server_metrics": self.connection.runtime.metrics(),
        }
        return StepOutput(Note(note), metadata)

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

    def _oversize_message(self, error: "APIStatusError") -> str | None:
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
            "was truncated and no note was generated. "
            + self._context_advice(prompt_tokens + self.max_tokens)
        )

    def _length_message(self, response: "ChatCompletion") -> str:
        """Tell a full context from a reached output limit in an incomplete note."""
        usage = response.usage
        if usage is not None and usage.completion_tokens < self.max_tokens:
            return (
                "The note filled the model context before it ended "
                f"({usage.prompt_tokens} input and {usage.completion_tokens} output "
                "tokens); incomplete note rejected. "
                + self._context_advice(usage.prompt_tokens + self.max_tokens)
            )
        return (
            f"The note reached its output limit of {self.max_tokens} tokens; "
            "incomplete note rejected. Raise max_tokens in "
            f"[steps.{self.step.name}.model_settings] unless the text is repeating."
        )

    def _content(self, response: "ChatCompletion") -> str:
        """Reject missing, truncated or thinking output instead of a partial note."""
        if not response.choices:
            raise ValueError("The note model returned no choices.")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ValueError(self._length_message(response))
        text = choice.message.content
        if not text or not text.strip():
            raise ValueError("The note model returned an empty response.")
        if "<think>" in text or "</think>" in text:
            raise ValueError(
                "Thinking text appeared in the note. Check the runtime profile."
            )
        return text.strip()

    def close(self) -> None:
        """Release the client and the service processes owned by this session."""
        self.connection.close()
