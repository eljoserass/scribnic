"""The note model reads the conversation while people are still speaking."""

import json
import tempfile
import threading
import unittest
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from helpers import MODEL, NOTE, serve

from scribnic import Transcript
from scribnic.artifacts import Note, StepOutput
from scribnic.audio_stream import PCMRecording
from scribnic.backends.openai_chat import OpenAIChat
from scribnic.backends.read_ahead import PromptReader
from scribnic.config import StepConfig, load_workflow, validate_settings
from scribnic.downloads import PreparedStep
from scribnic.workflow import WorkflowSession

VISIT = "Buenos días. Me duele la cabeza desde ayer."
SECOND = bytes(32_000)


def template(body: dict) -> str:
    """Render messages as llama-server would, with an ending after the user's text."""
    system, user = (message["content"] for message in body["messages"])
    return f"<s>{system}</s><u>{user}</u><a>"


def finish(reader: PromptReader) -> None:
    """Wait until everything offered has been read, unlike `settle`."""
    thread = reader._thread
    if thread is not None:
        thread.join(5)


class PromptReaderTests(unittest.TestCase):
    """What is sent to the server, and when."""

    def setUp(self) -> None:
        """Record requests and let a test hold the server."""
        self.prompts: list[str] = []
        self.free = threading.Event()
        self.free.set()
        self.busy = threading.Event()
        self.failing = False
        self.reader = PromptReader(
            self.post,
            lambda text: {
                "messages": [{"content": "Escribe la nota."}, {"content": text}]
            },
        )

    def post(self, path: str, body: dict) -> dict:
        """Answer as llama-server does, waiting while the test holds it."""
        if self.failing:
            raise OSError("connection lost")
        if path == "apply-template":
            return {"prompt": template(body)}
        self.assertEqual((body["n_predict"], body["cache_prompt"]), (0, True))
        self.prompts.append(body["prompt"])
        self.busy.set()
        self.assertTrue(self.free.wait(5))
        return {}

    def test_every_request_continues_the_one_before(self) -> None:
        """The server only keeps what it read if the beginning is identical."""
        for text in ("", "Buenos días.", VISIT):
            self.reader.offer(text)
            finish(self.reader)
        whole = template(
            {"messages": [{"content": "Escribe la nota."}, {"content": VISIT}]}
        )
        self.assertEqual(len(self.prompts), 3)
        for earlier, later in zip(
            self.prompts, [*self.prompts[1:], whole], strict=True
        ):
            self.assertTrue(later.startswith(earlier))
        # The last word waits: more letters could follow it.
        self.assertTrue(self.prompts[-1].endswith("cabeza desde"))

    def test_only_the_newest_text_waits(self) -> None:
        """A slow model must not build a queue, and nobody waits for it."""
        self.free.clear()
        self.reader.offer("uno dos")
        self.assertTrue(self.busy.wait(5))
        for text in (
            "uno dos tres",
            "uno dos tres cuatro",
            "uno dos tres cuatro cinco",
        ):
            self.reader.offer(text)
        self.free.set()
        finish(self.reader)
        self.assertEqual(len(self.prompts), 2)
        self.assertTrue(self.prompts[-1].endswith("tres cuatro"))

    def test_settling_waits_for_the_request_and_drops_the_rest(self) -> None:
        """The note is not sent while the server is still reading."""
        self.free.clear()
        self.reader.offer("uno dos")
        self.assertTrue(self.busy.wait(5))
        self.reader.offer("uno dos tres")
        threading.Timer(0.1, self.free.set).start()
        self.reader.settle()
        self.assertEqual(len(self.prompts), 1)
        self.assertIsNone(self.reader._thread)
        self.reader.settle()

    def test_a_failure_is_forgotten_without_quoting_the_patient(self) -> None:
        """Reading ahead must never cost the note, or log what was said."""
        self.failing = True
        with self.assertLogs("scribnic.backends.read_ahead", "DEBUG") as logs:
            self.reader.offer(VISIT)
            finish(self.reader)
        self.assertNotIn("cabeza", "".join(logs.output))
        self.failing = False
        self.reader.offer(VISIT)
        finish(self.reader)
        self.assertEqual(len(self.prompts), 1)


def note_step(**runtime: object) -> StepConfig:
    """Return the live workflow's note step with a small served name."""
    step = load_workflow("nemotron_bonsai_streaming").steps[1]
    return replace(
        step,
        model=replace(
            step.model, settings=step.model.settings | {"served_model": MODEL}
        ),
        runtime=replace(step.runtime, settings=step.runtime.settings | runtime),
    )


class ChatTests(unittest.TestCase):
    """The note's own request must begin with exactly what was read."""

    def test_the_note_repeats_what_was_read(self) -> None:
        """Compare both requests as the server receives them, over HTTP."""
        seen: list[tuple[str, dict]] = []

        class Handler(BaseHTTPRequestHandler):
            """A llama-server that only knows how to answer."""

            def log_message(self, *_: object) -> None:
                """Keep the test output quiet."""

            def do_POST(self) -> None:
                """Answer the three addresses in use."""
                size = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(size))
                seen.append((self.path, body))
                answer: dict = {}
                if self.path == "/apply-template":
                    answer = {"prompt": template(body)}
                elif self.path == "/v1/chat/completions":
                    message = {"role": "assistant", "content": NOTE}
                    choice = {"index": 0, "finish_reason": "stop", "message": message}
                    answer = {"id": "1", "object": "chat.completion", "created": 0}
                    answer |= {"model": MODEL, "choices": [choice]}
                data = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with serve(Handler) as url:
            step = note_step(base_url=url, check_models=False)
            backend = OpenAIChat(
                replace(
                    step, runtime=replace(step.runtime, engine="external_endpoint")
                ),
                PreparedStep(Path("unused")),
            )
            with closing(backend):
                backend.read_ahead(VISIT)  # Not loaded yet: ignored.
                backend.start()
                backend.read_ahead(VISIT)
                finish(backend._reader)
                note = backend.run(Transcript.from_text(VISIT + " Desde ayer."))
        self.assertEqual(note.artifact.text, NOTE)
        self.assertEqual(
            [path for path, _ in seen],
            ["/apply-template", "/completion", "/v1/chat/completions"],
        )
        rendering, read, request = (body for _, body in seen)
        self.assertTrue(template(request).startswith(read["prompt"]))
        self.assertTrue(read["prompt"].endswith("la cabeza desde"))
        for body in (rendering, request):
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_both_live_workflows_differ_only_in_the_note_model(self) -> None:
        """Changing the note model must not change how a visit is recorded."""
        bonsai = load_workflow("nemotron_bonsai_streaming")
        qwen = load_workflow("nemotron_qwen_streaming")
        self.assertEqual(bonsai.steps[0], qwen.steps[0])
        self.assertEqual(qwen.steps[1].model.name, "Qwen3.5-4B-Q4_K_M")
        self.assertTrue(qwen.steps[1].runtime.settings["read_ahead"])
        self.assertEqual(bonsai.steps[1].template, qwen.steps[1].template)

    def test_only_llama_server_can_read_ahead(self) -> None:
        """Other servers have neither address."""
        validate_settings(note_step())
        with self.assertRaisesRegex(ValueError, "true or false"):
            validate_settings(note_step(read_ahead="yes"))
        step = note_step()
        with self.assertRaisesRegex(ValueError, "llama_cpp"):
            validate_settings(
                replace(step, runtime=replace(step.runtime, engine="external_endpoint"))
            )


class SessionTests(unittest.TestCase):
    """Which text the session passes on while it transcribes."""

    def test_only_settled_text_reaches_a_loaded_note_model(self) -> None:
        """Words that may still change would make the server start over."""
        read: list[str] = []

        class Backend:
            """Transcribe with one word pending, and keep what it is given to read."""

            def __init__(self, step: StepConfig) -> None:
                """Accept any step."""

            def start(self) -> float:
                """Load nothing."""
                return 0.0

            def process_ids(self) -> tuple[int, ...]:
                """Own no process."""
                return ()

            def close(self) -> None:
                """Release nothing."""

            def run_stream(self, source: PCMRecording) -> StepOutput:
                """Publish a snapshot whose last word is not settled."""
                for _ in source:
                    pass
                source.notify("Me duele la cabexa", settled=11)
                source.notify(VISIT, final=True)
                return StepOutput(Transcript.from_text(VISIT), {})

            def run(self, source: Transcript) -> StepOutput:
                """Write a note."""
                return StepOutput(Note(NOTE), {})

            def read_ahead(self, conversation: str) -> None:
                """Keep the text."""
                read.append(conversation)

        def audio() -> Iterator[bytes]:
            """Return one second of audio."""
            yield SECOND

        updates: list[str] = []
        with (
            tempfile.TemporaryDirectory() as directory,
            WorkflowSession(
                load_workflow("nemotron_bonsai_streaming"), backend_factory=Backend
            ) as session,
        ):
            session.run_stream(
                audio(), output="transcript", output_dir=Path(directory) / "first"
            )
            self.assertEqual(read, [])  # The note model is not loaded.
            session.start(output="note")
            session.run_stream(
                audio(),
                output="transcript",
                output_dir=Path(directory) / "second",
                on_update=lambda update: updates.append(update.text),
            )
        self.assertEqual(read, ["", "Me duele la", VISIT])
        self.assertEqual(updates, ["Me duele la cabexa", VISIT])


if __name__ == "__main__":
    unittest.main()
