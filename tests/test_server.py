"""The HTTP contract of `scribnic serve` over fake engines and a fake microphone."""

import contextlib
import http.client
import importlib.util
import io
import json
import logging
import os
import queue
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

from scribnic import Note, Transcript, load_workflow, open_workflow
from scribnic.artifacts import StepOutput, TextSegment
from scribnic.config import StepConfig

HAS_SERVE = importlib.util.find_spec("uvicorn") and importlib.util.find_spec(
    "starlette"
)
if HAS_SERVE:
    import uvicorn

    from scribnic import consultations, server
    from scribnic.consultations import ConsultationService

CODE = "correct-code-123"
SPOKEN = "Tengo palpitaciones desde ayer"
SECOND_OF_AUDIO = b"\0\0" * 16000


def wav_bytes(seconds: int = 2, *, rate: int = 16000) -> bytes:
    """Encode silence as a mono PCM16 WAV."""
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * rate * seconds)
    return output.getvalue()


class FakeMicrophone:
    """Deliver whatever a test queues until it is stopped."""

    def __init__(self) -> None:
        """Start without audio."""
        self.blocks: queue.Queue = queue.Queue()
        self.level = 0.5
        self.captured_seconds = 0.0
        self.opened = self.closed = False

    def __enter__(self) -> "FakeMicrophone":
        """Open the pretended device."""
        self.opened = True
        return self

    def __exit__(self, *exc: object) -> None:
        """Release the pretended device."""
        self.closed = True

    def __iter__(self) -> Iterator[bytes]:
        """Yield queued audio, raise a queued error, end at None."""
        while (block := self.blocks.get()) is not None:
            if isinstance(block, Exception):
                raise block
            self.captured_seconds += len(block) / 32000
            yield block

    def stop(self) -> None:
        """Queue the end of the input after the pending audio."""
        self.blocks.put(None)


class FakeEngines:
    """Build backends that own one real child process each, as the engines do."""

    def __init__(self) -> None:
        """Answer immediately unless a test asks for a slow or failing note."""
        self.slow_note = False
        self.fail_note: str | None = None
        self.text = SPOKEN
        self.processes: list[subprocess.Popen] = []

    def __call__(self, step: StepConfig) -> "FakeBackend":
        """Create the backend of one workflow step."""
        return FakeBackend(step, self)


class FakeBackend:
    """Recognize fixed words and turn a transcript into a note."""

    def __init__(self, step: StepConfig, engines: FakeEngines) -> None:
        """Share the behavior chosen by the test."""
        self.step = step
        self.engines = engines
        self.process: subprocess.Popen | None = None

    def start(self) -> float:
        """Start the child process that stands for a model server."""
        if self.process is None:
            self.process = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)"]
            )
            self.engines.processes.append(self.process)
        return 0.0

    def run(self, source: object) -> StepOutput:
        """Answer a complete request."""
        if self.step.name == "speech":
            return StepOutput(Transcript((TextSegment(self.engines.text),)))
        if self.engines.fail_note:
            raise ValueError(self.engines.fail_note)
        if self.engines.slow_note:
            self.process.wait(timeout=30)
            raise ValueError("Connection error.")
        return StepOutput(Note(f"S: {source.text}"))

    def run_stream(self, source: object) -> StepOutput:
        """Publish the words after every block."""
        for _ in source:
            source.notify(self.engines.text)
        return StepOutput(Transcript((TextSegment(self.engines.text),)))

    def process_ids(self) -> tuple[int, ...]:
        """Report the child while it lives."""
        alive = self.process is not None and self.process.poll() is None
        return (self.process.pid,) if alive else ()

    def close(self) -> None:
        """Stop the child process."""
        if self.process is not None:
            self.process.kill()
            self.process.wait()


@unittest.skipUnless(HAS_SERVE, "serve extra not installed")
class ServerTests(unittest.TestCase):
    """Drive the real HTTP server; only engines and microphone are fake."""

    workflow = "whisper_bonsai_streaming"
    allow_origins: tuple[str, ...] = ()
    web: Path | None = None

    def setUp(self) -> None:
        """Serve a loaded box on a free loopback port."""
        self.engines = FakeEngines()
        self.microphones: list[FakeMicrophone] = []
        self.sessions_opened = 0
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        logger = logging.getLogger("scribnic.workflow")
        self.addCleanup(logger.setLevel, logger.level)
        logger.setLevel(logging.CRITICAL + 1)
        self.enterContext(patch.object(server, "WRONG_CODE_DELAY_SECONDS", 0.05))
        self.service = self.new_service()
        self.addCleanup(self.service.close)
        self.serve()

    def new_service(self) -> "ConsultationService":
        """Create a service over the test's data directory."""
        return ConsultationService(
            load_workflow(self.workflow),
            self.data,
            open_session=self.open_session,
            open_microphone=self.open_microphone,
        )

    def open_session(self) -> object:
        """Open the real session class over fake backends."""
        self.sessions_opened += 1
        return open_workflow(self.workflow, backend_factory=self.engines)

    def open_microphone(self) -> FakeMicrophone:
        """Hand out a microphone that the test can feed."""
        self.microphones.append(FakeMicrophone())
        return self.microphones[-1]

    def serve(self) -> None:
        """Run uvicorn in a thread and load the box."""
        app = server.create_app(
            self.service,
            code=CODE,
            allow_origins=self.allow_origins,
            web_directory=self.web,
        )
        config = uvicorn.Config(
            app, port=0, log_level="critical", lifespan="off", ws="none"
        )
        self.http = server._Server(config, self.service)
        thread = threading.Thread(target=self.http.run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(setattr, self.http, "should_exit", True)
        self.wait(lambda: self.http.started)
        self.port = self.http.servers[0].sockets[0].getsockname()[1]
        self.service.load()
        self.wait(lambda: self.state() == "ready")

    def wait(self, condition: object, seconds: float = 10) -> None:
        """Poll until a condition holds."""
        deadline = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), deadline, "condition never held")
            time.sleep(0.01)

    def request(
        self,
        method: str,
        path: str,
        body: object = None,
        *,
        headers: dict[str, str] | None = None,
        code: str | None = CODE,
    ) -> tuple[int, object, http.client.HTTPMessage]:
        """Send one request and decode a JSON answer."""
        headers = dict(headers or {})
        if code is not None:
            headers["Authorization"] = f"Bearer {code}"
        if isinstance(body, dict):
            body = json.dumps(body)
            headers.setdefault("Content-Type", "application/json")
        with contextlib.closing(
            http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        ) as connection:
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            data = response.read()
        is_json = "json" in response.headers.get("Content-Type", "")
        return response.status, json.loads(data) if is_json else data, response.headers

    def state(self) -> str:
        """Read the box state over HTTP."""
        return self.request("GET", "/v1/status")[1]["state"]

    def record(self) -> tuple[str, FakeMicrophone]:
        """Start a recording and wait until its microphone is open."""
        status, view, _ = self.request(
            "POST", "/v1/consultations", {"source": "microphone"}
        )
        self.assertEqual(status, 201)
        self.wait(lambda: self.microphones and self.microphones[-1].opened)
        return view["id"], self.microphones[-1]

    def upload(self) -> str:
        """Upload a valid WAV."""
        status, view, _ = self.request(
            "POST",
            "/v1/consultations",
            wav_bytes(),
            headers={"Content-Type": "audio/wav"},
        )
        self.assertEqual(status, 201)
        return view["id"]

    def view(self, identifier: str) -> dict:
        """Read a consultation."""
        return self.request("GET", f"/v1/consultations/{identifier}")[1]

    def wait_status(self, identifier: str, status: str) -> dict:
        """Wait for a consultation status and return that view."""
        self.wait(lambda: self.view(identifier)["status"] == status)
        return self.view(identifier)

    def assert_error(self, answer: tuple, status: int, code: str) -> None:
        """Check the status code and the error shape of the contract."""
        self.assertEqual((answer[0], answer[1]["error"]["code"]), (status, code))
        self.assertTrue(answer[1]["error"]["message"])


class ContractTests(ServerTests):
    """Each endpoint and each status code of the contract."""

    def test_recording_becomes_a_transcript_and_a_note(self) -> None:
        """201, live snapshot, 202 on finish, then done; the session stays loaded."""
        identifier, microphone = self.record()
        microphone.blocks.put(SECOND_OF_AUDIO)
        self.wait(lambda: self.view(identifier)["transcript"] == SPOKEN)
        view = self.view(identifier)
        self.assertEqual(
            set(view),
            {
                "id", "source", "status", "created_at", "audio_seconds",
                "input_level", "transcript", "note", "error",
            },
        )  # fmt: skip
        self.assertEqual(
            (view["source"], view["status"], view["audio_seconds"]),
            ("microphone", "recording", 1.0),
        )
        self.assertEqual((view["input_level"], view["note"]), (0.5, None))
        status = self.request("GET", "/v1/status")[1]
        self.assertEqual(
            (status["state"], status["active_consultation"]), ("busy", identifier)
        )
        answer = self.request("POST", f"/v1/consultations/{identifier}/finish")
        self.assertEqual(answer[0], 202)
        view = self.wait_status(identifier, "done")
        self.assertEqual((view["note"], view["error"]), (f"S: {SPOKEN}", None))
        self.assertEqual(view["input_level"], 0.0)
        self.assertTrue(microphone.closed)
        self.assertEqual(self.state(), "ready")
        self.assertEqual(self.sessions_opened, 1)

    def test_upload_becomes_a_note(self) -> None:
        """A WAV body is processed without the microphone."""
        view = self.wait_status(self.upload(), "done")
        self.assertEqual((view["source"], view["audio_seconds"]), ("upload", 2.0))
        self.assertEqual(view["note"], f"S: {SPOKEN}")
        self.assertEqual(self.microphones, [])

    def test_wrong_or_missing_code_is_401(self) -> None:
        """Every /v1 path needs the code, even one that does not exist."""
        for path in ("/v1/status", "/v1/consultations/x", "/v1/nothing"):
            for code in (None, "wrong", CODE + "x"):
                with self.subTest(path=path, code=code):
                    answer = self.request("GET", path, code=code)
                    self.assert_error(answer, 401, "unauthorized")

    def test_parallel_guesses_are_refused_even_with_the_right_code(self) -> None:
        """Pending wrong codes close the door, which opens again afterwards."""
        with patch.object(server, "WRONG_CODE_DELAY_SECONDS", 0.5):
            threads = [
                threading.Thread(
                    target=self.request,
                    args=("GET", "/v1/status"),
                    kwargs={"code": "wrong"},
                )
                for _ in range(server.MAX_PENDING_WRONG_CODES)
            ]
            for thread in threads:
                thread.start()
            time.sleep(0.25)
            started = time.monotonic()
            answer = self.request("GET", "/v1/status")
            self.assert_error(answer, 401, "unauthorized")
            self.assertLess(time.monotonic() - started, 0.2)
            for thread in threads:
                thread.join()
        self.assertEqual(self.state(), "ready")

    def test_unknown_consultation_is_404(self) -> None:
        """IDs are looked up, never used as paths."""
        self.assert_error(
            self.request("GET", "/v1/consultations/..%2f..%2fusage"), 404, "not_found"
        )
        for method, path in (
            ("GET", "/v1/consultations/nope"),
            ("GET", "/v1/consultations/nope/events"),
            ("DELETE", "/v1/consultations/nope"),
            ("POST", "/v1/consultations/nope/finish"),
            ("POST", "/v1/consultations/nope/cancel"),
            ("GET", "/v1/other"),
        ):
            with self.subTest(path=path):
                self.assert_error(self.request(method, path), 404, "not_found")

    def test_second_start_while_busy_is_409(self) -> None:
        """One consultation at a time, whatever its source."""
        identifier, _ = self.record()
        again = self.request("POST", "/v1/consultations", {"source": "microphone"})
        self.assert_error(again, 409, "busy")
        wav = {"Content-Type": "audio/wav"}
        again = self.request("POST", "/v1/consultations", wav_bytes(), headers=wav)
        self.assert_error(again, 409, "busy")
        self.assertEqual(
            [path.name for path in (self.data / "consultations").iterdir()],
            [identifier],
        )

    def test_requests_in_the_wrong_state_are_409(self) -> None:
        """Active consultations are not deleted; ended ones do not end again."""
        identifier, microphone = self.record()
        path = f"/v1/consultations/{identifier}"
        self.assert_error(self.request("DELETE", path), 409, "wrong_state")
        microphone.blocks.put(SECOND_OF_AUDIO)
        self.request("POST", path + "/finish")
        self.wait_status(identifier, "done")
        for action in ("/finish", "/cancel"):
            answer = self.request("POST", path + action)
            self.assert_error(answer, 409, "wrong_state")

    def test_too_large_upload_is_413_and_leaves_nothing(self) -> None:
        """The limit holds for a declared length and while a chunked body arrives."""
        wav = {"Content-Type": "audio/wav"}
        with patch.object(server, "MAX_UPLOAD_BYTES", 1000):
            answer = self.request("POST", "/v1/consultations", b"x" * 1001, headers=wav)
            self.assert_error(answer, 413, "too_large")
            chunks = iter([b"x" * 600, b"x" * 600])
            answer = self.request("POST", "/v1/consultations", chunks, headers=wav)
            self.assert_error(answer, 413, "too_large")
        self.assertEqual(list((self.data / "consultations").iterdir()), [])
        self.assertEqual(self.state(), "ready")

    def test_invalid_input_is_422(self) -> None:
        """Unsupported bodies are refused before any consultation exists."""
        cases = (
            (b"not a wav", "audio/wav"),
            (b"", "audio/wav"),
            (wav_bytes(rate=8000), "audio/wav"),
            (wav_bytes()[:-100], "audio/wav"),
            (b"{", "application/json"),
            (b'{"source": "upload"}', "application/json"),
            (b"[]", "application/json"),
            (b"hello", "text/plain"),
        )
        for body, content_type in cases:
            with self.subTest(body=body[:20], content_type=content_type):
                headers = {"Content-Type": content_type}
                answer = self.request(
                    "POST", "/v1/consultations", body, headers=headers
                )
                self.assert_error(answer, 422, "invalid_input")
        self.assertEqual(list((self.data / "consultations").iterdir()), [])

    def test_unsupported_method_is_405(self) -> None:
        """Even unusual refusals keep the error shape."""
        answer = self.request("PUT", "/v1/status")
        self.assert_error(answer, 405, "method_not_allowed")

    def test_unexpected_failure_is_500_without_details(self) -> None:
        """An internal exception does not reach the client."""
        with patch.object(self.service, "status", side_effect=RuntimeError(SPOKEN)):
            answer = self.request("GET", "/v1/status")
        self.assert_error(answer, 500, "internal")
        self.assertNotIn(SPOKEN, json.dumps(answer[1]))

    def test_loading_and_failed_boxes_are_503(self) -> None:
        """Status answers while models load, and explains why they did not."""
        self.service._ready = False
        self.assertEqual(self.state(), "loading")
        answer = self.request("POST", "/v1/consultations", {"source": "microphone"})
        self.assert_error(answer, 503, "not_ready")
        with patch.object(
            self.service, "_open_session", side_effect=ValueError("Missing model")
        ):
            self.service.load()
            self.wait(lambda: self.state() == "error")
        status = self.request("GET", "/v1/status")[1]
        self.assertIn("Missing model", status["error"])
        answer = self.request("POST", "/v1/consultations", {"source": "microphone"})
        self.assert_error(answer, 503, "not_ready")

    def test_events_repeat_the_whole_consultation_and_survive_a_reconnect(self) -> None:
        """A dropped client gets the current state first, then the end."""
        identifier, microphone = self.record()

        def connect() -> tuple:
            """Open an event stream."""
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            connection.request(
                "GET",
                f"/v1/consultations/{identifier}/events",
                headers={"Authorization": f"Bearer {CODE}"},
            )
            return connection, connection.getresponse()

        def next_event(response: http.client.HTTPResponse) -> dict:
            """Parse one event."""
            self.assertEqual(response.readline(), b"event: consultation\n")
            data = response.readline().removeprefix(b"data: ")
            self.assertEqual(response.readline(), b"\n")
            return json.loads(data)

        connection, response = connect()
        self.assertTrue(
            response.headers["Content-Type"].startswith("text/event-stream")
        )
        self.assertEqual(next_event(response)["transcript"], "")
        response.close()
        connection.close()
        microphone.blocks.put(SECOND_OF_AUDIO)
        self.wait(lambda: self.view(identifier)["transcript"])
        connection, response = connect()
        with contextlib.closing(connection):
            event = next_event(response)
            self.assertEqual(
                (event["status"], event["transcript"]), ("recording", SPOKEN)
            )
            self.request("POST", f"/v1/consultations/{identifier}/finish")
            while event["status"] != "done":
                event = next_event(response)
            self.assertEqual(event, self.view(identifier))
            self.assertEqual(response.read(), b"")

    def test_cancelled_recording_closes_the_microphone(self) -> None:
        """Nothing is written, and the engines stay loaded."""
        identifier, microphone = self.record()
        microphone.blocks.put(SECOND_OF_AUDIO)
        answer = self.request("POST", f"/v1/consultations/{identifier}/cancel")
        self.assertEqual(answer[0], 202)
        view = self.wait_status(identifier, "cancelled")
        self.assertEqual((view["note"], view["error"]), (None, None))
        self.assertTrue(microphone.closed)
        self.assertEqual((self.state(), self.sessions_opened), ("ready", 1))

    def test_cancelled_note_kills_the_engine_and_loads_a_new_one(self) -> None:
        """Cancelling does not wait for a slow model."""
        self.engines.slow_note = True
        identifier = self.upload()
        self.wait_status(identifier, "writing_note")
        self.request("POST", f"/v1/consultations/{identifier}/cancel")
        view = self.wait_status(identifier, "cancelled")
        self.assertIsNone(view["note"])
        self.wait(lambda: self.state() == "ready")
        self.assertEqual(self.sessions_opened, 2)
        self.engines.slow_note = False
        self.wait_status(self.upload(), "done")

    def test_failed_note_keeps_the_transcript_and_recovers(self) -> None:
        """The clinician keeps the text; the next consultation gets fresh engines."""
        self.engines.fail_note = "Note generation failed"
        view = self.wait_status(self.upload(), "error")
        self.assertEqual(view["transcript"], SPOKEN)
        self.assertEqual(view["error"], "Note generation failed")
        self.engines.fail_note = None
        self.wait(lambda: self.state() == "ready")
        self.assertEqual(self.sessions_opened, 2)
        self.wait_status(self.upload(), "done")

    def test_microphone_failure_does_not_reload_the_engines(self) -> None:
        """An unplugged microphone is an error of that consultation only."""
        identifier, microphone = self.record()
        microphone.blocks.put(RuntimeError("The microphone was unplugged."))
        view = self.wait_status(identifier, "error")
        self.assertEqual(view["error"], "The microphone was unplugged.")
        self.assertEqual((self.state(), self.sessions_opened), ("ready", 1))
        self.assertIn('"microphone_failed"', (self.data / "usage.jsonl").read_text())

    def test_silence_ends_in_a_clear_error(self) -> None:
        """Nobody spoke: that is no engine failure, so the models stay loaded."""
        for text in ("  ", "[SONIDO DE PUERTA]"):
            with self.subTest(text=text):
                self.engines.text = text
                view = self.wait_status(self.upload(), "error")
                self.assertIn("No speech", view["error"])
                self.wait(lambda: self.state() == "ready")
        self.assertEqual(self.sessions_opened, 1)

    def test_delete_leaves_no_clinical_text(self) -> None:
        """Only the usage line without words survives a deletion."""
        engine_log = self.data / "engines" / "runtime" / "whisper.log"
        engine_log.parent.mkdir(parents=True)
        engine_log.write_text(f"error near: {SPOKEN}")
        identifier, microphone = self.record()
        microphone.blocks.put(SECOND_OF_AUDIO)
        self.request("POST", f"/v1/consultations/{identifier}/finish")
        self.wait_status(identifier, "done")
        path = f"/v1/consultations/{identifier}"
        status, body, _ = self.request("DELETE", path)
        self.assertEqual((status, body), (204, b""))
        self.assert_error(self.request("GET", path), 404, "not_found")
        kept = {
            path.relative_to(self.data).as_posix(): path.read_text()
            for path in self.data.rglob("*")
            if path.is_file()
        }
        self.assertEqual(set(kept), {"usage.jsonl", "engines/runtime/whisper.log"})
        self.assertNotIn("palpitaciones", "".join(kept.values()))
        usage = json.loads(kept["usage.jsonl"])
        self.assertEqual((usage["status"], usage["audio_seconds"]), ("done", 1.0))
        self.assertEqual(usage["models"]["speech"], "whisper_small_q8_0")

    def test_uncollected_consultations_expire(self) -> None:
        """Only the clock since the end counts, and an active one never expires."""
        ended = self.upload()
        self.wait_status(ended, "done")
        active, _ = self.record()
        day = 24 * 3600
        now = consultations.monotonic()
        with patch.object(consultations, "monotonic", return_value=now + day - 60):
            self.service.delete_expired()
        self.assertEqual(self.view(ended)["status"], "done")
        with patch.object(consultations, "monotonic", return_value=now + 2 * day):
            self.service.delete_expired()
        missing = self.request("GET", f"/v1/consultations/{ended}")
        self.assert_error(missing, 404, "not_found")
        self.assertFalse((self.data / "consultations" / ended).exists())
        self.assertEqual(self.view(active)["status"], "recording")

    def test_expiry_survives_a_restart(self) -> None:
        """A restarted box deletes old leftovers and keeps recent ones."""
        recent = self.upload()
        self.wait_status(recent, "done")
        self.wait(lambda: self.state() == "ready")
        old = self.upload()
        view = self.wait_status(old, "done") | {"created_at": "2020-01-01T00:00:00Z"}
        record = self.data / "consultations" / old / "consultation.json"
        record.write_text(json.dumps(view))
        restored = self.new_service()
        self.assertEqual(restored.get(recent).status, "done")
        with self.assertRaises(consultations.ConsultationError):
            restored.get(old)
        self.assertFalse(record.parent.exists())

    def test_close_ends_the_recording_and_every_engine(self) -> None:
        """Stopping the box keeps the transcript so far and leaves no process."""
        identifier, microphone = self.record()
        microphone.blocks.put(SECOND_OF_AUDIO)
        self.wait(lambda: self.view(identifier)["transcript"])
        self.http.should_exit = True
        self.wait(lambda: not self.service._thread.is_alive())
        self.service.close()
        self.assertTrue(microphone.closed)
        self.assertEqual(len(self.engines.processes), 2)
        for process in self.engines.processes:
            self.assertIsNotNone(process.poll())
        restored = self.new_service()
        view = restored.view(restored.get(identifier))
        self.assertEqual((view["status"], view["transcript"]), ("error", SPOKEN))
        self.assertIn("stopped", view["error"])

    def test_restart_after_a_crash_keeps_consultations_deletable(self) -> None:
        """A half-done consultation comes back as an error, a half upload is dropped."""
        identifier = self.upload()
        view = self.wait_status(identifier, "done") | {"status": "recording"}
        record = self.data / "consultations" / identifier / "consultation.json"
        record.write_text(json.dumps(view))
        partial = self.service.new_directory()
        (partial / "upload.wav").write_bytes(b"RIFF")
        restored = self.new_service()
        self.assertEqual(
            restored.view(restored.get(identifier))["error"],
            "The box restarted during this consultation.",
        )
        self.assertFalse(partial.exists())
        restored.delete(identifier)
        self.assertEqual(list((self.data / "consultations").iterdir()), [])

    def test_cors_is_closed_by_default(self) -> None:
        """A foreign page gets neither a preflight nor a readable answer."""
        origin = {"Origin": "https://other.example"}
        preflight = origin | {"Access-Control-Request-Method": "GET"}
        status, _, headers = self.request(
            "OPTIONS", "/v1/status", headers=preflight, code=None
        )
        self.assertEqual(status, 401)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        _, _, headers = self.request("GET", "/v1/status", headers=origin)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertEqual(headers["Cache-Control"], "no-store")


class AllowedOriginTests(ServerTests):
    """A page hosted elsewhere and named with --allow-origin."""

    allow_origins = ("https://scribe.example",)
    origin = {"Origin": "https://scribe.example"}

    def test_preflight_needs_no_code_but_a_named_origin(self) -> None:
        """Only the exact origin passes, without credentials or wildcards."""
        ask = {
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "authorization,content-type",
        }
        status, _, headers = self.request(
            "OPTIONS", "/v1/consultations/x", headers=self.origin | ask, code=None
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            headers["Access-Control-Allow-Origin"], "https://scribe.example"
        )
        self.assertEqual(headers["Access-Control-Allow-Methods"], "GET, POST, DELETE")
        for name in ("Authorization", "Content-Type"):
            self.assertIn(name, headers["Access-Control-Allow-Headers"])
        self.assertIn("Origin", headers["Vary"])
        self.assertNotIn("Access-Control-Allow-Credentials", headers)
        status, _, headers = self.request(
            "OPTIONS",
            "/v1/status",
            headers={"Origin": "https://scribe.example.evil"} | ask,
            code=None,
        )
        self.assertEqual(status, 400)
        self.assertNotIn("Access-Control-Allow-Origin", headers)

    def test_errors_and_events_are_readable_by_the_named_origin(self) -> None:
        """401, 404, 500 and the event stream repeat the allowed origin."""
        identifier = self.upload()
        self.wait_status(identifier, "done")
        answers = {
            401: self.request("GET", "/v1/status", headers=self.origin, code="wrong"),
            404: self.request("GET", "/v1/consultations/x", headers=self.origin),
            200: self.request(
                "GET", f"/v1/consultations/{identifier}/events", headers=self.origin
            ),
        }
        with patch.object(self.service, "status", side_effect=RuntimeError):
            answers[500] = self.request("GET", "/v1/status", headers=self.origin)
        for status, answer in answers.items():
            with self.subTest(status=status):
                self.assertEqual(answer[0], status)
                self.assertEqual(
                    answer[2]["Access-Control-Allow-Origin"], self.origin["Origin"]
                )

    def test_wildcards_and_paths_are_not_origins(self) -> None:
        """An origin is a scheme and a host."""
        for origin in ("*", "https://*.example", "scribe.example", "https://a.b/c"):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                server.create_app(self.service, code=CODE, allow_origins=(origin,))


class StaticPageTests(ServerTests):
    """The page itself loads without a code."""

    def setUp(self) -> None:
        """Serve a two-file client."""
        self.web = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.web / "index.html").write_text("<title>Scribnic</title>")
        (self.web / "app.js").write_text("export {}")
        super().setUp()

    def test_page_and_script_types(self) -> None:
        """Scripts have the type that browsers require for modules."""
        status, body, headers = self.request("GET", "/", code=None)
        self.assertEqual((status, body), (200, b"<title>Scribnic</title>"))
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        _, _, headers = self.request("GET", "/app.js", code=None)
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        answer = self.request("GET", "/missing.js", code=None)
        self.assert_error(answer, 404, "not_found")


class OfflineSpeechTests(ServerTests):
    """A workflow that needs the complete recording."""

    workflow = "whisper_tiny_q8_0_bonsai"

    def test_uploads_work_and_the_microphone_is_refused(self) -> None:
        """Live audio needs a streaming speech step."""
        answer = self.request("POST", "/v1/consultations", {"source": "microphone"})
        self.assert_error(answer, 422, "invalid_input")
        self.assertEqual(self.wait_status(self.upload(), "done")["transcript"], SPOKEN)


@unittest.skipUnless(HAS_SERVE, "serve extra not installed")
class StartupTests(unittest.TestCase):
    """Options and files are checked before any model loads."""

    def setUp(self) -> None:
        """Use an empty private directory."""
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_access_code_is_random_private_and_stable(self) -> None:
        """The first start creates it; later starts read it."""
        code = server.access_code(self.data / "one")
        self.assertRegex(code, r"^([a-z2-9]{4}-){3}[a-z2-9]{4}$")
        self.assertEqual(server.access_code(self.data / "one"), code)
        self.assertNotEqual(server.access_code(self.data / "two"), code)
        if os.name == "posix":
            mode = stat.S_IMODE((self.data / "one").stat().st_mode)
            self.assertEqual(mode, 0o600)

    def test_weak_codes_are_refused(self) -> None:
        """A chosen code needs a minimum length."""
        path = self.data / "code"
        path.touch(mode=0o600)
        path.write_text("1234\n")
        with self.assertRaisesRegex(ValueError, "at least 12"):
            server.access_code(path)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_shared_directories_and_code_files_are_refused(self) -> None:
        """Other accounts of the box must not read patients' data."""
        created = server.private_directory(self.data / "new")
        self.assertEqual(stat.S_IMODE(created.stat().st_mode), 0o700)
        created.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "chmod"):
            server.private_directory(created)

    def test_unsuitable_options_fail_before_loading(self) -> None:
        """Each message says what to change."""
        with self.assertRaisesRegex(ValueError, "--tls-key"):
            server.serve("whisper_bonsai_streaming", tls_cert=Path("cert.pem"))
        with (
            patch.object(server, "open_workflow") as opened,
            self.assertRaisesRegex(ValueError, "transcript step"),
        ):
            server.serve("lfm3_audio_note", port=0, data_directory=self.data / "data")
        opened.assert_not_called()

    def test_plain_http_beyond_this_machine_is_warned_about(self) -> None:
        """Loopback and HTTPS need no warning."""
        for host, encrypted, warned in (
            ("127.0.0.1", False, False),
            ("0.0.0.0", False, True),
            ("192.168.1.5", False, True),
            ("192.168.1.5", True, False),
        ):
            messages: list[str] = []
            server._announce_address(
                messages.append, host=host, port=1, encrypted=encrypted
            )
            with self.subTest(host=host, encrypted=encrypted):
                self.assertEqual("WARNING" in " ".join(messages), warned)


class MissingExtraTests(unittest.TestCase):
    """The base installation explains how to serve."""

    def test_missing_extra_is_actionable(self) -> None:
        """The CLI imports the server lazily."""
        from scribnic.cli import main

        error = ModuleNotFoundError("No module named 'uvicorn'", name="uvicorn")
        real_import = __import__

        def without_server(name: str, *arguments: object, **options: object) -> object:
            """Fail only the lazy import of the server module."""
            if name == "server":
                raise error
            return real_import(name, *arguments, **options)

        stderr = io.StringIO()
        with (
            patch("builtins.__import__", without_server),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            main(["serve"])
        self.assertIn("scribnic[serve]", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
