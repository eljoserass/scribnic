"""Verify recording from the CLI down to saved artifacts, with fake audio."""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

from rich.console import Console
from test_microphone import BLOCK, fake_device
from test_workflow import FakeBackend

from scribnic import cli, open_workflow, wav_chunks
from scribnic.application import RECORDING_WORKFLOW, record
from scribnic.artifacts import StepOutput, Transcript
from scribnic.audio_stream import PCMRecording, TranscriptUpdate
from scribnic.config import load_workflow
from scribnic.keyboard import EnterKey
from scribnic.microphone import Microphone
from scribnic.recording_screen import RecordingScreen
from scribnic.streaming import streaming_step


class _StreamingBackend(FakeBackend):
    """Publish one snapshot per block, as a recognizer that keeps pace would."""

    def run_stream(self, source: PCMRecording) -> StepOutput:
        """Read the whole input and return its transcript."""
        for index, _ in enumerate(source):
            source.notify(f"bloque {index}", settled=6)
        source.notify("tengo tos", final=True)
        return StepOutput(Transcript.from_text("tengo tos"), {})


def fake_sessions(events: list):
    """Open workflows with fake models, keeping their real configuration."""

    def session(config, **_):
        return open_workflow(
            config, backend_factory=lambda step: _StreamingBackend(step, events)
        )

    return patch("scribnic.application.open_workflow", session)


class RecordTests(unittest.TestCase):
    """Exercise the application entry point with a fake device and fake models."""

    def test_default_workflow_declares_a_streaming_step(self) -> None:
        """The command without arguments must always have something to run."""
        config = load_workflow(RECORDING_WORKFLOW)
        self.assertEqual(streaming_step(config, "note").name, "speech")

    def test_model_loads_before_the_device_and_queued_audio_is_saved(self) -> None:
        """Nothing is captured while loading, and stop does not cut the queue."""
        events: list = []
        updates: list[TranscriptUpdate] = []
        with (
            tempfile.TemporaryDirectory() as directory,
            fake_sessions(events),
            fake_device() as device,
            patch.object(_StreamingBackend, "start", return_value=0.0) as start,
        ):

            def on_recording(source: Microphone) -> None:
                """Queue audio and stop before the recognizer reads any of it."""
                start.assert_called_once()
                for _ in range(4):
                    device.receive(BLOCK)
                source.stop()

            result = record(
                Microphone(),
                directory,
                on_recording=on_recording,
                on_update=updates.append,
            )
            self.assertEqual(
                b"".join(wav_chunks(result.source.path)), BLOCK.tobytes() * 5
            )
        self.assertAlmostEqual(result.source.duration, 0.5)
        self.assertIsNotNone(result.note)
        self.assertTrue(updates[-1].final)
        self.assertEqual(updates[-1].settled, len(updates[-1].text))

    def test_rejects_file_workflow_and_missing_device_before_loading(self) -> None:
        """Configuration errors must not cost a model load."""
        with tempfile.TemporaryDirectory() as directory, fake_device():
            with patch("scribnic.application.open_workflow") as opened:
                with self.assertRaisesRegex(ValueError, "nemotron_bonsai_streaming"):
                    record(Microphone(), directory, workflow="whisper_bonsai")
                with self.assertRaisesRegex(RuntimeError, "is not an input device"):
                    record(Microphone("absent"), directory)
                opened.assert_not_called()


class _Source:
    """A microphone's visible state, set by each test."""

    name = "Conference microphone with a very long product name"
    level = 0.0
    captured_seconds = 0.0
    queued_seconds = 0.0


def render(screen: RecordingScreen, *, width: int = 100, height: int = 30) -> str:
    """Draw one frame as plain text in a terminal of the given size."""
    console = Console(
        file=io.StringIO(), width=width, height=height, force_terminal=False
    )
    console.print(screen)
    return console.file.getvalue()


class RecordingScreenTests(unittest.TestCase):
    """Check that the screen fits, and reports only what needs attention."""

    def test_frames_fit_every_terminal_and_keep_the_newest_text(self) -> None:
        """Long transcripts and small terminals never push out status or keys."""
        source = _Source()
        source.captured_seconds = 4000
        screen = RecordingScreen(source)
        words = " ".join(f"palabra{index}" for index in range(20_000))
        screen.update(TranscriptUpdate(words, 4000, settled=len(words) - 20))
        for width, height in ((200, 60), (100, 30), (60, 20), (40, 12), (30, 9)):
            with self.subTest(width=width, height=height):
                lines = render(screen, width=width, height=height).splitlines()
                self.assertLessEqual(len(lines), height)
                self.assertLessEqual(max(map(len, lines)), width)
                self.assertIn("Recording  66:40", lines[1])
                self.assertIn("palabra19999", "\n".join(lines))
                self.assertIn("Enter finish · Ctrl+C", lines[-1])

    def test_only_revisable_text_is_dim(self) -> None:
        """A clinician can tell which words may still change."""
        screen = RecordingScreen(_Source())
        screen.update(TranscriptUpdate("estable dudoso", 10, settled=7))
        console = Console(file=io.StringIO(), width=80, force_terminal=True)
        console.print(screen)
        frame = console.file.getvalue()
        self.assertIn("estable\x1b[2m dudoso", frame)

    def test_notices_for_silence_backlog_and_remaining_work(self) -> None:
        """Show each notice only once it matters."""
        source = _Source()
        screen = RecordingScreen(source)
        source.captured_seconds = 2
        self.assertNotIn("No sound", render(screen))
        source.captured_seconds = 6
        self.assertIn("No sound yet", render(screen))
        source.level = 0.6
        with patch("scribnic.recording_screen.METER_SECONDS", 0):
            render(screen)
        source.level = 0.0  # A pause after speech is not a muted microphone.
        self.assertNotIn("No sound", render(screen))
        source.queued_seconds = 3
        self.assertNotIn("waiting", render(screen))
        source.queued_seconds = 14
        self.assertIn("14 s of audio waiting", render(screen))
        screen.finishing = True
        self.assertIn("Processing the recording", render(screen))
        screen.update(TranscriptUpdate("hola", 2))
        frame = render(screen)
        self.assertIn("Transcribing the last 4 s", frame)
        self.assertNotIn("Enter", frame)


class CommandTests(unittest.TestCase):
    """Check option handling, which must fail before anything is opened."""

    def fails(self, *arguments: str) -> str:
        """Run the command, expecting a usage error, and return its message."""
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            patch("scribnic.cli.record") as recorded,
            patch("scribnic.cli.execute") as executed,
            self.assertRaises(SystemExit) as raised,
        ):
            cli.main(["run", *arguments])
        self.assertEqual(raised.exception.code, 2)
        recorded.assert_not_called()
        executed.assert_not_called()
        return " ".join(stderr.getvalue().replace("│", " ").split())

    def test_misplaced_options_explain_themselves(self) -> None:
        """Each input kind rejects the options of the other."""
        self.assertIn("needs a workflow", self.fails("visit.wav"))
        self.assertIn(
            "selects a microphone",
            self.fails("visit.wav", "--workflow", "x", "--device", "1"),
        )
        self.assertIn("always live", self.fails("--realtime"))

    def test_recording_needs_a_terminal(self) -> None:
        """A script must not start a recording that it cannot end."""
        with patch.object(sys, "stdin", io.StringIO()):
            self.assertIn("interactive terminal", self.fails())


@unittest.skipIf(sys.platform == "win32", "Pseudo-terminals need POSIX.")
class TerminalRecordingTests(unittest.TestCase):
    """Drive the real command and keyboard through a pseudo-terminal."""

    def setUp(self) -> None:
        """Open a pseudo-terminal as this process's standard input."""
        import pty

        self.keyboard, terminal = pty.openpty()
        self.stdin = os.fdopen(terminal, "r")
        self.addCleanup(os.close, self.keyboard)
        self.addCleanup(self.stdin.close)
        replaced = patch.object(sys, "stdin", self.stdin)
        replaced.start()
        self.addCleanup(replaced.stop)

    def test_enter_calls_back_once_and_the_terminal_is_restored(self) -> None:
        """Other keys do nothing; echo returns when listening ends."""
        import termios

        before = termios.tcgetattr(self.stdin)
        pressed = threading.Event()
        with EnterKey(pressed.set):
            self.assertFalse(termios.tcgetattr(self.stdin)[3] & termios.ECHO)
            os.write(self.keyboard, b"abc")
            self.assertFalse(pressed.wait(0.3))
            os.write(self.keyboard, b"\r")
            self.assertTrue(pressed.wait(5))
        self.assertEqual(termios.tcgetattr(self.stdin), before)

    def run_command(self, directory: Path, act) -> tuple[str, str, int]:
        """Record with fake audio while `act` plays the user on another thread."""

        class _Screen(io.StringIO):
            """Accept Rich's full terminal output."""

            def isatty(self) -> bool:
                """Report a terminal."""
                return True

        stdout, stderr, code = io.StringIO(), _Screen(), 0

        def user(device) -> None:
            """Wait for the first transcript on screen, speak, then act."""
            while "bloque" not in stderr.getvalue():
                time.sleep(0.01)
            for _ in range(3):
                device.receive(BLOCK)
            act(device)

        with (
            fake_device() as device,
            fake_sessions([]),
            patch.dict(os.environ, {"TERM": "xterm-256color"}),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            thread = threading.Thread(target=user, args=(device,), daemon=True)
            thread.start()
            try:
                cli.main(["run", "--output-dir", str(directory), "--format", "json"])
            except SystemExit as error:
                code = error.code
            thread.join()
        return stdout.getvalue(), stderr.getvalue(), code

    def test_enter_finishes_with_one_json_document_and_a_clean_terminal(self) -> None:
        """The live screen stays on stderr and leaves the main screen intact."""
        with tempfile.TemporaryDirectory() as directory:
            stdout, stderr, code = self.run_command(
                Path(directory), lambda _: os.write(self.keyboard, b"\r")
            )
            self.assertEqual(code, 0)
            result = json.loads(stdout)
            self.assertEqual(result["status"], "success")
            self.assertTrue((Path(directory) / "report.html").is_file())
        self.assertEqual(stderr.count("\x1b[?1049h"), 1)
        self.assertEqual(stderr.count("\x1b[?1049l"), 1)
        self.assertIn("✓ Recorded 00:00", _plain(stderr))

    def test_muted_microphone_writes_no_note(self) -> None:
        """Silence is an error, and the file is not offered for processing."""
        silence = array("h", bytes(len(BLOCK) * 2))
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("test_microphone.BLOCK", silence),
                patch("test_recording.BLOCK", silence),
            ):
                stdout, stderr, code = self.run_command(
                    Path(directory), lambda _: os.write(self.keyboard, b"\r")
                )
            self.assertFalse((Path(directory) / "note.json").exists())
        self.assertEqual((stdout, code), ("", 1))
        self.assertIn("recorded only silence", stderr)
        self.assertNotIn("scribnic run", stderr)

    def test_interrupt_and_disconnection_keep_the_recording(self) -> None:
        """Both exits restore the terminal and say how to process the audio."""
        import _thread

        for act, expected in (
            (lambda _: _thread.interrupt_main(), 130),
            (lambda device: device.stopped(), 1),
        ):
            with (
                self.subTest(expected),
                tempfile.TemporaryDirectory() as directory,
            ):
                stdout, stderr, code = self.run_command(Path(directory), act)
                self.assertEqual(code, expected, _plain(stderr))
                self.assertEqual(stdout, "")
                self.assertTrue(stderr.count("\x1b[?1049l"))
                self.assertIn("The recording is kept", stderr)
                (path,) = (Path(directory) / "runtime").glob("recording-*.wav")
                self.assertIn(str(path), stderr)
                pcm = array("h", b"".join(wav_chunks(path)))
                self.assertEqual(len(pcm), 4 * len(BLOCK))


def _plain(text: str) -> str:
    """Remove the styling between the words of one printed line."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


if __name__ == "__main__":
    unittest.main()
