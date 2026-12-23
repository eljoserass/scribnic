"""Speech recognition inside this process, cut at pauses, without real weights."""

import math
import tempfile
import threading
import unittest
from array import array
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import transcribe_cpp

from scribnic import application
from scribnic.audio_stream import PCMRecording, TranscriptUpdate
from scribnic.backends.speech_pieces import PieceSettings, cut_at_pauses
from scribnic.backends.transcribe_cpp import TranscribeCpp
from scribnic.config import load_workflow, validate_settings
from scribnic.downloads import PreparedStep

RATE = 16_000


def tone(seconds: float) -> bytes:
    """Return a loud tone, which stands for speech without any pause."""
    samples = (
        int(9000 * math.sin(index / 5)) for index in range(round(seconds * RATE))
    )
    return array("h", samples).tobytes()


def silence(seconds: float) -> bytes:
    """Return digital silence."""
    return bytes(round(seconds * RATE) * 2)


def blocks(pcm: bytes) -> Iterator[bytes]:
    """Split audio as a microphone delivers it, 200 ms at a time."""
    for start in range(0, len(pcm), 6400):
        yield pcm[start : start + 6400]


class CutTests(unittest.TestCase):
    """Where a recording is cut, and that nothing is lost or repeated."""

    def seconds(self, pcm: bytes, **limits: float) -> list[float]:
        """Return the length of every piece after checking that they add up."""
        pieces = list(cut_at_pauses(blocks(pcm), PieceSettings(**limits)))
        self.assertEqual(b"".join(pieces), pcm)
        return [round(len(piece) / 2 / RATE, 1) for piece in pieces]

    def test_cuts_inside_the_first_pause_after_the_minimum(self) -> None:
        """A pause before the minimum is not used; the next one is."""
        pcm = tone(2) + silence(0.6) + tone(3) + silence(0.6) + tone(2)
        self.assertEqual(self.seconds(pcm), [5.8, 2.4])

    def test_speech_without_pauses_is_cut_before_the_maximum(self) -> None:
        """Someone who never pauses still gets text."""
        lengths = self.seconds(tone(25))
        self.assertLessEqual(max(lengths), 10)
        self.assertGreaterEqual(min(lengths[:-1]), 4)

    def test_without_a_pause_it_prefers_the_quietest_moment(self) -> None:
        """A short dip, such as a breath, is better than the middle of a word."""
        lengths = self.seconds(tone(7) + silence(0.2) + tone(5))
        self.assertEqual(lengths[0], 7.1)

    def test_limits_that_leave_no_room_are_rejected(self) -> None:
        """A wrong setting fails before a model is loaded."""
        for limits in ((10, 10), (0, 5), (True, 9), (4, math.inf), ("4", 9)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                PieceSettings(min_piece_seconds=limits[0], max_piece_seconds=limits[1])


class FakeSession:
    """Answer each piece with the next prepared words, or fail."""

    def __init__(self, answers: list[object]) -> None:
        """Keep what to answer and count what was asked."""
        self.answers = answers
        self.requests: list[tuple[int, dict]] = []
        self.closed = False

    def run(self, samples: array, **options: object) -> object:
        """Return the next answer."""
        self.requests.append((len(samples), options))
        answer = self.answers.pop(0) if self.answers else []
        if isinstance(answer, Exception):
            raise answer
        words = [
            SimpleNamespace(text=text, t0_ms=start, t1_ms=end)
            for text, start, end in answer
        ]
        return SimpleNamespace(text=" ".join(word.text for word in words), words=words)

    def close(self) -> None:
        """Record the release."""
        self.closed = True


class BackendTests(unittest.TestCase):
    """What the workflow receives from the engine."""

    def setUp(self) -> None:
        """Replace only the model: the installed package is the real one."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.sessions: list[FakeSession] = []
        self.answers: list[object] = []
        self.loads: list[tuple[object, dict]] = []

        def load(path: object, **options: object) -> object:
            """Stand for transcribe_cpp.Model."""
            self.loads.append((path, options))
            session = FakeSession(self.answers)
            self.sessions.append(session)
            return SimpleNamespace(
                backend="CPU", session=lambda **_: session, close=lambda: None
            )

        self.enterContext(patch.object(transcribe_cpp, "Model", load))
        self.step = load_workflow("nemotron_bonsai_streaming").steps[0]
        weights = self.root / "model.gguf"
        weights.write_bytes(b"fake weights")
        self.backend = TranscribeCpp(self.step, PreparedStep(self.root, weights))
        self.addCleanup(self.backend.close)

    def recognize(
        self, pcm: bytes, cancel: threading.Event | None = None
    ) -> tuple[object, list[TranscriptUpdate]]:
        """Send audio as a microphone would and collect the updates."""
        updates: list[TranscriptUpdate] = []
        recording = PCMRecording(
            blocks(pcm),
            self.root / "recording.wav",
            on_update=updates.append,
            cancel=cancel,
        )
        with recording:
            return self.backend.run_stream(recording), updates

    def test_pieces_become_one_transcript_with_times_of_the_recording(self) -> None:
        """The second piece starts where the first one was cut."""
        self.answers += [
            [("Buenos", 100, 400), ("días.", 500, 4900)],
            [("Pase.", 1500, 1900)],
        ]
        output, updates = self.recognize(tone(5) + silence(0.6) + tone(2))
        first, second = output.artifact.segments
        self.assertEqual((first.text, second.text), ("Buenos días.", "Pase."))
        self.assertAlmostEqual(second.start, 5.2 + 1.5)
        self.assertEqual(output.metadata["pieces"]["requests"], 2)
        self.assertEqual(len(self.loads), 1)
        size, options = self.sessions[0].requests[0]
        self.assertEqual(size, 5.2 * RATE)
        self.assertEqual(options, {"language": "es", "timestamps": "word"})
        # Published text only grows, and says so.
        texts = [update.text for update in updates]
        self.assertEqual(texts[0], "Buenos días.")
        for earlier, later in zip(texts, texts[1:], strict=False):
            self.assertTrue(later.startswith(earlier))
        self.assertTrue(all(update.settled == len(update.text) for update in updates))
        self.assertEqual((updates[-1].final, texts[-1]), (True, output.artifact.text))

    def test_questions_in_a_row_are_separated(self) -> None:
        """The model leaves no space before an opening question mark."""
        self.answers.append([("duele?¿Desde", 0, 900), ("cuándo?", 950, 1200)])
        output, _ = self.recognize(tone(2))
        self.assertEqual(output.artifact.text, "duele? ¿Desde cuándo?")

    def test_silence_gives_an_empty_transcript(self) -> None:
        """The workflow then refuses to write a note."""
        output, _ = self.recognize(silence(6))
        self.assertEqual(output.artifact.text, "")

    def test_text_without_times_is_an_error(self) -> None:
        """Losing the words silently would drop them from the note."""
        with patch.object(
            FakeSession, "run", return_value=SimpleNamespace(text="Hola", words=[])
        ):
            with self.assertRaisesRegex(ValueError, "without requested word"):
                self.recognize(tone(2))

    def test_a_failed_engine_is_released_and_loaded_again(self) -> None:
        """One bad recording must not spoil the ones after it."""
        self.answers.append(transcribe_cpp.BackendError("device lost"))
        with self.assertRaisesRegex(ValueError, "device lost"):
            self.recognize(tone(2))
        self.assertTrue(self.sessions[0].closed)
        self.answers.append([("Hola.", 0, 500)])
        output, _ = self.recognize(tone(2))
        self.assertEqual(output.artifact.text, "Hola.")
        self.assertEqual(len(self.loads), 2)

    def test_a_model_that_cannot_load_is_explained(self) -> None:
        """The clinician's page shows this text."""
        error = transcribe_cpp.TranscribeError("bad file")
        with patch.object(transcribe_cpp, "Model", side_effect=error):
            with self.assertRaisesRegex(ValueError, "did not load: bad file"):
                self.backend.start()

    def test_context_and_vocabulary_reach_the_engine(self) -> None:
        """Models without word times still place each piece in the recording."""
        settings = self.step.model.settings | {
            "vocabulary": ["enalapril"],
            "context": "Consulta médica.",
            "word_times": False,
        }
        self.backend.step = replace(
            self.step, model=replace(self.step.model, settings=settings)
        )
        validate_settings(self.backend.step)
        self.answers += [[("Toma enalapril.", 0, 0)], [("Pase.", 0, 0)]]
        output, _ = self.recognize(tone(5) + silence(0.6) + tone(2))
        self.assertEqual(output.artifact.text, "Toma enalapril. Pase.")
        self.assertAlmostEqual(output.artifact.segments[0].end, 7.6)
        _, options = self.sessions[0].requests[0]
        self.assertEqual(
            options,
            {
                "language": "es",
                "timestamps": "none",
                "vocabulary": ["enalapril"],
                "prompt": "Consulta médica.",
            },
        )
        for wrong in ({"vocabulary": "enalapril"}, {"context": 3}, {"word_times": 1}):
            step = replace(
                self.step,
                model=replace(
                    self.step.model, settings=self.step.model.settings | wrong
                ),
            )
            with self.assertRaises(ValueError):
                validate_settings(step)

    def test_cancelling_stops_after_the_piece_in_progress(self) -> None:
        """The engine is not interrupted, but nothing else is sent to it."""
        cancel = threading.Event()
        self.answers += [[("Uno.", 0, 500)], [("Dos.", 0, 500)]]
        answer = FakeSession.run

        def run(session: FakeSession, *arguments: object, **options: object) -> object:
            """Cancel while the first piece is being recognized."""
            cancel.set()
            return answer(session, *arguments, **options)

        with patch.object(FakeSession, "run", run):
            with self.assertRaises(InterruptedError):
                self.recognize(tone(5) + silence(0.6) + tone(5), cancel)
        self.assertEqual(len(self.sessions[0].requests), 1)


class ConfigurationTests(unittest.TestCase):
    """The preset, and what is rejected before downloading 740 MB."""

    def test_it_is_the_workflow_for_recordings(self) -> None:
        """The command line and the box start with it."""
        workflow = load_workflow(application.RECORDING_WORKFLOW)
        self.assertEqual(workflow.steps[0].backend, "transcribe_cpp")

    def test_impossible_steps_are_rejected(self) -> None:
        """A wrong preset fails when it is read."""
        step = load_workflow("nemotron_bonsai_streaming").steps[0]
        validate_settings(step)
        model = step.model
        cases = (
            replace(step, model=replace(model, output="diarized_transcript")),
            replace(step, model=replace(model, filename="weights.bin")),
            replace(step, runtime=replace(step.runtime, engine="whisper_cpp")),
            replace(
                step,
                model=replace(
                    model, settings=model.settings | {"max_piece_seconds": 4}
                ),
            ),
            replace(
                step, model=replace(model, settings=model.settings | {"mode": "live"})
            ),
        )
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate_settings(case)


if __name__ == "__main__":
    unittest.main()
