"""A recording in which nobody speaks must never become a clinical note."""

import tempfile
import unittest
import wave
from collections.abc import Iterator
from pathlib import Path

from scribnic import (
    AudioFile,
    DiarizedTranscript,
    NoSpeechError,
    Note,
    SpeakerSegment,
    TextSegment,
    Transcript,
    WorkflowRunError,
    WorkflowSession,
    load_workflow,
    open_workflow,
)
from scribnic.artifacts import Artifact, StepOutput
from scribnic.audio_stream import PCMRecording
from scribnic.backends.transcription_formats import parse_segments
from scribnic.config import StepConfig
from scribnic.sound_labels import contains_words, remove_sound_labels

SILENT_TRANSCRIPTS = (
    Transcript(()),
    Transcript.from_text(" \n "),
    Transcript.from_text("[MÚSICA]"),
    Transcript.from_text("(sonido de una puerta)\n[Teléfono]"),
    Transcript.from_text("♪ ♪ ..."),
    DiarizedTranscript((SpeakerSegment("[BLANK_AUDIO]", "S01", 0, 1),)),
)


def words(*texts: str) -> list[TextSegment]:
    """Build one-second segments, as word timestamps arrive from the windows."""
    return [TextSegment(text, i, i + 1) for i, text in enumerate(texts)]


def texts(segments: list[TextSegment]) -> list[str]:
    """Read back only the text of some segments."""
    return [segment.text for segment in segments]


class SoundLabelTests(unittest.TestCase):
    """Removing text is conservative; recognizing an empty recording is not."""

    def test_labels_are_not_words(self) -> None:
        """Listed or not, a short bracketed label is no evidence of speech."""
        for transcript in SILENT_TRANSCRIPTS:
            with self.subTest(text=transcript.text):
                self.assertFalse(contains_words(transcript.text))

    def test_any_spoken_word_counts(self) -> None:
        """One word is enough, and long bracketed passages are written text."""
        passage = (
            "(paciente que refiere dolor torácico opresivo desde ayer por la noche)"
        )
        for text in ("Sí", "[MÚSICA] Tengo tos.", "39", passage, "[sin cerrar"):
            with self.subTest(text=text):
                self.assertTrue(contains_words(text))

    def test_labels_are_removed_whole_or_split_into_words(self) -> None:
        """Windowed recognition returns one segment per word."""
        cases = (
            (words("[MÚSICA]"), []),
            (words("[BLANK_AUDIO]", "Hola."), ["Hola."]),
            (words("Hola.", "[Música", "de", "fondo]", "Pase."), ["Hola.", "Pase."]),
            (words("(aplausos) Buenos días."), ["Buenos días."]),
        )
        for segments, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(texts(remove_sound_labels(segments)), expected)

    def test_other_bracketed_text_is_kept_unchanged(self) -> None:
        """A cough or crying is clinical, and unclear speech must stay visible."""
        spoken = words(
            "(tos)",
            "[inaudible]",
            "(llanto)",
            "paracetamol (1 g)",
            "(oye música)",
            "[música",
            "La música  me calma.",
        )
        self.assertEqual(remove_sound_labels(spoken), spoken)

    def test_remaining_segments_keep_times_and_speakers(self) -> None:
        """Only the text of an affected segment changes."""
        segments = [SpeakerSegment("[Música] Sí, claro.", "S02", 3, 5, "patient")]
        self.assertEqual(
            remove_sound_labels(segments),
            [SpeakerSegment("Sí, claro.", "S02", 3, 5, "patient")],
        )

    def test_engine_response_with_only_music_is_an_empty_transcript(self) -> None:
        """This is what Whisper returned for silence in the original report."""
        payload = {
            "text": " [MÚSICA]",
            "segments": [{"text": " [MÚSICA]", "start": 0.0, "end": 10.0}],
        }
        self.assertEqual(parse_segments(payload), Transcript(()))


class FakeBackend:
    """Recognize a fixed transcript and record whether a note was requested."""

    def __init__(self, step: StepConfig, transcript: Artifact, calls: list) -> None:
        """Keep the scripted transcript and the shared call log."""
        self.step = step
        self.transcript = transcript
        self.calls = calls

    def start(self) -> float:
        """Represent an already available fake model."""
        return 0.0

    def run(self, source: Artifact) -> StepOutput:
        """Return the scripted transcript, or an invented note."""
        self.calls.append(self.step.name)
        if self.step.model.output == "note":
            return StepOutput(Note("Paciente con dolor abdominal."))
        return StepOutput(self.transcript)

    def run_stream(self, source: PCMRecording) -> StepOutput:
        """Consume the whole input before returning the scripted transcript."""
        for _ in source:
            pass
        return self.run(source)

    def process_ids(self) -> tuple[int, ...]:
        """The fake owns no process."""
        return ()

    def close(self) -> None:
        """The fake owns no resources."""


class NoSpeechWorkflowTests(unittest.TestCase):
    """The rule belongs to the core, whatever produced the transcript."""

    def session(
        self, transcript: Artifact, *, workflow: str = "whisper_bonsai"
    ) -> WorkflowSession:
        """Open a bundled workflow whose speech step returns a fixed transcript."""
        self.calls = []
        return open_workflow(
            load_workflow(workflow),
            backend_factory=lambda step: FakeBackend(step, transcript, self.calls),
        )

    def assert_refused(self, error: NoSpeechError) -> None:
        """Check what a caller can rely on after any refusal."""
        self.assertIsInstance(error, WorkflowRunError)
        self.assertNotIn("note", self.calls)
        self.assertIsNone(error.result.note)
        self.assertEqual(error.result.status, "error")
        self.assertIsNotNone(error.result.transcript)

    def test_file_keeps_audio_and_transcript_but_gets_no_note(self) -> None:
        """The saved run explains the refusal and can be inspected later."""
        transcript = Transcript.from_text("[SONIDO DE PUERTA]")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "quiet.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\0\0" * 16000)
            with self.session(transcript) as session:
                with self.assertRaisesRegex(NoSpeechError, "No speech") as refused:
                    session.run(AudioFile(path), output_dir=root / "run")
            self.assertTrue((root / "run" / "transcript.json").is_file())
            self.assertFalse((root / "run" / "note.txt").exists())
        self.assert_refused(refused.exception)
        self.assertEqual(refused.exception.result.source.path, path.resolve())
        self.assertEqual(refused.exception.result.transcript, transcript)

    def test_stream_keeps_the_recording_but_gets_no_note(self) -> None:
        """A live recording has no other copy, so losing it would be worse."""

        def silence() -> Iterator[bytes]:
            """Deliver one second of digital silence."""
            yield b"\0\0" * 16000

        with tempfile.TemporaryDirectory() as directory:
            with self.session(
                Transcript(()), workflow="whisper_bonsai_streaming"
            ) as session:
                with self.assertRaises(NoSpeechError) as refused:
                    session.run_stream(silence(), output_dir=Path(directory) / "run")
            recording = refused.exception.result.source
            self.assertTrue(recording.path.is_file())
        self.assert_refused(refused.exception)
        self.assertEqual(recording.duration, 1)

    def test_supplied_transcripts_follow_the_same_rule(self) -> None:
        """Recognition and note can be separate calls, as an application does."""
        for transcript in SILENT_TRANSCRIPTS:
            with self.subTest(text=transcript.text):
                with self.session(transcript, workflow="moss_bonsai") as session:
                    with self.assertRaises(NoSpeechError) as refused:
                        session.run(transcript)
                self.assert_refused(refused.exception)

    def test_empty_transcript_is_a_valid_answer_when_no_note_is_requested(self) -> None:
        """Only the note is refused: a transcript of silence is simply empty."""
        with tempfile.TemporaryDirectory() as directory:
            with self.session(
                Transcript(()), workflow="whisper_bonsai_streaming"
            ) as session:
                result = session.run_stream(
                    [b"\0\0" * 16000],
                    output="transcript",
                    output_dir=Path(directory) / "run",
                )
        self.assertEqual(result.status, "success")
        self.assertEqual(result.transcript, Transcript(()))

    def test_one_word_is_enough_for_a_note(self) -> None:
        """The rule must not judge how much was said."""
        with self.session(Transcript(())) as session:
            result = session.run(Transcript.from_text("[MÚSICA] Sí."))
        self.assertIsNotNone(result.note)

    def test_other_failures_are_not_reported_as_silence(self) -> None:
        """Callers may show a specific message for a recording without speech."""

        class Broken(FakeBackend):
            """Fail like an unavailable note server."""

            def run(self, source: Artifact) -> StepOutput:
                """Raise the kind of error adapters report."""
                raise ValueError("Note server unavailable")

        with open_workflow(
            load_workflow("bonsai_note"),
            backend_factory=lambda step: Broken(step, Transcript(()), []),
        ) as session:
            with self.assertRaises(WorkflowRunError) as failed:
                session.run(Transcript.from_text("Tengo tos."))
        self.assertNotIsInstance(failed.exception, NoSpeechError)


if __name__ == "__main__":
    unittest.main()
