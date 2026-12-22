"""Incremental input boundaries and window reconciliation without model downloads."""

import io
import struct
import tempfile
import threading
import unittest
import wave
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from scribnic import Note, Transcript, open_workflow, wav_chunks
from scribnic.artifacts import Artifact, StepOutput, TextSegment
from scribnic.audio_stream import BYTES_PER_SECOND, PCMRecording
from scribnic.backends.openai_transcription import OpenAITranscription
from scribnic.backends.whisper_windowed import (
    WindowSettings,
    _merge,
    transcribe_windows,
)
from scribnic.config import StepConfig, load_workflow, validate_settings
from scribnic.downloads import PreparedStep


class WindowTests(unittest.TestCase):
    """Check processing before EOF, bounded requests and overlap/last-window behavior."""

    def test_boundary_jitter_preserves_word_order_with_explicit_time_ownership(
        self,
    ) -> None:
        """Neighboring words from different windows can straddle the same midpoint."""
        result = _merge(
            [TextSegment("valores", 8.83, 9.12)],
            [TextSegment("alterados", 8.79, 9.27)],
            start=8,
            previous_end=10,
        )
        self.assertEqual([segment.text for segment in result], ["valores", "alterados"])
        self.assertEqual(result[0].end, 9)
        self.assertEqual(result[1].start, 9)
        self.assertLessEqual(result[0].start, result[1].start)

    def test_words_seen_by_only_one_window_are_kept(self) -> None:
        """Voice detection can drop a short word that the other window recognized."""
        early = [TextSegment("tengo", 7.0, 7.4), TextSegment("fiebre", 9.4, 9.8)]
        late = [TextSegment("sí", 8.2, 8.5), TextSegment("mucha", 12.0, 12.4)]
        cases = (
            (early, [], ["tengo", "fiebre"]),
            (early, late[1:], ["tengo", "fiebre", "mucha"]),
            (early[:1], late, ["tengo", "sí", "mucha"]),
        )
        for previous, current, expected in cases:
            with self.subTest(expected=expected):
                merged = _merge(previous, current, start=8, previous_end=10)
                self.assertEqual([segment.text for segment in merged], expected)

    def test_processes_before_eof_and_preserves_overlap_and_final_words(self) -> None:
        """Every source word appears once, including the incomplete final window."""
        consumed = 0
        requests = []
        updates = []

        def chunks() -> Iterator[bytes]:
            """Encode eight seconds with each second carrying a distinct value."""
            nonlocal consumed
            for second in range(8):
                for _ in range(5):
                    consumed += 0.2
                    yield struct.pack("<h", second) * 3200

        def recognize(payload: bytes) -> dict:
            """Recover deterministic word times from the bounded window's PCM."""
            with wave.open(io.BytesIO(payload), "rb") as audio:
                frames = audio.readframes(audio.getnframes())
            seconds = len(frames) // BYTES_PER_SECOND
            start = struct.unpack("<h", frames[:2])[0]
            requests.append((start, seconds, consumed))
            return {
                "segments": [
                    {"text": f"w{start + index}", "start": index, "end": index + 0.5}
                    for index in range(seconds)
                ]
            }

        with tempfile.TemporaryDirectory() as directory:
            result = transcribe_windows(
                chunks(),
                request=recognize,
                settings=WindowSettings(window_seconds=3, overlap_seconds=1),
                event_path=Path(directory) / "windows.jsonl",
                on_update=lambda text, *, settled: updates.append((text, settled)),
            )
        self.assertLess(requests[0][2], 8)
        self.assertTrue(all(seconds <= 3 for _, seconds, _ in requests))
        self.assertEqual(requests[-1][:2], (6, 2))
        self.assertEqual(result["text"], " ".join(f"w{index}" for index in range(8)))
        self.assertEqual(result["words"][-1]["start"], 7)
        self.assertEqual(updates[-1][0], result["text"])
        # Settled text must survive in every later snapshot.
        self.assertEqual(updates[0], ("w0 w1 w2", len("w0 w1")))
        for index, (text, settled) in enumerate(updates):
            for later, _ in updates[index:]:
                self.assertTrue(later.startswith(text[:settled]))

    def test_exact_window_end_does_not_reprocess_overlap_only(self) -> None:
        """Finishing exactly at a request boundary does not create another request."""
        requests = []

        def recognize(payload: bytes) -> dict:
            """Record requests and return a valid silent window."""
            requests.append(payload)
            return {"segments": []}

        with tempfile.TemporaryDirectory() as directory:
            transcribe_windows(
                [b"\0\0" * 48000],
                request=recognize,
                settings=WindowSettings(window_seconds=3, overlap_seconds=1),
                event_path=Path(directory) / "events.jsonl",
            )
        self.assertEqual(len(requests), 1)

    def test_windowed_words_become_sentences_split_at_pauses(self) -> None:
        """A note prompt must not receive one word per line from streaming."""
        step = load_workflow("whisper_bonsai_streaming").steps[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.bin").write_bytes(b"fake weights")
            (root / "whisper-server").write_bytes(b"fake runtime")
            prepared = PreparedStep(root, root / "model.bin", root / "whisper-server")
            backend = OpenAITranscription(step, prepared)
            payload = {
                "text": "Me duele la cabeza. Desde ayer.",
                "words": [
                    {"word": "Me", "start": 0.0, "end": 0.2},
                    {"word": "duele", "start": 0.3, "end": 0.6},
                    {"word": "la", "start": 0.7, "end": 0.8},
                    {"word": "cabeza.", "start": 0.9, "end": 1.3},
                    {"word": "Desde", "start": 3.0, "end": 3.3},
                    {"word": "ayer.", "start": 3.4, "end": 3.8},
                ],
            }
            transcript = backend._convert_response(payload)
        self.assertIsInstance(transcript, Transcript)
        self.assertEqual(transcript.text, "Me duele la cabeza.\nDesde ayer.")
        self.assertEqual(transcript.segments[1].start, 3.0)

    def test_shorter_encoder_context_must_hold_the_window(self) -> None:
        """Whisper drops audio beyond its context in silence, so reject that early."""
        step = load_workflow("whisper_bonsai_streaming").steps[0]

        def configured(**settings: object) -> StepConfig:
            """Return the speech step with some model settings replaced."""
            settings = step.model.settings | settings
            return replace(step, model=replace(step.model, settings=settings))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.bin").write_bytes(b"fake weights")
            (root / "whisper-server").write_bytes(b"fake runtime")
            prepared = PreparedStep(root, root / "model.bin", root / "whisper-server")
            accepted = configured(encoder_context_seconds=12.8)
            validate_settings(accepted)
            parameters = OpenAITranscription(accepted, prepared)._parameters()
        self.assertEqual(parameters["audio_ctx"], "640")
        rejected = (
            configured(encoder_context_seconds=9.9),
            configured(encoder_context_seconds=31),
            configured(encoder_context_seconds=12.8, window_seconds=15),
            configured(encoder_context_seconds=12.8, mode="offline"),
        )
        for case in rejected:
            with (
                self.subTest(settings=case.model.settings),
                self.assertRaisesRegex(ValueError, "encoder_context_seconds"),
            ):
                validate_settings(case)

    def test_invalid_geometry_fails_without_consuming_audio(self) -> None:
        """Overlaps must permit forward progress and useful recognition windows."""
        for window, overlap in ((0, 0), (2, 2), (2, -1), (2, float("nan"))):
            with self.subTest(window=window, overlap=overlap):
                with self.assertRaises(ValueError):
                    WindowSettings(window_seconds=window, overlap_seconds=overlap)


class StreamWorkflowTests(unittest.TestCase):
    """Use the public workflow API with a source that is not a WAV file."""

    def test_stream_finalizes_recording_before_note_and_isolates_requests(self) -> None:
        """Both requests reuse backends while retaining independent durable audio."""
        constructed = []

        class Backend:
            """A tiny speech/note adapter recording its actual lifecycle."""

            def __init__(self, step: StepConfig) -> None:
                """Keep the configured operation without creating model resources."""
                self.name = step.name

            def start(self) -> float:
                """Represent an already available fake model."""
                return 0.0

            def run_stream(self, source: PCMRecording) -> StepOutput:
                """Consume PCM and return a transcript based on the received duration."""
                for _ in source:
                    pass
                source.notify("partial")
                source.notify(f"{source.duration}", final=True)
                return StepOutput(Transcript.from_text(f"{source.duration}"))

            def run(self, source: Artifact) -> StepOutput:
                """Generate a note only from the finalized transcript artifact."""
                return StepOutput(Note(source.text))

            def process_ids(self) -> tuple[int, ...]:
                """The fake owns no external process."""
                return ()

            def close(self) -> None:
                """The fake owns no resources to release."""

        def factory(step: StepConfig) -> Backend:
            """Record construction so model reuse can be asserted."""
            constructed.append(step.name)
            return Backend(step)

        with tempfile.TemporaryDirectory() as directory:
            updates = []
            config = load_workflow("whisper_bonsai_streaming")
            with open_workflow(config, backend_factory=factory) as session:
                first = session.run_stream(
                    [b"\0\0" * 16000],
                    output_dir=Path(directory) / "one",
                    on_update=updates.append,
                )
                second = session.run_stream(
                    [b"\0\0" * 32000],
                    output_dir=Path(directory) / "two",
                )
            self.assertEqual(first.note.text, "1.0")
            self.assertEqual(second.note.text, "2.0")
            self.assertNotEqual(first.source.path, second.source.path)
            self.assertEqual(sum(map(len, wav_chunks(first.source.path))), 32000)
            self.assertTrue(first.source.sha256)
            self.assertTrue((Path(directory) / "one" / "report.html").is_file())
            self.assertTrue(updates[-1].final)
        self.assertEqual(constructed, ["speech", "note"])

    def test_non_streaming_workflow_rejects_before_consuming_input(self) -> None:
        """Unsupported incremental calls are configuration errors, not model runs."""

        def chunks() -> Iterator[bytes]:
            """Fail if a rejected request touches the producer."""
            raise AssertionError("Consumed unsupported input")
            yield b""

        with open_workflow("whisper_bonsai", prepare=False) as session:
            with self.assertRaisesRegex(ValueError, "streaming audio"):
                session.run_stream(chunks())

    def test_cancelled_recording_closes_partial_wav(self) -> None:
        """Cancellation preserves received PCM and rejects the incomplete operation."""
        cancelled = threading.Event()

        def chunks() -> Iterator[bytes]:
            """Cancel after the first complete input block."""
            yield b"\0\0" * 3200
            cancelled.set()
            yield b"\0\0" * 3200

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.wav"
            with PCMRecording(chunks(), path, cancel=cancelled) as source:
                with self.assertRaises(InterruptedError):
                    list(source)
            self.assertAlmostEqual(source.duration, 0.2)
            self.assertEqual(sum(map(len, wav_chunks(path))), 6400)


if __name__ == "__main__":
    unittest.main()
