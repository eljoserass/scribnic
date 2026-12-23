"""Speech recognition with transcribe.cpp, inside this process.

The engine is a Python package with its native libraries, so there is no server to
start, no port, and no WAV upload. In exchange, a native crash would end Scribnic, and
`WorkflowSession.interrupt` cannot stop it: a cancelled recording ends after the
piece being recognized, at most `max_piece_seconds` of audio.
"""

import logging
import re
from array import array
from collections.abc import Callable, Iterable
from contextlib import closing
from importlib.metadata import version
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

from ..artifacts import Artifact, AudioFile, StepOutput
from ..audio_stream import SAMPLE_RATE, PCMRecording, SnapshotCallback, wav_chunks
from ..config import StepConfig
from ..downloads import PreparedStep, model_provenance
from ..storage import diagnostic_path, write_json
from ..telemetry import speech_metrics, tracer
from ..telemetry.progress import phase
from .speech_pieces import PieceSettings, transcribe_pieces
from .transcription_formats import parse_words

if TYPE_CHECKING:
    from transcribe_cpp import Model, Session

logger = logging.getLogger(__name__)
# Below 10 ms there is no speech, and the engine rejects the shortest inputs.
SHORTEST_BYTES = 320
# The model writes "¿Cómo está?¿Le duele?"; Spanish has a space in the middle.
MISSING_SPACE = re.compile(r"(?<=[.,;:?!])(?=[¿¡])")


class TranscribeCpp:
    """Keep one model loaded and give each recording a fresh recognition state."""

    def __init__(self, step: StepConfig, prepared: PreparedStep) -> None:
        """Retain settings and the checked weights without loading them."""
        self.step = step
        self.prepared = prepared
        self.pieces = PieceSettings.read(step.model.settings)
        self.sentence_gap_seconds = float(
            step.model.settings.get("sentence_gap_seconds", 1)
        )
        self.provenance = model_provenance(step, prepared)
        self._model: Model | None = None
        self._session: Session | None = None

    def start(self) -> float:
        """Load the model once and return initial load seconds."""
        if self._session is not None:
            return 0.0
        import transcribe_cpp

        # Without a handler the engine writes every detail to the terminal.
        transcribe_cpp.set_log_callback(_log)
        settings = self.step.runtime.settings
        started = perf_counter()
        with phase("Load model", detail=self.step.model.name):
            try:
                self._model = transcribe_cpp.Model(
                    self.prepared.model_path, backend=str(settings.get("device", "cpu"))
                )
                self._session = self._model.session(
                    n_threads=int(settings.get("threads", 0))
                )
            except transcribe_cpp.TranscribeError as error:
                self.close()
                raise ValueError(f"The speech model did not load: {error}") from error
        return perf_counter() - started

    def run(self, source: Artifact) -> StepOutput:
        """Recognize a validated WAV file, in pieces like live audio."""
        if not isinstance(source, AudioFile) or source.duration is None:
            raise ValueError("Speech needs a validated WAV audio artifact.")
        with closing(wav_chunks(source.path)) as chunks:
            return self._recognize(chunks, audio_seconds=lambda: source.duration)

    def run_stream(self, source: PCMRecording) -> StepOutput:
        """Recognize audio as it arrives, reporting the text after every piece."""
        on_update = source.notify if source.on_update is not None else None
        result = self._recognize(
            source, audio_seconds=lambda: source.duration, on_update=on_update
        )
        if on_update is not None:
            on_update(result.artifact.text, final=True)
        return result

    def _recognize(
        self,
        chunks: Iterable[bytes],
        *,
        audio_seconds: Callable[[], float],
        on_update: SnapshotCallback | None = None,
    ) -> StepOutput:
        """Measure, persist and convert one recording."""
        from transcribe_cpp import TranscribeError

        load_seconds = self.start()
        started = perf_counter()
        name = "speech-" + uuid4().hex
        try:
            with tracer().start_as_current_span(
                "scribnic.speech.request",
                attributes={
                    "scribnic.model.name": self.step.model.name,
                    "scribnic.output.kind": self.step.model.output,
                },
            ):
                payload = transcribe_pieces(
                    chunks,
                    request=self._piece,
                    settings=self.pieces,
                    sentence_gap_seconds=self.sentence_gap_seconds,
                    event_path=diagnostic_path(
                        name + "-pieces.jsonl", cache=self.prepared.cache
                    ),
                    on_update=on_update,
                )
        except TranscribeError as error:
            # The engine may be left unusable, so the next recording loads it again.
            self.close()
            raise ValueError(f"Speech transcription failed: {error}") from error
        elapsed = perf_counter() - started
        duration = audio_seconds()
        if duration <= 0:
            raise ValueError("Audio input is empty.")
        path = diagnostic_path(name + ".json", cache=self.prepared.cache)
        write_json(path, payload)
        speech_metrics(self.step, elapsed_seconds=elapsed, audio_seconds=duration)
        transcript = parse_words(
            payload, diarized=False, sentence_gap_seconds=self.sentence_gap_seconds
        )
        settings = self.step.runtime.settings
        return StepOutput(
            transcript,
            {
                "models": self.provenance,
                "runtime": {
                    "engine": "transcribe_cpp",
                    "version": version("transcribe-cpp"),
                    "device": self._model.backend,
                    "threads": settings.get("threads", 0),
                },
                "mode": self.step.model.settings.get("mode", "streaming"),
                "streaming_strategy": "pieces_cut_at_pauses",
                "pieces": payload["pieces"],
                "load_seconds": load_seconds,
                "request_seconds": elapsed,
                "real_time_factor": elapsed / duration,
                "timing_scope": "recognition wall time, including input arrival",
                "native_output_path": str(path),
                "model_reuse": "Resident model; fresh state for each piece",
            },
        )

    def _piece(self, pcm: bytes) -> dict:
        """Recognize one piece and return its text and words in seconds."""
        if len(pcm) < SHORTEST_BYTES:
            return {"text": "", "words": []}
        samples = array("h", pcm)
        settings = self.step.model.settings
        timed = settings.get("word_times", True)
        options: dict[str, object] = {}
        if settings.get("vocabulary"):
            options["vocabulary"] = list(settings["vocabulary"])
        if settings.get("context"):
            options["prompt"] = settings["context"]
        result = self._session.run(
            array("f", (sample / 32768 for sample in samples)),
            language=str(settings.get("language", "es")),
            timestamps="word" if timed else "none",
            **options,
        )
        text = MISSING_SPACE.sub(" ", result.text)
        if not timed:
            # The whole piece counts as one word: its place in the recording is known.
            piece = {"word": text, "start": 0.0, "end": len(samples) / SAMPLE_RATE}
            return {"text": text, "words": [piece] if text.strip() else []}
        return {
            "text": text,
            "words": [
                {
                    "word": MISSING_SPACE.sub(" ", word.text),
                    "start": word.t0_ms / 1000,
                    "end": word.t1_ms / 1000,
                }
                for word in result.words
            ],
        }

    def process_ids(self) -> tuple[int, ...]:
        """Return none: the model lives in this process, which is already measured."""
        return ()

    def close(self) -> None:
        """Release the model's memory; a later start loads it again."""
        session, self._session = self._session, None
        model, self._model = self._model, None
        if session is not None:
            session.close()
        if model is not None:
            model.close()


def _log(level: int, message: str) -> None:
    """Keep the engine's own messages available without printing them."""
    logger.debug("transcribe.cpp (%s): %s", level, message.rstrip())
