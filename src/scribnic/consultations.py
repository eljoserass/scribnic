"""Run one consultation at a time over a resident workflow session.

This module knows nothing about HTTP. It owns the session, the microphone while it
is open, and the files of every consultation until they are deleted.
"""

import json
import logging
import os
import re
import secrets
import shutil
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, perf_counter
from typing import Literal, Protocol

from .artifacts import ArtifactKind, AudioFile, DiarizedTranscript, Transcript
from .audio import inspect_audio
from .audio_stream import TranscriptUpdate, wav_chunks
from .config import WorkflowConfig
from .notes import format_conversation
from .planning import resolve_plan
from .sound_labels import contains_words
from .storage import artifact_directory, write_json
from .telemetry.progress import ProgressEvent, observe_progress
from .workflow import WorkflowSession

logger = logging.getLogger(__name__)

Source = Literal["microphone", "upload"]
Status = Literal[
    "recording", "transcribing", "writing_note", "done", "error", "cancelled"
]
TERMINAL_STATUSES = frozenset({"done", "error", "cancelled"})
UPLOAD_NAME = "upload.wav"
STOP_TIMEOUT_SECONDS = 30
DEFAULT_KEEP_HOURS = 24.0
EXPIRY_CHECK_SECONDS = 60
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_RECORD_NAME = "consultation.json"
_ENGINE_FAILURES = frozenset({"speech_failed", "note_failed"})


class MicrophoneSource(AbstractContextManager["MicrophoneSource"], Protocol):
    """The part of `scribnic.microphone.Microphone` that a consultation needs."""

    level: float
    captured_seconds: float

    def __iter__(self) -> Iterator[bytes]:
        """Yield PCM16 mono 16 kHz blocks until the input ends."""
        ...

    def stop(self) -> None:
        """End the input from any thread; queued audio is still delivered."""
        ...


OpenSession = Callable[[], WorkflowSession]
OpenMicrophone = Callable[[], MicrophoneSource]


class ConsultationError(Exception):
    """A request that cannot be served, with the error code clients rely on."""

    def __init__(self, code: str, message: str) -> None:
        """Keep a stable code next to the text meant for a person."""
        super().__init__(message)
        self.code = code


@dataclass
class Consultation:
    """The state of one consultation; its service guards every change with a lock."""

    id: str
    source: Source
    directory: Path
    status: Status
    created_at: str
    audio_seconds: float = 0.0
    transcript: str = ""
    note: str | None = None
    error: str | None = None

    # Live control, never saved.
    expires_at: float | None = None
    microphone: MicrophoneSource | None = None
    finish_requested: bool = False
    cancelled: threading.Event = field(default_factory=threading.Event)

    # Usage figures, free of clinical text.
    error_code: str | None = None
    speech_seconds: float | None = None
    note_seconds: float | None = None

    @property
    def active(self) -> bool:
        """Tell whether the consultation can still change."""
        return self.status not in TERMINAL_STATUSES

    def view(self) -> dict[str, object]:
        """Return the public representation, reading the open microphone if any."""
        level = 0.0
        if self.microphone is not None:
            self.audio_seconds = self.microphone.captured_seconds
            if self.status == "recording":
                level = self.microphone.level
        return {
            "id": self.id,
            "source": self.source,
            "status": self.status,
            "created_at": self.created_at,
            "audio_seconds": round(self.audio_seconds, 1),
            "input_level": round(level, 3),
            "transcript": self.transcript,
            "note": self.note,
            "error": self.error,
        }


def _now() -> str:
    """Return the current UTC time in the format of the HTTP contract."""
    return datetime.now(timezone.utc).strftime(_TIME_FORMAT)


def _age_seconds(created_at: str) -> float:
    """Return how long ago a saved time was, or 0 if the clock has gone back."""
    created = datetime.strptime(created_at, _TIME_FORMAT).replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - created).total_seconds())


def _speech_plan(config: WorkflowConfig) -> tuple[ArtifactKind, bool]:
    """Return the transcript kind a workflow produces and whether it streams.

    Raises:
        ValueError: If the workflow does not go from audio to a transcript to a note.
    """
    plan = resolve_plan(config, "audio", "note")
    transcript_kind = plan[-1].input_kind
    if transcript_kind == "audio":
        raise ValueError(
            f"Workflow {config.name!r} writes the note straight from audio. "
            "Serving needs one with a transcript step."
        )
    streaming = plan[0].step.model.settings.get("mode") == "streaming"
    return transcript_kind, streaming


class ConsultationService:
    """Own a loaded workflow session and the single consultation using it.

    One background thread at a time loads models or processes a consultation.
    Public methods return quickly and may be called from any thread. Call `close`
    before exiting; it leaves no microphone open and no engine running.
    """

    def __init__(
        self,
        config: WorkflowConfig,
        data_directory: Path,
        *,
        open_session: OpenSession,
        open_microphone: OpenMicrophone,
        announce: Callable[[str], None] = lambda message: None,
        keep_hours: float = DEFAULT_KEEP_HOURS,
    ) -> None:
        """Restore saved consultations without loading a model.

        Args:
            config: Workflow with a speech step and a note step.
            data_directory: Existing private directory for all clinical data.
            open_session: Open the workflow; called again after an engine failure.
            open_microphone: Return an unopened microphone for one consultation.
            announce: Receive operator messages; they never hold clinical text.
            keep_hours: How long to keep a finished consultation nobody collects.

        Raises:
            ValueError: If the workflow has no transcript step or keep_hours is not
                positive.
        """
        if not keep_hours > 0:
            raise ValueError("Keep consultations for more than 0 hours.")
        self.config = config
        self._transcript_kind, self._streaming = _speech_plan(config)
        self._open_session = open_session
        self._open_microphone = open_microphone
        self._announce = announce

        self._lock = threading.RLock()
        self._session: WorkflowSession | None = None
        self._ready = False
        self._load_error: str | None = None
        self._active: Consultation | None = None
        self._thread: threading.Thread | None = None
        self._closing = False
        self._keep_seconds = keep_hours * 3600
        self._stopped = threading.Event()

        self._usage_path = data_directory / "usage.jsonl"
        self._engines = data_directory / "engines"
        shutil.rmtree(self._engines, ignore_errors=True)
        self._directory = data_directory / "consultations"
        self._directory.mkdir(mode=0o700, exist_ok=True)
        self._consultations: dict[str, Consultation] = {}
        self._restore()

    def load(self) -> None:
        """Start loading the models and deleting expired consultations."""
        self._spawn(self._load)
        threading.Thread(
            target=self._expire, name="scribnic-expiry", daemon=True
        ).start()

    def status(self) -> dict[str, object]:
        """Describe whether a consultation can start now."""
        with self._lock:
            if self._load_error is not None:
                state = "error"
            elif self._active is not None:
                state = "busy"
            elif self._ready:
                state = "ready"
            else:
                state = "loading"
            return {
                "state": state,
                "workflow": self.config.name,
                "active_consultation": self._active.id if self._active else None,
                "error": self._load_error,
            }

    def check_available(self) -> None:
        """Raise unless a consultation could start right now."""
        with self._lock:
            if self._load_error is not None:
                raise ConsultationError("not_ready", self._load_error)
            if self._active is not None:
                raise ConsultationError(
                    "busy", "Another consultation is in progress on this box."
                )
            if not self._ready:
                raise ConsultationError("not_ready", "The models are still loading.")

    def start_microphone(self) -> dict[str, object]:
        """Start recording from the box's microphone and return the consultation."""
        if not self._streaming:
            raise ConsultationError(
                "invalid_input",
                f"Workflow {self.config.name!r} cannot transcribe live audio. "
                "Upload a WAV or serve a streaming workflow.",
            )
        self.check_available()
        return self._begin("microphone", self.new_directory(), audio_seconds=0.0)

    def new_directory(self) -> Path:
        """Create the private directory of a consultation; its name is the ID.

        IDs are 128 random bits: browsers keep notes under them, so none may repeat,
        not even after the data directory is wiped.
        """
        directory = self._directory / secrets.token_hex(16)
        directory.mkdir(mode=0o700)
        return directory

    def start_upload(self, directory: Path) -> dict[str, object]:
        """Process the WAV already saved as `UPLOAD_NAME` in a new directory.

        The caller removes the directory when this raises.
        """
        try:
            audio = inspect_audio(AudioFile(directory / UPLOAD_NAME))
        except ValueError as error:
            raise ConsultationError(
                "invalid_input", "Send a complete mono PCM16 WAV at 16 kHz."
            ) from error
        return self._begin("upload", directory, audio_seconds=audio.duration)

    def get(self, identifier: str) -> Consultation:
        """Find a consultation; read its live state with `view`."""
        with self._lock:
            consultation = self._consultations.get(identifier)
        if consultation is None:
            raise ConsultationError("not_found", "There is no such consultation.")
        return consultation

    def view(self, consultation: Consultation) -> dict[str, object]:
        """Return a consistent public snapshot of a consultation."""
        with self._lock:
            return consultation.view()

    def finish(self, identifier: str) -> dict[str, object]:
        """End a recording; the remaining audio is transcribed and the note follows."""
        consultation = self.get(identifier)
        with self._lock:
            if consultation.status != "recording":
                raise ConsultationError(
                    "wrong_state", "This consultation is not recording."
                )
            consultation.status = "transcribing"
            consultation.finish_requested = True
            if consultation.microphone is not None:
                consultation.microphone.stop()
            self._save(consultation)
            return consultation.view()

    def cancel(self, identifier: str) -> dict[str, object]:
        """Abandon a consultation; it becomes `cancelled` as soon as the work stops."""
        consultation = self.get(identifier)
        with self._lock:
            if not consultation.active:
                raise ConsultationError(
                    "wrong_state", "This consultation has already ended."
                )
            consultation.cancelled.set()
            if consultation.microphone is not None:
                consultation.microphone.stop()
            # Streaming speech notices the event between windows. Anything else is
            # one long engine request that only ends early if the engine does.
            between_windows = self._streaming and consultation.status != "writing_note"
            if not between_windows:
                self._ready = False
                self._session.interrupt()
            return consultation.view()

    def delete(self, identifier: str) -> None:
        """Remove everything the box holds about a finished consultation."""
        consultation = self.get(identifier)
        with self._lock:
            if consultation.active:
                raise ConsultationError(
                    "wrong_state", "Finish or cancel the consultation first."
                )
            if consultation.directory.exists():
                shutil.rmtree(consultation.directory)
            self._consultations.pop(identifier, None)
            self._empty_engine_logs()

    def delete_expired(self) -> None:
        """Delete finished consultations that were not collected in time."""
        with self._lock:
            expired = [
                consultation.id
                for consultation in self._consultations.values()
                if consultation.expires_at is not None
                and consultation.expires_at <= monotonic()
            ]
            for identifier in expired:
                try:
                    self.delete(identifier)
                except OSError as error:
                    logger.error("Could not delete: %s", error.strerror)

    def close(self) -> None:
        """Stop the microphone, end the consultation and stop every engine."""
        self._stopped.set()
        with self._lock:
            self._closing = True
            self._ready = False
            if self._active is not None:
                self._active.cancelled.set()
                if self._active.microphone is not None:
                    self._active.microphone.stop()
            thread = self._thread
        deadline = perf_counter() + STOP_TIMEOUT_SECONDS
        while thread is not None and thread.is_alive():
            if perf_counter() > deadline:
                logger.error("The running work did not stop in time.")
                return
            # Repeat: a load may start its next engine after the first is killed.
            if self._session is not None:
                self._session.interrupt()
            thread.join(0.2)
        if self._session is not None:
            self._session.close()

    def _expire(self) -> None:
        """Delete expired consultations until the service closes."""
        while not self._stopped.wait(EXPIRY_CHECK_SECONDS):
            self.delete_expired()

    def _spawn(self, work: Callable[..., None], *arguments: object) -> None:
        """Run the only background thread; the previous one has no work left."""
        self._thread = threading.Thread(
            target=work, args=arguments, name="scribnic-serve", daemon=True
        )
        self._thread.start()

    def _observe(self, event: ProgressEvent) -> None:
        """Announce downloads and abort preparation when the service is closing."""
        if self._closing and event.state in {"start", "update"}:
            raise InterruptedError("The server is stopping.")
        if event.label == "Download" and event.state == "start":
            self._announce(f"Downloading {event.detail}")

    def _load(self) -> None:
        """Open the workflow and load its models, replacing any previous session."""
        try:
            if self._session is not None:
                self._session.close()
            with observe_progress(self._observe), artifact_directory(self._engines):
                self._session = self._open_session()
                self._session.start()
        except Exception as error:  # A thread boundary: report it through status().
            if self._closing:
                return
            with self._lock:
                self._load_error = f"The models could not be loaded: {error}"
            self._announce(self._load_error)
            return
        with self._lock:
            self._ready = not self._closing
        self._announce("Models loaded. Ready.")

    def _begin(
        self, source: Source, directory: Path, *, audio_seconds: float
    ) -> dict[str, object]:
        """Reserve the box and process a consultation in the background."""
        with self._lock:
            self.check_available()
            consultation = Consultation(
                id=directory.name,
                source=source,
                directory=directory,
                status="recording" if source == "microphone" else "transcribing",
                created_at=_now(),
                audio_seconds=audio_seconds,
            )
            self._consultations[consultation.id] = consultation
            self._active = consultation
            self._save(consultation)
            self._spawn(self._process, consultation)
            return consultation.view()

    def _process(self, consultation: Consultation) -> None:
        """Transcribe, write the note and release the box whatever happens."""
        started = perf_counter()
        try:
            transcript = self._transcribe(consultation)
            consultation.speech_seconds = perf_counter() - started
            self._begin_note(consultation, transcript)
            started = perf_counter()
            result = self._session.run(
                transcript, output="note", output_dir=consultation.directory / "note"
            )
            consultation.note_seconds = perf_counter() - started
            with self._lock:
                consultation.note = result.note.text
        except Exception as error:  # A thread boundary: the box must not stay busy.
            stage = "note" if consultation.status == "writing_note" else "speech"
            consultation.error_code = consultation.error_code or f"{stage}_failed"
            with self._lock:
                consultation.error = str(error)
        self._end(consultation)

    def _transcribe(
        self, consultation: Consultation
    ) -> Transcript | DiarizedTranscript:
        """Produce the final transcript, publishing snapshots when speech streams."""
        directory = consultation.directory / "speech"

        def stream(chunks: Iterable[bytes]) -> Transcript | DiarizedTranscript:
            """Recognize arriving audio until it ends or is cancelled."""
            return self._session.run_stream(
                chunks,
                output=self._transcript_kind,
                output_dir=directory,
                on_update=lambda update: self._update(consultation, update),
                cancel=consultation.cancelled,
            ).transcript

        if consultation.source == "microphone":
            with closing(self._listen(consultation)) as chunks:
                return stream(chunks)
        upload = consultation.directory / UPLOAD_NAME
        if self._streaming:
            with closing(wav_chunks(upload)) as chunks:
                return stream(chunks)
        return self._session.run(
            AudioFile(upload), output=self._transcript_kind, output_dir=directory
        ).transcript

    def _listen(self, consultation: Consultation) -> Iterator[bytes]:
        """Yield microphone audio, owning the device and marking its failures.

        Only capture errors pass through here, so they can be told apart from
        recognition errors without importing the optional audio library.
        """
        try:
            with self._open_microphone() as microphone:
                with self._lock:
                    consultation.microphone = microphone
                    if consultation.finish_requested or consultation.cancelled.is_set():
                        microphone.stop()
                try:
                    yield from microphone
                finally:
                    with self._lock:
                        consultation.audio_seconds = microphone.captured_seconds
                        consultation.microphone = None
        except Exception:
            consultation.error_code = "microphone_failed"
            raise

    def _update(self, consultation: Consultation, update: TranscriptUpdate) -> None:
        """Replace the transcript with a newer snapshot."""
        with self._lock:
            consultation.transcript = update.text
            self._save(consultation)

    def _begin_note(
        self, consultation: Consultation, transcript: Transcript | DiarizedTranscript
    ) -> None:
        """Publish the final transcript unless there is nothing left to write."""
        with self._lock:
            if consultation.cancelled.is_set():
                raise InterruptedError("The consultation was cancelled.")
            consultation.transcript = format_conversation(transcript)
            if not contains_words(transcript.text):
                consultation.error_code = "no_speech"
                raise ValueError("No speech was recognized in the audio.")
            consultation.status = "writing_note"
            self._save(consultation)

    def _end(self, consultation: Consultation) -> None:
        """Settle the terminal status, log usage and make the box available."""
        with self._lock:
            # A session does not restart a dead engine, so load a fresh one after a
            # failure. When cancel() has to kill the engines, it clears _ready itself.
            if consultation.cancelled.is_set():
                consultation.note = None
                consultation.error = consultation.error_code = None
                status: Status = "cancelled"
                if self._closing:
                    consultation.error = "The box was stopped during this consultation."
                    consultation.error_code = "server_stopped"
                    status = "error"
            else:
                status = "done" if consultation.error is None else "error"
                if consultation.error_code in _ENGINE_FAILURES:
                    self._ready = False
            self._log_usage(consultation, status)
            consultation.status = status
            consultation.expires_at = monotonic() + self._keep_seconds
            self._save(consultation)
            self._active = None
            reload = not self._ready and not self._closing
        if reload:
            self._load()

    def _save(self, consultation: Consultation) -> None:
        """Persist the state so that a restart can still show or delete it."""
        try:
            write_json(consultation.directory / _RECORD_NAME, consultation.view())
        except OSError as error:
            logger.error("Could not save a consultation: %s", error.strerror)

    def _restore(self) -> None:
        """Bring back saved consultations; drop expired ones and unstarted uploads.

        The wall clock is only read here. While running, a monotonic clock measures
        the time left, so a box that gets its date from the network does not delete
        early when the date jumps.
        """
        for directory in sorted(self._directory.iterdir()):
            if not re.fullmatch(r"[0-9a-f]{32}", directory.name):
                continue
            path = directory / _RECORD_NAME
            if not path.is_file():
                shutil.rmtree(directory)
                continue
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                saved.pop("input_level")
                consultation = Consultation(
                    **saved | {"id": directory.name, "directory": directory}
                )
                left = self._keep_seconds - _age_seconds(consultation.created_at)
            except (ValueError, KeyError, TypeError, AttributeError):
                logger.error("Unreadable consultation, delete by hand: %s", directory)
                continue
            if consultation.active:
                consultation.status = "error"
                consultation.error = "The box restarted during this consultation."
                self._save(consultation)
            consultation.expires_at = monotonic() + left
            self._consultations[consultation.id] = consultation
        self.delete_expired()

    def _empty_engine_logs(self) -> None:
        """Truncate the logs of resident engines, which outlive a consultation.

        They hold timings only at the default verbosity, but an engine may quote
        its input when it reports an error.
        """
        for path in self._engines.glob("runtime/*"):
            os.truncate(path, 0)

    def _log_usage(self, consultation: Consultation, status: Status) -> None:
        """Append one line of figures without the ID or any clinical text."""
        entry = {
            "started_at": consultation.created_at,
            "ended_at": _now(),
            "status": status,
            "error_code": consultation.error_code,
            "source": consultation.source,
            "workflow": self.config.name,
            "models": {step.name: step.model.name for step in self.config.steps},
            "audio_seconds": round(consultation.audio_seconds, 1),
            "speech_seconds": _rounded(consultation.speech_seconds),
            "note_seconds": _rounded(consultation.note_seconds),
        }
        try:
            with self._usage_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry) + "\n")
        except OSError as error:
            logger.error("Could not write the usage log: %s", error.strerror)


def _rounded(seconds: float | None) -> float | None:
    """Round a duration to tenths, keeping an unfinished stage as None."""
    return None if seconds is None else round(seconds, 1)
