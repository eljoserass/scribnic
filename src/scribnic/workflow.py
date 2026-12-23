"""Public workflow sessions and isolated, checkpointed executions."""

import logging
import threading
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Callable, Protocol
from uuid import uuid4

import psutil

from .artifacts import (
    Artifact,
    ArtifactKind,
    AudioFile,
    DiarizedTranscript,
    RunResult,
    StepOutput,
    StepRecord,
    Transcript,
)
from .audio_stream import (
    SAMPLE_RATE,
    PCMRecording,
    TranscriptUpdate,
    UpdateCallback,
)
from .config import StepConfig, WorkflowConfig, artifact_kind, load_workflow
from .planning import PlannedStep, resolve_plan, validate_workflow
from .sound_labels import contains_words
from .streaming import ReadAheadBackend, StreamingBackend
from .telemetry import trace_id, tracer
from .telemetry.process_metrics import ResourceMonitor
from .telemetry.profiling import profile_directory
from .telemetry.progress import phase

if TYPE_CHECKING:
    from .storage import RunStore


class Backend(Protocol):
    """Own reusable inference resources and return isolated artifact outputs."""

    def start(self) -> float:
        """Prepare inference resources once and return initial load seconds."""
        ...

    def run(self, source: Artifact) -> StepOutput: ...

    def process_ids(self) -> tuple[int, ...]: ...

    def close(self) -> None: ...


BackendFactory = Callable[[StepConfig], Backend]


class WorkflowRunError(RuntimeError):
    """A failed execution retains every completed artifact."""

    def __init__(self, message: str, result: RunResult):
        super().__init__(message)
        self.result = result


class NoSpeechError(WorkflowRunError):
    """No note was written because the transcript has no words.

    Raised before the note model is called, for recordings and supplied
    transcripts. `result` keeps the audio and the transcript, which is empty or
    holds only sound labels such as `[SONIDO DE PUERTA]`.
    """


class _NoWordsError(ValueError):
    """Tell the execution boundary why a note step was refused."""


@dataclass
class _Execution:
    """Retain artifacts, diagnostics and optional recording for one isolated request."""

    config: WorkflowConfig
    source: Artifact
    target: ArtifactKind
    input_stream: PCMRecording | None = None
    run_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    started: float = field(default_factory=perf_counter)
    artifacts: dict[ArtifactKind, Artifact] = field(default_factory=dict)
    records: list[StepRecord] = field(default_factory=list)
    resources: dict[str, object] = field(default_factory=dict)
    trace_id: str | None = None

    def snapshot(self, status: str = "running", error: str | None = None) -> RunResult:
        return RunResult(
            run_id=self.run_id,
            workflow=self.config.name,
            requested_output=self.target,
            source=self.source,
            artifacts=tuple(self.artifacts.values()),
            steps=tuple(self.records),
            configuration=self.config.to_dict(),
            started_at=self.started_at,
            elapsed_seconds=perf_counter() - self.started,
            status=status,
            error=error,
            trace_id=self.trace_id,
            resources=self.resources,
        )


class WorkflowSession:
    """Own reusable backends and services while isolating every run's artifacts."""

    def __init__(
        self,
        config: WorkflowConfig,
        *,
        backend_factory: BackendFactory | None = None,
        prepare: bool = True,
        download: bool | None = None,
        cache: Path | None = None,
    ) -> None:
        """Validate a workflow and optionally prepare its assets without inference."""
        from .downloads import ResourceManager

        validate_workflow(config)
        self.config = config
        self._factory = backend_factory
        self._resources = ResourceManager(
            cache=cache,
            download=config.download_missing if download is None else download,
        )
        self._cleanup = ExitStack()
        self._backends: dict[str, Backend] = {}
        self._closed = False
        self._lock = threading.Lock()
        if prepare and backend_factory is None:
            for step in config.steps:
                self._resources.prepare(step)

    def __enter__(self) -> "WorkflowSession":
        if self._closed:
            raise RuntimeError("This workflow session has been closed.")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            try:
                self._cleanup.close()
            finally:
                self._backends.clear()
                self._closed = True

    def interrupt(self) -> None:
        """Kill the engine processes this session owns so a blocked call fails now.

        Safe to call from another thread while `start`, `run` or `run_stream` is
        active; that call raises, unless a note step was reviewing its draft: then it
        returns the draft. Models loaded inside this Python process and external
        endpoints are not affected. Close the session afterwards and open
        a new one to continue: a retained client does not restart its engine.
        """
        for pid in self._runtime_pids():
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                continue

    def _backend(self, step: StepConfig) -> Backend:
        if step.name not in self._backends:
            if self._factory is None:
                from .backends import create_backend

                backend = create_backend(step, self._resources.prepare(step))
            else:
                backend = self._factory(step)
            self._backends[step.name] = backend
            self._cleanup.callback(backend.close)
        return self._backends[step.name]

    def _runtime_pids(self) -> tuple[int, ...]:
        identifiers = []
        for backend in tuple(self._backends.values()):
            identifiers.extend(backend.process_ids())
        return tuple(identifiers)

    def start(
        self,
        *,
        source_kind: ArtifactKind = "audio",
        output: ArtifactKind | None = None,
    ) -> dict[str, object]:
        """Load selected steps before evaluation or recording, without producing artifacts.

        Preloading is separate from retaining resources after a request. Currently
        resources stay loaded until close(); per-service retention is pending.
        This call does not send a synthetic inference request for warmup.

        Args:
            source_kind: Kind of input future calls supply; text bypasses speech.
            output: Requested output, defaulting to the workflow's note.

        Returns:
            Startup duration, per-step load times and sampled process resources.
            The caller may persist this separately from measured inference runs.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("This workflow session has been closed.")
            target = artifact_kind(output or self.config.default_output)
            plan = resolve_plan(self.config, source_kind, target)
            started = perf_counter()
            monitor = ResourceMonitor("startup-" + uuid4().hex, self._runtime_pids)
            steps = {}
            with tracer().start_as_current_span("scribnic.workflow.start"), monitor:
                self._prepare_backends(plan)
                for planned in plan:
                    steps[planned.step.name] = self._backend(planned.step).start()
            return {
                "elapsed_seconds": perf_counter() - started,
                "step_load_seconds": steps,
                "resources": monitor.summary(),
            }

    def run(
        self,
        source: Artifact,
        *,
        output: ArtifactKind | None = None,
        output_dir: str | Path | None = None,
        profile: bool = False,
    ) -> RunResult:
        """Produce the requested artifact; supplied transcripts bypass speech.

        Raises:
            NoSpeechError: If a note was requested from a transcript without words.
            WorkflowRunError: If validation, recognition or note generation fails.
        """
        return self._run(source, output=output, output_dir=output_dir, profile=profile)

    def run_stream(
        self,
        chunks: Iterable[bytes],
        *,
        output: ArtifactKind | None = None,
        output_dir: str | Path | None = None,
        profile: bool = False,
        on_update: UpdateCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> RunResult:
        """Consume arriving mono PCM16/16 kHz to produce a transcript or note.

        The caller owns capture. Recording, diagnostics and model resources use
        the normal execution lifecycle. Updates are replaceable snapshots; they
        must not be concatenated. The recording is retained for result reuse.

        Args:
            chunks: Complete frames of mono PCM16 little-endian audio at 16 kHz.
            output: Requested artifact, defaulting to the workflow's note.
            output_dir: Empty results directory; omitted recordings use the cache.
            profile: Export optional operator traces where the runtime supports them.
            on_update: Receive transcript snapshots when recognition produces them.
                Direct audio-to-note workflows do not publish transcript updates.
            cancel: Request cancellation between blocks; the caller stops its device.

        Returns:
            Saved/reusable artifacts and execution diagnostics, including recorded audio.

        Raises:
            ValueError: If the selected workflow cannot consume incremental audio.
            NoSpeechError: If a note was requested and nobody spoke.
            WorkflowRunError: If input, recognition or note generation fails.
        """
        from .streaming import prepare_recording

        recording = prepare_recording(
            chunks,
            self.config,
            output=output or self.config.default_output,
            output_dir=output_dir,
            on_update=self._reading_ahead(on_update),
            cancel=cancel,
        )
        return self._run(
            AudioFile(recording.path, sample_rate=SAMPLE_RATE),
            output=output,
            output_dir=output_dir,
            profile=profile,
            stream=recording,
        )

    def _reading_ahead(self, on_update: UpdateCallback | None) -> UpdateCallback | None:
        """Also give settled text to a note model that is loaded and can use it.

        That lets a note requested afterwards, in this run or the next one, start
        sooner. Only plain transcripts qualify: speaker labels change the text.
        """
        final = resolve_plan(self.config, "audio", self.config.default_output)[-1]
        if final.step.model.output != "note" or final.input_kind != "transcript":
            return on_update

        def read(text: str) -> None:
            """Pass settled text on if the note model is there."""
            backend = self._backends.get(final.step.name)
            if isinstance(backend, ReadAheadBackend):
                backend.read_ahead(text)

        def update(snapshot: TranscriptUpdate) -> None:
            """Publish the snapshot first, then let the note model read it."""
            if on_update is not None:
                on_update(snapshot)
            if snapshot.settled:
                read(snapshot.text[: snapshot.settled])

        read("")  # The instructions of the note come before the first word.
        return update

    def _run(
        self,
        source: Artifact,
        *,
        output: ArtifactKind | None,
        output_dir: str | Path | None,
        profile: bool,
        stream: PCMRecording | None = None,
    ) -> RunResult:
        """Serialize requests while sharing persistence and instrumentation paths."""
        with self._lock:
            if self._closed:
                raise RuntimeError("This workflow session has been closed.")
            target = artifact_kind(output or self.config.default_output)
            plan = resolve_plan(self.config, source.kind, target)
            if profile and output_dir is None:
                raise ValueError(
                    "Profiling needs an output_dir for its trace artifacts."
                )
            from .storage import RunStore

            store = RunStore(output_dir) if output_dir is not None else None
            state = _Execution(self.config, source, target, input_stream=stream)
            attributes = {
                "scribnic.run.id": state.run_id,
                "scribnic.workflow.name": self.config.name,
                "scribnic.input.kind": source.kind,
                "scribnic.output.kind": target,
            }
            with tracer().start_as_current_span(
                "scribnic.workflow.run", attributes=attributes
            ):
                return self._execute(state, plan, store, profile)

    def _execute(
        self,
        state: _Execution,
        plan: tuple[PlannedStep, ...],
        store: "RunStore | None",
        profile: bool,
    ) -> RunResult:
        """Execute a plan with durable diagnostics and scoped resource monitoring."""
        from .storage import artifact_directory

        state.trace_id = trace_id()
        monitor = ResourceMonitor(state.run_id, self._runtime_pids)
        profiles = store.directory / "profiles" if profile else None
        try:
            directory = store.directory if store else None
            with (
                monitor,
                profile_directory(profiles),
                artifact_directory(directory),
                ExitStack() as capture,
            ):
                if state.input_stream is not None:
                    capture.enter_context(state.input_stream)
                self._validate_source(state)
                if store is not None:
                    store.save(state.snapshot())
                self._prepare_backends(plan)
                self._run_steps(state, plan, store)
        except (Exception, KeyboardInterrupt) as error:
            if state.input_stream is not None:
                state.source = state.input_stream.finish()
                state.artifacts["audio"] = state.source
            state.resources = monitor.summary()
            status = (
                "interrupted"
                if isinstance(error, (KeyboardInterrupt, InterruptedError))
                else "error"
            )
            result = state.snapshot(status, str(error) or status)
            logging.getLogger(__name__).error("Workflow failed: %s", result.error)
            self._save_failure(store, result, error)
            if isinstance(error, KeyboardInterrupt):
                raise
            failure = (
                NoSpeechError if isinstance(error, _NoWordsError) else WorkflowRunError
            )
            raise failure(str(error), result) from error
        state.resources = monitor.summary()
        result = state.snapshot("success")
        if store is not None:
            with phase("Save results and report"):
                store.save(result)
        return result

    @staticmethod
    def _validate_source(state: _Execution) -> None:
        """Validate file inputs while incremental input is checked as it arrives."""
        if isinstance(state.source, AudioFile) and state.input_stream is None:
            from .audio import inspect_audio

            with tracer().start_as_current_span("scribnic.audio.validate"):
                state.source = inspect_audio(state.source)
        state.artifacts[state.source.kind] = state.source

    def _prepare_backends(self, plan: tuple[PlannedStep, ...]) -> None:
        """Construct only the selected adapters without loading model weights."""
        for planned in plan:
            with tracer().start_as_current_span(
                "scribnic.backend.prepare",
                attributes={"scribnic.step.name": planned.step.name},
            ):
                self._backend(planned.step)

    def _run_steps(
        self,
        state: _Execution,
        plan: tuple[PlannedStep, ...],
        store: "RunStore | None",
    ) -> None:
        """Execute declared adapters and persist each completed artifact before continuing."""
        for planned in plan:
            attributes = {
                "scribnic.step.name": planned.step.name,
                "scribnic.model.name": planned.step.model.name,
                "scribnic.output.kind": planned.step.model.output,
                "scribnic.runtime.engine": planned.step.runtime.engine,
            }
            started = perf_counter()
            with tracer().start_as_current_span(
                "scribnic.step.run", attributes=attributes
            ):
                produced = self._produce(planned, state)
                if produced.artifact.kind != planned.step.model.output:
                    raise ValueError(
                        f"Backend {planned.step.name!r} returned the wrong artifact."
                    )
            state.artifacts[produced.artifact.kind] = produced.artifact
            state.records.append(
                StepRecord(
                    planned.step.name,
                    planned.step.backend,
                    perf_counter() - started,
                    produced.metadata,
                )
            )
            if store is not None:
                store.save(state.snapshot())

    def _produce(self, planned: PlannedStep, state: _Execution) -> StepOutput:
        """Delegate recognition or ordinary artifact inference to the selected backend."""
        backend = self._backend(planned.step)
        if state.input_stream is not None and planned.input_kind == "audio":
            if not isinstance(backend, StreamingBackend):
                raise ValueError(
                    f"Backend {planned.step.backend!r} cannot stream input."
                )
            produced = backend.run_stream(state.input_stream)
            state.source = state.input_stream.finish()
            state.artifacts["audio"] = state.source
            return produced
        source = state.artifacts[planned.input_kind]
        if planned.step.model.output == "note":
            self._require_words(source)
        return backend.run(source)

    @staticmethod
    def _require_words(source: Artifact) -> None:
        """Refuse a transcript without words: a note model would invent the visit.

        Direct audio-to-note steps have no transcript to check and are not covered.
        """
        if not isinstance(source, (Transcript, DiarizedTranscript)):
            return
        if not contains_words(source.text):
            raise _NoWordsError("No speech was recognized, so no note was written.")

    @staticmethod
    def _save_failure(store, result: RunResult, original: BaseException) -> None:
        if store is None:
            return
        try:
            store.save(result)
        except OSError as error:
            original.add_note(f"Could not persist the final checkpoint: {error}")


def open_workflow(
    workflow: str | Path | WorkflowConfig,
    *,
    backend_factory: BackendFactory | None = None,
    prepare: bool = True,
    download: bool | None = None,
    cache: Path | None = None,
) -> WorkflowSession:
    """Select a workflow and prepare cached resources without loading model weights."""
    return WorkflowSession(
        load_workflow(workflow),
        backend_factory=backend_factory,
        prepare=prepare,
        download=download,
        cache=cache,
    )
