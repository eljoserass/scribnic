"""Application entry points: saved runs and local telemetry around the core API."""

from collections.abc import Callable
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from .artifacts import ArtifactKind, AudioFile, RunResult
from .audio import inspect_audio
from .audio_stream import UpdateCallback, wav_chunks
from .config import WorkflowConfig, load_workflow
from .microphone import Microphone
from .planning import resolve_plan, validate_workflow
from .storage import load_artifact, write_json
from .streaming import streaming_step
from .telemetry import Telemetry
from .telemetry.progress import phase
from .workflow import open_workflow

# Used when a recording names no workflow; it must declare a streaming audio step.
RECORDING_WORKFLOW = "nemotron_bonsai_streaming"


def _empty_directory(directory: str | Path) -> Path:
    """Resolve an output directory, rejecting one that already holds results."""
    directory = Path(directory).expanduser().resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Output directory must be empty: {directory}")
    return directory


def new_run_directory() -> Path:
    """Choose a unique local directory name without creating it."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("runs") / f"{stamp}-{uuid4().hex[:8]}"


def setup_workflow(
    workflow: str | Path | WorkflowConfig, *, offline: bool = False
) -> None:
    """Populate/check the configured asset cache without loading models into memory."""
    with phase("Prepare workflow", detail=str(workflow)):
        with open_workflow(workflow, download=not offline):
            pass


def execute(
    workflow: str | Path | WorkflowConfig,
    input_path: str | Path,
    directory: str | Path,
    *,
    output: ArtifactKind | None = None,
    offline: bool = False,
    profile: bool = False,
    progress: TextIO | None = None,
    realtime: bool = False,
) -> RunResult:
    """Run from a file and save artifacts, a report, and local OTLP files.

    Args:
        workflow: Selected preset, TOML file, directory or parsed configuration.
        input_path: WAV, saved transcript artifact or plain text input file.
        directory: Empty output directory for artifacts, reports and telemetry.
        output: Requested artifact; omitted to use the workflow's default note.
        offline: Require cached model and runtime assets instead of downloading.
        profile: Save optional detailed runtime traces alongside the run.
        progress: Optional stream for plain execution diagnostics.
        realtime: Pace WAV fragments at source time. Requires a streaming workflow;
            inference still runs as soon as the configured input window is ready.

    Returns:
        The execution result, including reusable artifacts and their provenance.
    """
    with phase("Validate input and workflow"):
        config = load_workflow(workflow)
        validate_workflow(config)
        source = load_artifact(input_path)
        plan = resolve_plan(config, source.kind, output or config.default_output)
        if realtime and (
            not isinstance(source, AudioFile)
            or not plan
            or plan[0].step.model.settings.get("mode") != "streaming"
        ):
            raise ValueError("Realtime replay needs WAV and a streaming workflow.")
        if isinstance(source, AudioFile):
            source = inspect_audio(source)
        directory = _empty_directory(directory)
    with Telemetry(directory / "telemetry", progress=progress):
        write_json(
            directory / "telemetry" / "invocation.json",
            {
                "workflow": config.name,
                "input_path": str(Path(input_path).expanduser().resolve()),
                "realtime_replay": realtime,
                "profile": profile,
            },
        )
        with open_workflow(config, download=not offline) as session:
            if realtime:
                with closing(wav_chunks(source.path, realtime=True)) as chunks:
                    return session.run_stream(
                        chunks,
                        output=output,
                        output_dir=directory,
                        profile=profile,
                    )
            return session.run(
                source, output=output, output_dir=directory, profile=profile
            )


def record(
    microphone: Microphone,
    directory: str | Path,
    *,
    workflow: str | Path | WorkflowConfig = RECORDING_WORKFLOW,
    output: ArtifactKind | None = None,
    offline: bool = False,
    profile: bool = False,
    on_recording: Callable[[Microphone], None] | None = None,
    on_update: UpdateCallback | None = None,
) -> RunResult:
    """Record until the microphone is stopped and save the same results as `execute`.

    The speech model is loaded before the device opens, so nothing said after
    `on_recording` is lost. The call blocks until the result is ready.

    Args:
        microphone: Unopened input; this call opens and releases it. Its `stop`
            ends the recording from another thread.
        directory: Empty output directory for artifacts, reports and telemetry.
        workflow: Selected workflow, which must declare a streaming audio step.
        output: Requested artifact; omitted to use the workflow's default note.
        offline: Require cached model and runtime assets instead of downloading.
        profile: Save optional detailed runtime traces alongside the run.
        on_recording: Called once audio is being captured, before any is read.
        on_update: Receive replaceable transcript snapshots.

    Returns:
        The execution result, including the recorded audio.

    Raises:
        MicrophoneError: If the device is missing or cannot be opened.
        WorkflowRunError: If capture, recognition or note generation fails. The
            audio captured until then is saved.
    """
    with phase("Validate microphone and workflow"):
        config = load_workflow(workflow)
        validate_workflow(config)
        speech = streaming_step(config, output or config.default_output)
        microphone.check()
        directory = _empty_directory(directory)
    with Telemetry(directory / "telemetry"), ExitStack() as cleanup:
        write_json(
            directory / "telemetry" / "invocation.json",
            {
                "workflow": config.name,
                "input_path": None,
                "microphone": microphone.device,
                "realtime_replay": False,
                "profile": profile,
            },
        )
        session = cleanup.enter_context(open_workflow(config, download=not offline))
        session.start(output=speech.model.output)
        with phase("Open microphone"):
            cleanup.enter_context(microphone)
        if on_recording is not None:
            on_recording(microphone)
        return session.run_stream(
            microphone,
            output=output,
            output_dir=directory,
            profile=profile,
            on_update=on_update,
        )
