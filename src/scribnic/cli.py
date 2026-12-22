"""Typer commands delegate execution to the public API and presentation to Rich."""

import json
import shlex
import sys
from contextlib import redirect_stdout
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .application import (
    RECORDING_WORKFLOW,
    execute,
    new_run_directory,
    record,
    setup_workflow,
)
from .artifacts import RunResult
from .config import artifact_kind
from .microphone import Microphone, SilentRecordingError, input_devices
from .storage import result_to_dict
from .terminal import RecordingView, TerminalView, present_result
from .workflow import WorkflowRunError

app = typer.Typer(
    help="Run a local clinical note workflow or prepare its cached resources.",
    add_completion=True,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)


def _print_version(requested: bool) -> None:
    """Print the installed Scribnic version and exit when `--version` is given.

    Args:
        requested: Whether the eager `--version` flag was supplied.

    Raises:
        typer.Exit: After printing, so no command runs.
    """
    if not requested:
        return
    typer.echo(f"scribnic {__version__}")
    raise typer.Exit()


@app.callback()
def global_options(
    *,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Run a local clinical note workflow or prepare its cached resources."""


class OutputKind(str, Enum):
    """Expose supported artifact choices without implementing workflow routing."""

    audio = "audio"
    transcript = "transcript"
    diarized_transcript = "diarized_transcript"
    note = "note"


class OutputFormat(str, Enum):
    """Choose human-readable presentation or a single machine-readable document."""

    pretty = "pretty"
    json = "json"


def _require_terminal() -> None:
    """Reject a recording that nobody could see or finish.

    Raises:
        typer.BadParameter: If the keyboard or the screen is not a terminal.
    """
    if sys.stdin.isatty() and sys.stderr.isatty():
        return
    raise typer.BadParameter(
        "Recording needs an interactive terminal, where Enter finishes it. Pass an "
        "input file, or use Microphone and run_stream from Python.",
        param_hint="INPUT_PATH",
    )


def _check_run_options(
    input_path: Path | None, *, workflow: str | None, device: str | None, realtime: bool
) -> None:
    """Reject options that belong to the other kind of input.

    Raises:
        typer.BadParameter: With the option at fault and what to do instead.
    """
    if input_path is None:
        if realtime:
            raise typer.BadParameter(
                "It replays a WAV file, and a recording is always live.",
                param_hint="--realtime",
            )
        _require_terminal()
        return
    if workflow is None:
        raise typer.BadParameter(
            "An input file needs a workflow.", param_hint="--workflow"
        )
    if device is not None:
        raise typer.BadParameter(
            "It selects a microphone, and an input file was given.",
            param_hint="--device",
        )


def _record(
    view: TerminalView,
    device: str | None,
    directory: Path,
    *,
    workflow: str,
    output: OutputKind | None,
    offline: bool,
    profile: bool,
) -> RunResult:
    """Record from the microphone with the live screen until Enter is pressed."""
    with RecordingView(view) as recording:
        return record(
            Microphone(device),
            directory,
            workflow=workflow,
            output=artifact_kind(output.value) if output is not None else None,
            offline=offline,
            profile=profile,
            on_recording=recording.begin,
            on_update=recording.update,
        )


def _explain_kept_recording(
    view: TerminalView, directory: Path, *, workflow: str
) -> None:
    """Say where an unfinished recording is and how to process it."""
    for path in (directory / "runtime").glob("recording-*.wav"):
        view.console.print(
            f"The recording is kept. To write its note:\n"
            f"scribnic run {shlex.quote(str(path))} --workflow {workflow}",
            markup=False,
            soft_wrap=True,
        )


@app.command("run")
def run_command(
    input_path: Annotated[
        Path | None,
        typer.Argument(
            help="WAV, transcript JSON, or plain text; omit it to record live"
        ),
    ] = None,
    *,
    workflow: Annotated[
        str | None,
        typer.Option(
            help="Preset name, TOML file, or directory. Required with an input file; "
            f"recordings use {RECORDING_WORKFLOW}",
        ),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(help="Microphone: a number or name from `scribnic devices`"),
    ] = None,
    output: Annotated[
        OutputKind | None, typer.Option(help="Requested artifact")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Empty results directory")
    ] = None,
    output_format: Annotated[
        OutputFormat, typer.Option("--format")
    ] = OutputFormat.pretty,
    offline: Annotated[
        bool, typer.Option("--offline", help="Require cached resources")
    ] = False,
    profile: Annotated[
        bool, typer.Option("--profile", help="Save optional runtime profiles")
    ] = False,
    realtime: Annotated[
        bool, typer.Option("--realtime", help="Pace WAV input in a streaming workflow")
    ] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show diagnostics")
    ] = False,
) -> None:
    """Write a note from the microphone, or from an audio or transcript file.

    Without an input file it records until Enter is pressed.
    """
    _check_run_options(input_path, workflow=workflow, device=device, realtime=realtime)
    workflow = workflow or RECORDING_WORKFLOW
    directory = (output_dir or new_run_directory()).expanduser().resolve()
    view = TerminalView(sys.stderr, verbose=verbose)
    try:
        with view, redirect_stdout(sys.stderr):
            view.header(workflow, destination=str(directory))
            if input_path is None:
                result = _record(
                    view,
                    device,
                    directory,
                    workflow=workflow,
                    output=output,
                    offline=offline,
                    profile=profile,
                )
            else:
                result = execute(
                    workflow,
                    input_path,
                    directory,
                    output=artifact_kind(output.value) if output is not None else None,
                    offline=offline,
                    profile=profile,
                    realtime=realtime,
                )
        if output_format == OutputFormat.json:
            print(json.dumps(result_to_dict(result), ensure_ascii=False))
        else:
            present_result(result, sys.stdout)
        view.summary(result)
        view.console.print(f"Report: {directory / 'report.html'}", markup=False)
    except WorkflowRunError as error:
        view.error(f"Error: {error}")
        view.console.print("Completed artifacts are kept in the output directory.")
        # Models invent a note from silence, so do not suggest processing it.
        silent = isinstance(error.__cause__, SilentRecordingError)
        if input_path is None and not silent:
            _explain_kept_recording(view, directory, workflow=workflow)
        raise typer.Exit(1) from error
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        view.error(f"Error: {error}")
        raise typer.Exit(1) from error
    except KeyboardInterrupt:
        view.error("Run interrupted.")
        if input_path is None:
            _explain_kept_recording(view, directory, workflow=workflow)
        raise typer.Exit(130) from None


@app.command("devices")
def devices_command() -> None:
    """List the microphones that `run --device` accepts."""
    try:
        devices = input_devices()
    except RuntimeError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    if not devices:
        typer.echo("No microphone found.", err=True)
        raise typer.Exit(1)
    for device in devices:
        typer.echo(f"{device.index}  {device.name}{'  (default)' * device.default}")


@app.command("prepare", hidden=True)
@app.command("setup")
def setup_command(
    *,
    workflow: Annotated[str, typer.Option(help="Preset name, TOML file, or directory")],
    offline: Annotated[
        bool, typer.Option("--offline", help="Require cached resources")
    ] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show diagnostics")
    ] = False,
) -> None:
    """Download and verify workflow assets without loading models or starting servers."""
    view = TerminalView(sys.stderr, verbose=verbose)
    try:
        with view, redirect_stdout(sys.stderr):
            view.header(workflow)
            setup_workflow(workflow, offline=offline)
        print("Resources ready. Models load when the workflow runs.")
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        view.error(f"Error: {error}")
        raise typer.Exit(1) from error
    except KeyboardInterrupt:
        view.error("Setup interrupted.")
        raise typer.Exit(130) from None


@app.command("serve")
def serve_command(
    *,
    workflow: Annotated[
        str, typer.Option(help="Preset name, TOML file, or directory")
    ] = "nemotron_bonsai_streaming",
    host: Annotated[
        str, typer.Option(help="Address to listen on; 0.0.0.0 accepts other computers")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on")] = 8765,
    data_dir: Annotated[
        Path | None, typer.Option(help="Owner-only directory for consultations")
    ] = None,
    offline: Annotated[
        bool, typer.Option("--offline", help="Require cached resources")
    ] = False,
    device: Annotated[str | None, typer.Option(help="Microphone name or index")] = None,
    allow_origin: Annotated[
        list[str] | None,
        typer.Option(help="Origin of a page hosted elsewhere; repeatable"),
    ] = None,
    access_code_file: Annotated[
        Path | None,
        typer.Option(help="File with the access code; created when missing"),
    ] = None,
    tls_cert: Annotated[
        Path | None, typer.Option(help="PEM certificate, to serve HTTPS")
    ] = None,
    tls_key: Annotated[Path | None, typer.Option(help="PEM private key")] = None,
    keep_hours: Annotated[
        float,
        typer.Option(help="Hours to keep a finished consultation nobody collected"),
    ] = 24.0,
) -> None:
    """Serve this machine's microphone and models to a clinician's web page."""
    try:
        from .server import serve
    except ModuleNotFoundError as error:
        if error.name not in {"starlette", "uvicorn"}:
            raise
        typer.echo("Error: serving needs the serve extra: scribnic[serve].", err=True)
        raise typer.Exit(1) from error
    try:
        serve(
            workflow,
            host=host,
            port=port,
            data_directory=data_dir,
            offline=offline,
            device=device,
            allow_origins=tuple(allow_origin or ()),
            access_code_file=access_code_file,
            tls_cert=tls_cert,
            tls_key=tls_key,
            keep_hours=keep_hours,
            # A redirected output is a log, and a log must not hold the code.
            show_code=sys.stderr.isatty(),
            announce=lambda message: typer.echo(message, err=True),
        )
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error


def main(argv: list[str] | None = None) -> None:
    """Invoke Typer while preserving normal return on success for Python callers."""
    try:
        app(args=argv, prog_name="scribnic")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise


if __name__ == "__main__":
    main()
