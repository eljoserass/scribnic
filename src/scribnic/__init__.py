"""Reusable local scribe workflows, independent of CLI and application servers."""

from importlib.metadata import version as _distribution_version

from .artifacts import (
    Artifact,
    ArtifactKind,
    AudioFile,
    DiarizedTranscript,
    Note,
    NoteReview,
    RunResult,
    SpeakerSegment,
    TextSegment,
    Transcript,
)
from .audio_stream import TranscriptUpdate, wav_chunks
from .config import (
    ModelAsset,
    ModelConfig,
    ReviewConfig,
    RuntimeConfig,
    StepConfig,
    WorkflowConfig,
    load_workflow,
)
from .microphone import InputDevice, Microphone, MicrophoneError, input_devices
from .storage import load_artifact, save_artifact
from .workflow import (
    NoSpeechError,
    WorkflowRunError,
    WorkflowSession,
    open_workflow,
)

# The version lives only in pyproject.toml; read it from the installed metadata.
__version__ = _distribution_version("scribnic")

__all__ = [
    "Artifact",
    "ArtifactKind",
    "AudioFile",
    "DiarizedTranscript",
    "InputDevice",
    "Microphone",
    "MicrophoneError",
    "ModelAsset",
    "ModelConfig",
    "NoSpeechError",
    "Note",
    "NoteReview",
    "ReviewConfig",
    "RunResult",
    "RuntimeConfig",
    "SpeakerSegment",
    "StepConfig",
    "TextSegment",
    "Transcript",
    "TranscriptUpdate",
    "WorkflowConfig",
    "WorkflowRunError",
    "WorkflowSession",
    "input_devices",
    "load_artifact",
    "load_workflow",
    "open_workflow",
    "save_artifact",
    "wav_chunks",
]
