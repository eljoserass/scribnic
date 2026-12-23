"""Small TOML configuration objects and deterministic preset discovery."""

import json
import math
import tomllib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .artifacts import ARTIFACT_KINDS, ArtifactKind, ReviewMethod

PRESETS = Path(__file__).parent / "presets"


@dataclass(frozen=True)
class ModelAsset:
    """A pinned companion checkpoint, without a standalone artifact contract."""

    name: str
    repository: str
    revision: str
    filename: str
    sha256: str
    quantization: str | None = None


@dataclass(frozen=True)
class ModelConfig:
    """Identify model weights, artifact capabilities and model-specific settings."""

    name: str
    inputs: tuple[ArtifactKind, ...]
    output: ArtifactKind
    repository: str | None = None
    revision: str | None = None
    filename: str | None = None
    sha256: str | None = None
    settings: dict[str, object] = field(default_factory=dict)
    quantization: str | None = None


@dataclass(frozen=True)
class RuntimeConfig:
    """Describe an inference engine distribution or an externally owned endpoint."""

    name: str
    engine: str
    settings: dict[str, object] = field(default_factory=dict)
    assets: dict[str, dict[str, object]] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewConfig:
    """How a note step reviews its note: a method and the text of its prompts.

    `REVIEW_PROMPTS` says which prompts each method needs. `max_facts` limits the
    list of facts, in the methods that have one. `check` asks about
    `facts_per_request` facts at a time: asked about many at once, a small model
    answers "present" to nearly all.
    """

    method: ReviewMethod
    facts: str | None = None
    check: str | None = None
    correct: str | None = None
    revise: str | None = None
    max_facts: int = 40
    facts_per_request: int = 4


# Prompts of each review method: the ones it needs, then the ones it can do without.
REVIEW_PROMPTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "facts_first": (("facts",), ()),
    "check": (("facts", "check"), ("correct",)),
    "revise": (("revise",), ()),
}


@dataclass(frozen=True)
class StepConfig:
    """Bind a protocol adapter to weights, a service and an artifact contract."""

    # TODO(lifecycle): configure retention independently of explicit preload.
    # Apply policy in WorkflowSession and respect service ownership/capabilities;
    # ASR and companion diarization can share one resident process. See docs/nvidia.md.
    name: str
    model: ModelConfig
    runtime: RuntimeConfig
    backend: str
    template: Path | None = None
    source: str | None = None
    instruction: str | None = None
    companions: dict[str, ModelAsset] = field(default_factory=dict)
    review: ReviewConfig | None = None


@dataclass(frozen=True)
class WorkflowConfig:
    name: str
    steps: tuple[StepConfig, ...]
    inputs: tuple[ArtifactKind, ...] = ("audio", "transcript", "diarized_transcript")
    default_output: ArtifactKind = "note"
    download_missing: bool = True

    def to_dict(self) -> dict[str, object]:
        """Return the configuration as plain data.

        A step without a review has no such key, so workflows written before reviews
        existed keep describing themselves as they did.
        """
        data = json.loads(json.dumps(asdict(self), default=str))
        for step in data["steps"]:
            if step["review"] is None:
                del step["review"]
        return data


def artifact_kind(value: str) -> ArtifactKind:
    if value not in ARTIFACT_KINDS:
        raise ValueError(f"Unknown artifact kind: {value!r}")
    return value


def _validate_number(step, key, value, *, integer: bool, allow_zero: bool) -> None:
    label = f"{step.name}.{key}"
    if integer and type(value) is not int:
        raise ValueError(f"{label} must be an integer.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number.")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(
            f"{label} must be {'nonnegative' if allow_zero else 'positive'}."
        )


def validate_settings(step: StepConfig) -> None:
    """Reject invalid settings before preparing expensive resources."""
    positive = (
        "max_tokens",
        "max_input_chars",
        "min_tokens_budget",
        "tokens_per_second",
        "context_size",
        "threads",
        "threads_batch",
        "timeout",
        "startup_timeout",
        "profile_window_steps",
        "beam_size",
        "best_of",
        "vad_min_speech_duration_ms",
        "vad_min_silence_duration_ms",
        "vad_max_speech_duration_s",
    )
    nonnegative = ("vad_speech_pad_ms", "vad_samples_overlap")
    integers = {
        "threads",
        "threads_batch",
        "profile_window_steps",
        "beam_size",
        "best_of",
        "vad_min_speech_duration_ms",
        "vad_min_silence_duration_ms",
        "vad_speech_pad_ms",
    }
    for settings in (step.model.settings, step.runtime.settings):
        for key in (*positive, *nonnegative):
            if key not in settings:
                continue
            _validate_number(
                step,
                key,
                settings[key],
                integer=key in integers,
                allow_zero=key in nonnegative,
            )
    for key in ("top_p", "min_p", "vad_threshold"):
        value = step.model.settings.get(key, 0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{step.name}.{key} must be between 0 and 1.")
    for key in ("vad", "word_timestamps"):
        if key in step.model.settings and type(step.model.settings[key]) is not bool:
            raise ValueError(f"{step.name}.{key} must be true or false.")
    if "read_ahead" in step.runtime.settings:
        if type(step.runtime.settings["read_ahead"]) is not bool:
            raise ValueError(f"{step.name}.read_ahead must be true or false.")
        if (step.backend, step.runtime.engine) != ("openai_chat", "llama_cpp"):
            raise ValueError(f"{step.name}.read_ahead needs openai_chat on llama_cpp.")
    if step.runtime.engine == "llama_cpp":
        from .runtimes.llama_cpp import server_arguments

        server_arguments(step.runtime.settings.get("server_options", {}))
    _validate_adapter(step)
    if step.review is not None:
        _validate_review(step, step.review)


def _validate_review(step: StepConfig, review: ReviewConfig) -> None:
    """Require the prompts of the review method and the fields they must contain."""
    label = f"[steps.{step.name}.review]"
    if step.backend != "openai_chat":
        raise ValueError(f"{label} needs the openai_chat backend.")
    _check_review_method(review.method, label)
    for name in REVIEW_PROMPTS[review.method][0]:
        if getattr(review, name) is None:
            raise ValueError(f"{label} with method {review.method!r} needs {name!r}.")
    for name in ("facts", "check", "correct", "revise"):
        prompt = getattr(review, name)
        if prompt is not None and not prompt.strip():
            raise ValueError(f"The {name!r} prompt of {label} is empty.")
    for name in ("check", "correct"):
        prompt = getattr(review, name)
        for placeholder in ("{note}", "{facts}"):
            if prompt is not None and placeholder not in prompt:
                raise ValueError(
                    f"The {name!r} prompt of {label} must contain {placeholder}."
                )
    for name in ("max_facts", "facts_per_request"):
        _validate_number(
            step,
            f"review.{name}",
            getattr(review, name),
            integer=True,
            allow_zero=False,
        )


def _check_review_method(method: object, label: str) -> None:
    """Reject a review method that does not exist."""
    if method not in REVIEW_PROMPTS:
        raise ValueError(
            f"{label} has method {method!r}. Accepted: {', '.join(REVIEW_PROMPTS)}."
        )


def _validate_adapter(step: StepConfig) -> None:
    """Reject incompatible protocols, formats and outputs before downloading assets."""
    engine = step.runtime.engine
    if step.backend == "llama_audio_note":
        _validate_llama_audio(step)
        return
    if step.backend == "transcribe_cpp":
        _validate_transcribe_cpp(step)
        return
    if step.backend == "openai_chat":
        if engine not in {"llama_cpp", "external_endpoint"}:
            raise ValueError("openai_chat needs llama_cpp or external_endpoint.")
        if step.template is None and step.instruction is None:
            raise ValueError(f"Note step {step.name!r} needs a note template.")
        options = step.runtime.settings.get("server_options", {})
        if options.get("context-shift", False) is not False:
            raise ValueError(
                f"Note step {step.name!r} requires server_options.context-shift = "
                "false: shifting silently discards part of the transcript."
            )
        return
    if step.backend == "moss_transcribe_diarize":
        if engine != "transformers":
            raise ValueError("The local MOSS backend needs the Transformers runtime.")
        return
    if step.backend == "moss_audio":
        if (
            engine != "transformers"
            or step.model.inputs != ("audio",)
            or step.model.output != "note"
        ):
            raise ValueError(
                "moss_audio requires its optional runtime and Audio -> Note."
            )
        if step.template is None and step.instruction is None:
            raise ValueError("MOSS-Audio note generation needs a note template.")
        return
    if step.backend != "openai_transcription":
        return
    _validate_transcription_adapter(step)


def _validate_llama_audio(step: StepConfig) -> None:
    """Require the configured llama realtime audio-to-note contract and limits."""
    if (
        step.runtime.engine != "llama_cpp"
        or step.model.inputs != ("audio",)
        or step.model.output != "note"
        or step.model.settings.get("mode") != "streaming"
    ):
        raise ValueError(
            "llama_audio_note requires llama_cpp and streaming Audio -> Note."
        )
    if "mmproj" not in step.companions:
        raise ValueError("llama_audio_note needs an mmproj companion checkpoint.")
    if not step.instruction and step.template is None:
        raise ValueError("Audio note generation needs a note template.")
    system_prompt = step.model.settings.get("system_prompt")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("llama_audio_note needs the model's system_prompt setting.")
    for model in (step.model, step.companions["mmproj"]):
        if not model.filename or not model.filename.endswith(".gguf"):
            raise ValueError("llama_audio_note requires GGUF model and mmproj files.")
    for key in ("max_tokens", "max_audio_seconds", "audio_positions_per_second"):
        _validate_number(
            step,
            key,
            step.model.settings.get(key),
            integer=key == "max_tokens",
            allow_zero=False,
        )
    _validate_number(
        step,
        "context_size",
        step.runtime.settings.get("context_size"),
        integer=True,
        allow_zero=False,
    )
    if (
        step.runtime.settings.get("server_options", {}).get("context-shift")
        is not False
    ):
        raise ValueError(
            "llama_audio_note requires server_options.context-shift = false."
        )


def _validate_transcribe_cpp(step: StepConfig) -> None:
    """Require a pinned GGUF, a plain transcript and pieces that can be cut."""
    if (
        step.runtime.engine != "transcribe_cpp"
        or step.model.inputs != ("audio",)
        or step.model.output != "transcript"
    ):
        raise ValueError(
            "transcribe_cpp requires its own runtime and Audio -> Transcript."
        )
    if not step.model.filename or not step.model.filename.endswith(".gguf"):
        raise ValueError("transcribe_cpp requires a GGUF model file.")
    if step.model.settings.get("mode", "streaming") not in {"offline", "streaming"}:
        raise ValueError("Speech mode must be offline or streaming.")
    vocabulary = step.model.settings.get("vocabulary", [])
    if not isinstance(vocabulary, list) or not all(
        isinstance(term, str) and term.strip() for term in vocabulary
    ):
        raise ValueError(f"{step.name}.vocabulary must be a list of terms.")
    if not isinstance(step.model.settings.get("context", ""), str):
        raise ValueError(f"{step.name}.context must be text.")
    if type(step.model.settings.get("word_times", True)) is not bool:
        raise ValueError(f"{step.name}.word_times must be true or false.")
    from .backends.speech_pieces import PieceSettings

    PieceSettings.read(step.model.settings)
    gap = step.model.settings.get("sentence_gap_seconds", 1.0)
    _validate_number(step, "sentence_gap_seconds", gap, integer=False, allow_zero=False)


def _validate_encoder_context(step: StepConfig) -> None:
    """Require a shortened Whisper encoder context to hold a whole audio window.

    Whisper ignores audio beyond its context without reporting it, so a longer
    input would lose words silently. Only streaming bounds the length of a request.
    """
    settings = step.model.settings
    seconds = settings["encoder_context_seconds"]
    label = "encoder_context_seconds"
    _validate_number(step, label, seconds, integer=False, allow_zero=False)
    if step.runtime.engine != "whisper_cpp" or settings.get("mode") != "streaming":
        raise ValueError(f"{step.name}.{label} needs whisper_cpp in streaming mode.")
    if not settings.get("window_seconds", 10) <= seconds <= 30:
        raise ValueError(
            f"{step.name}.{label} must be between window_seconds and 30, or the end "
            "of each window would be lost."
        )


def _validate_transcription_adapter(step: StepConfig) -> None:
    """Validate speech protocols, streaming geometry and required companion assets."""
    engine = step.runtime.engine
    if engine not in {"whisper_cpp", "nemo_cpp", "external_endpoint"}:
        raise ValueError(
            "openai_transcription needs a speech server or external endpoint."
        )
    if step.model.output not in {"transcript", "diarized_transcript"}:
        raise ValueError("Transcription produces transcript or diarized_transcript.")
    response = step.model.settings.get("response_schema")
    if response not in {"whisper_segments", "nemo_words", "moss_segments"}:
        raise ValueError("Select an explicit transcription response_schema.")
    mode = step.model.settings.get("mode", "offline")
    if mode not in {"offline", "streaming"}:
        raise ValueError("Speech mode must be offline or streaming.")
    if response == "whisper_segments" and step.model.output != "transcript":
        raise ValueError("Whisper segments do not provide speaker diarization.")
    if mode == "streaming" and response not in {"nemo_words", "whisper_segments"}:
        raise ValueError(
            "Streaming input requires NeMo WebSocket or Whisper HTTP windows."
        )
    if "encoder_context_seconds" in step.model.settings:
        _validate_encoder_context(step)
    if mode == "streaming" and response == "whisper_segments":
        if step.model.settings.get("word_timestamps") is False:
            raise ValueError(
                "Windowed Whisper requires word timestamps to reconcile overlap."
            )
        from .backends.whisper_windowed import WindowSettings

        WindowSettings(
            window_seconds=step.model.settings.get("window_seconds", 10),
            overlap_seconds=step.model.settings.get("overlap_seconds", 2),
        )
    if engine == "nemo_cpp":
        if response != "nemo_words":
            raise ValueError("NeMo-Speech.cpp requires the nemo_words response schema.")
        if (
            step.model.output == "diarized_transcript"
            and "diarization" not in step.companions
        ):
            raise ValueError(
                "Diarized NVIDIA speech needs a diarization companion model."
            )
        for model in (step.model, *step.companions.values()):
            if not model.filename or not model.filename.endswith(".gguf"):
                raise ValueError("NeMo-Speech.cpp requires .gguf model files.")
    if engine == "whisper_cpp" and response != "whisper_segments":
        raise ValueError("Whisper.cpp requires the whisper_segments response schema.")
    gap = step.model.settings.get("sentence_gap_seconds", 1.0)
    _validate_number(step, "sentence_gap_seconds", gap, integer=False, allow_zero=False)


def _read_toml(path: Path) -> dict:
    with path.open("rb") as source:
        return tomllib.load(source)


def discover_workflow(path: str | Path) -> Path:
    """Resolve a workflow file, directory, or bundled preset name to one file.

    Args:
        path: A workflow TOML file; a directory holding `default.toml` or exactly
            one workflow; or the name of a bundled workflow preset.

    Returns:
        The resolved workflow file.

    Raises:
        ValueError: If a directory is ambiguous or no workflow matches.
    """
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        default = candidate / "default.toml"
        if default.is_file():
            return default.resolve()
        choices = sorted(candidate.glob("*.toml"))
        if len(choices) != 1:
            raise ValueError(
                f"Expected one workflow or default.toml in {candidate}; "
                f"found {len(choices)}. Select a workflow file explicitly."
            )
        return choices[0].resolve()
    if candidate.is_file():
        return candidate.resolve()
    preset = _bundled_preset("workflows", f"{path}.toml")
    if preset is not None:
        return preset
    raise ValueError(f"Workflow not found: {path}")


def _bundled_preset(category: str, filename: str) -> Path | None:
    """Find a bundled preset by file name anywhere under its category directory.

    Subdirectories only organize presets, for example `models/speech/whisper/`.
    Names stay unique, so workflows refer to a preset by name alone and moving a
    file between subdirectories does not change its name. A path relative to the
    category directory is also accepted.

    Args:
        category: Directory under `presets/`, such as `models` or `notes`.
        filename: Preset file name including its suffix, or a relative path.

    Returns:
        The preset file, or None when no bundled preset has that name.

    Raises:
        ValueError: If several bundled presets share the file name.
    """
    root = PRESETS / category
    direct = root / filename
    if direct.is_file():
        return direct
    matches = sorted(
        path for path in root.rglob("*") if path.name == filename and path.is_file()
    )
    if len(matches) > 1:
        listed = ", ".join(str(path.relative_to(root)) for path in matches)
        raise ValueError(f"Ambiguous {category} preset {filename}: {listed}")
    return matches[0] if matches else None


def _preset_path(name: str, category: str, directory: Path) -> Path:
    """Resolve a preset reference to a file next to the workflow or bundled.

    Args:
        name: File name relative to the workflow directory, or a bundled preset
            name with or without its suffix.
        category: Bundled preset category: `models`, `runtimes`, or `notes`.
        directory: Directory of the workflow file that refers to the preset.

    Returns:
        The preset file.

    Raises:
        ValueError: If the name is unknown or matches several bundled presets.
    """
    candidate = directory / name
    if candidate.is_file():
        return candidate.resolve()
    suffix = ".md" if category == "notes" else ".toml"
    filename = name if name.endswith(suffix) else name + suffix
    preset = _bundled_preset(category, filename)
    if preset is None:
        raise ValueError(f"Unknown {category} preset or file: {name}")
    return preset


def _load_model(name: str, directory: Path, overrides: dict) -> ModelConfig:
    """Read weight identity and artifact capabilities independently of the adapter."""
    data = _read_toml(_preset_path(name, "models", directory))
    settings = data.get("settings", {}) | overrides
    return ModelConfig(
        name=data.get("name", name),
        inputs=tuple(artifact_kind(kind) for kind in data["inputs"]),
        output=artifact_kind(data["output"]),
        repository=data.get("repository"),
        revision=data.get("revision"),
        filename=data.get("filename"),
        sha256=data.get("sha256"),
        settings=settings,
        quantization=data.get("quantization"),
    )


def _load_runtime(name: str, directory: Path, overrides: dict) -> RuntimeConfig:
    data = _read_toml(_preset_path(name, "runtimes", directory))
    return RuntimeConfig(
        name=data.get("name", name),
        engine=data["engine"],
        settings=data.get("settings", {}) | overrides,
        assets=data.get("assets", {}),
    )


def _load_asset(name: str, directory: Path) -> ModelAsset:
    """Read a companion's weight descriptor without inventing an output artifact."""
    data = _read_toml(_preset_path(name, "models", directory))
    return ModelAsset(
        name=data.get("name", name),
        repository=data["repository"],
        revision=data["revision"],
        filename=data["filename"],
        sha256=data["sha256"],
        quantization=data.get("quantization"),
    )


def _load_review(name: str, data: dict, directory: Path) -> ReviewConfig:
    """Read the prompts of a review, refusing those its method would not use."""
    label = f"[steps.{name}.review]"
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a table.")
    method = data.get("method")
    _check_review_method(method, label)
    needed, optional = REVIEW_PROMPTS[method]
    prompts = {*needed, *optional}
    limits = {"max_facts"} if "facts" in prompts else set()
    if "check" in prompts:
        limits.add("facts_per_request")
    _reject_unknown_keys(
        data,
        frozenset({"method", *prompts, *limits}),
        where=f"{label} with method {method!r}",
    )
    texts = {
        key: _preset_path(data[key], "notes", directory)
        .read_text(encoding="utf-8")
        .strip()
        for key in prompts & set(data)
    }
    return ReviewConfig(
        method, **texts, **{key: data[key] for key in limits & set(data)}
    )


def _load_step(name: str, data: dict, directory: Path) -> StepConfig:
    """Resolve a step and its explicitly named companion model presets."""
    template = None
    if data.get("template"):
        template = _preset_path(data["template"], "notes", directory)
    model = _load_model(data["model"], directory, data.get("model_settings", {}))
    if "output" in data:
        model = replace(model, output=artifact_kind(data["output"]))
    review = None
    if "review" in data:
        review = _load_review(name, data["review"], directory)
    step = StepConfig(
        name=name,
        model=model,
        backend=data["backend"],
        runtime=_load_runtime(
            data["runtime"], directory, data.get("runtime_settings", {})
        ),
        template=template,
        source=data.get("source"),
        instruction=template.read_text(encoding="utf-8").strip() if template else None,
        companions={
            role: _load_asset(preset, directory)
            for role, preset in data.get("companions", {}).items()
        },
        review=review,
    )
    if review is not None:
        _validate_review(step, review)
    return step


WORKFLOW_KEYS = frozenset(
    {"name", "inputs", "default_output", "download_missing", "steps"}
)
STEP_KEYS = frozenset(
    {
        "backend",
        "model",
        "runtime",
        "template",
        "source",
        "output",
        "model_settings",
        "runtime_settings",
        "companions",
        "review",
    }
)


def _reject_unknown_keys(data: dict, accepted: frozenset[str], *, where: str) -> None:
    """Fail on misspelled or unsupported keys instead of silently ignoring them.

    Args:
        data: One table read from a workflow file.
        accepted: Keys that table may contain.
        where: Human-readable location of the table, used in the error.

    Raises:
        ValueError: If the table contains keys outside `accepted`.
    """
    unknown = sorted(set(data) - accepted)
    if unknown:
        raise ValueError(
            f"Unknown key(s) {', '.join(unknown)} in {where}. "
            f"Accepted keys: {', '.join(sorted(accepted))}."
        )


def load_workflow(path: str | Path | WorkflowConfig) -> WorkflowConfig:
    """Read a workflow and resolve the model, runtime, and template presets it names.

    This reads files only; it does not download assets, load models, or start
    processes. `open_workflow` validates the dependency graph before preparing
    resources.

    Args:
        path: A workflow file, a directory, a bundled workflow name, or an already
            loaded configuration, which is returned unchanged.

    Returns:
        The parsed workflow configuration.

    Raises:
        ValueError: If the workflow cannot be found, names an unknown preset,
            contains unknown or missing keys, or declares an invalid note review.
    """
    if isinstance(path, WorkflowConfig):
        return path
    location = discover_workflow(path)
    data = _read_toml(location)
    try:
        _reject_unknown_keys(data, WORKFLOW_KEYS, where=str(location))
        for name, step in data["steps"].items():
            where = f"step {name!r} of {location}"
            _reject_unknown_keys(step, STEP_KEYS, where=where)
        steps = tuple(
            _load_step(name, step, location.parent)
            for name, step in data["steps"].items()
        )
        inputs = data.get("inputs", ["audio", "transcript", "diarized_transcript"])
        return WorkflowConfig(
            name=data.get("name", location.stem),
            steps=steps,
            inputs=tuple(artifact_kind(kind) for kind in inputs),
            default_output=artifact_kind(data.get("default_output", "note")),
            download_missing=data.get("download_missing", True),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Invalid workflow configuration in {location}: {error}"
        ) from error
