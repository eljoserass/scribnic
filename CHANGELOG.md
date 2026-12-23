# Changelog

All notable changes to Scribnic are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version is
`0.x`, a minor release may contain breaking changes; they are listed under
**Breaking changes**.

Draft entries with `uvx git-cliff --unreleased` and edit them before committing;
see [docs/releasing.md](docs/releasing.md).

## [Unreleased]

### Features

- `transcribe_cpp` accepts `context`, a text the speech model reads before the audio,
  and `vocabulary`, a list of terms. Whisper and Qwen3-ASR use them. `word_times = false`
  admits models without word times. New presets: Whisper small, Whisper large v3 turbo,
  and Qwen3-ASR 0.6B.
- `scribnic serve`, in the new optional `serve` extra, turns a machine with a
  microphone and the models into the backend of a clinician's web page. It keeps the
  models loaded, runs one consultation at a time, streams the transcript, writes the
  note, and forgets a consultation when asked. It needs an access code and listens on
  this machine only by default. See [docs/serve.md](docs/serve.md).
- The box is not an archive. The page takes each finished consultation, checks that the
  browser stored it, and deletes it from the box. What no page collects expires after
  `--keep-hours`, 24 by default.
- `WorkflowSession.interrupt()` kills the session's engines from another thread, so a
  blocked call fails at once.
- Web page for the clinician in `src/scribnic/web`: starts and stops a recording on
  the AI box, shows the transcript as it arrives, and lets the clinician edit, sign,
  copy, and download the note. Plain files, no Node or internet needed. Consultations
  are kept in the browser. See [docs/web_client.md](docs/web_client.md).
- `scribnic run` without an input file records from the microphone and shows the
  transcript live. Enter finishes and writes the note; Ctrl+C cancels and keeps the
  recording. `--device` selects an input, `scribnic devices` lists them, and
  `--workflow` defaults to `nemotron_bonsai_streaming` when recording.
- Speech with [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp),
  inside Scribnic and without a server, in the new `nemotron_bonsai_streaming`. It is
  the default for recordings. On seven synthetic Spanish recordings it made 2.9% word
  errors against 8.0% with Whisper, and it is faster on an RK3588. It adds the
  `transcribe-cpp` package (about 20 MB) and a model of 740 MB. See
  [docs/streaming.md](docs/streaming.md#pieces-cut-at-pauses).
- The note starts sooner after a live recording: the note model reads the conversation
  while people speak. On in `nemotron_bonsai_streaming`; set `read_ahead` in the note
  step's `runtime_settings` elsewhere. See
  [docs/streaming.md](docs/streaming.md#read-the-conversation-before-the-note).
- The Spanish SOAP template tells the model that the transcript may have wrong words, and
  asks it to mark unclear medicines and doses with «(verificar)».
- `nemotron_qwen_streaming` records like `nemotron_bonsai_streaming` and writes the
  note with Qwen3.5-4B: better notes, and a longer wait on a small computer.
- Bonsai runs on Prism's llama.cpp `prism-b12389`. On an RK3588 processor, Bonsai 2 2B
  reads 74 tokens per second instead of 25 and writes 27 instead of 15.
- Python API: `Microphone`, `input_devices`, and `application.record`.
  `TranscriptUpdate.settled` says how much of a live transcript will not change.
- A recording that is silent from start to end fails instead of producing a note.
- Experimental: a note step can review its own note with `[steps.note.review]`. The
  model lists the facts of the conversation first, checks its note against them, or
  revises it. `Note.review` keeps the facts, the missing ones, and the draft. It adds
  waiting time, and its effect on notes has not been measured. See
  [docs/note_models.md](docs/note_models.md#review-the-note).

### Bug fixes

- A recording in which nobody speaks no longer becomes a note. Whisper answered
  silence with `[Música]` and the note model invented a patient. The run now raises
  the new `NoSpeechError`, a `WorkflowRunError`, before the note model is called and
  keeps the audio and the transcript. Direct audio-to-note workflows are not covered.
- All bundled Whisper presets detect speech first. This changes the transcripts of
  `whisper_bonsai` and `whisper_bonsai_streaming`; `whisper_bonsai_vad` is now the
  same as `whisper_bonsai`. Run `scribnic setup` again before using `--offline`.
  `whisper_bonsai_streaming` uses gentler detector settings, so fewer phrases are lost.
  Custom workflows that send Whisper presets to an external server need a VAD model
  there, or `vad = false`.
- Labels for music, applause, and silence are dropped from transcripts.
- Windowed Whisper keeps words that only one of two overlapping windows recognized.
- Linux ARM64: `llama_cpp` and `llama_cpp_prism` now install their pinned ARM64
  builds, so the Bonsai, Qwen, and LFM3 workflows no longer stop with "No packaged
  runtime". These builds need glibc 2.38 or newer (Ubuntu 24.04, Debian 13). On an
  older Linux, or a processor without a prebuilt archive, `setup` compiles the same
  pinned commit instead; that needs a C++ compiler. Both use the CPU only.
- On processors that mix fast and slow cores, Linux only, the native engines use the
  fast ones by default. On an RK3588 Whisper small went from about 5.6 to 4.5 s for a
  10 s window. Setting `threads` still wins.
- Loopback inputs, which record what the computer plays, are no longer offered as
  microphones or taken as the default one.
- Consultations of about one hour now produce a note. The 12,000-character limit is
  gone from every text note preset; the model context is the limit, and
  `max_input_chars` remains as an optional cap.
- A transcript that does not fit the context fails with the tokens it needs and the
  `context_size` to set. Nothing is truncated: note steps reject `context-shift = true`.
- An incomplete note now says whether the context or `max_tokens` ran out, and a
  timeout names the setting to raise.

- A session that writes many notes no longer grows with each one. llama-server kept up
  to 8 GB of earlier consultations in memory; that cache is now off.

### Changes

- Text note workflows use a 32,768-token context (was 8,192), up to 2,048 output
  tokens (was 768), and a 1,800-second request timeout (was 120 for Bonsai and 600 for
  the rest). This takes 0.3 to 0.8 GB more memory. Notes for short transcripts did not
  change in six before-and-after runs.
- `whisper_bonsai_streaming` encodes 12.8 s per window instead of 30 s, with the new
  `encoder_context_seconds`. On an RK3588, 90 s of speech took 38 s instead of 76 s.
  Word errors over five synthetic Spanish recordings, 2,141 words: 8.9 % against 10.5 %.
- Small models leave out or distort much of a one-hour consultation; see
  [long consultations](docs/note_models.md#long-consultations).

### Maintenance

- New base dependency: `miniaudio`, with `cffi` and `pycparser`.

## [0.1.0] - 2026-11-24

First tagged release. It summarizes development from 2026-09-25 to 2026-11-24.

### Tested on

- **macOS 15.6, Apple Silicon** (Mac Studio, M3 Ultra, 512 GB): a full PriMock57
  run through scribe_eval with Whisper small Q8_0 on whisper.cpp (Metal), then
  Bonsai 2 2B PQ2_0 on the Prism llama-server. llama-server sees the Metal device,
  but Scribnic does not yet log where it offloads layers.
- **Linux x86_64 (WSL2), CPU only, 11 GiB:** the bundled workflows, except the full
  MOSS checkpoints and the SGLang service.
- **CI:** unit tests with fakes on Linux, macOS, and Windows, Python 3.12 and 3.14.
  Windows has had no full run.

### Features

- Workflow core: artifacts (`AudioFile`, `Transcript`, `DiarizedTranscript`,
  `Note`), declared step inputs and outputs, dependency resolution before model
  preparation, and a reusable `WorkflowSession` that keeps models loaded and
  artifacts isolated per request.
- Model and runtime presets with pinned repositories, revisions, SHA256 checksums,
  and weight formats, prepared from a versioned cache by `scribnic setup`.
- Managed local runtimes for `whisper-server`, `llama-server`, and NVIDIA
  `nemo-speech`, plus external OpenAI-compatible endpoints.
- Speech recognition presets: Whisper tiny through large-v3 and turbo, Parakeet
  TDT 0.6B v3, Nemotron streaming ASR and diarization, and MOSS Transcribe-Diarize.
- Note generation presets: Ternary Bonsai 2B/4B, Qwen3.5 0.8B/2B/4B, and LFM3 1.7B
  in Q4/Q8 quantizations, with Spanish SOAP templates.
- Direct audio-to-note workflows with LFM3-Audio (incremental prefill) and
  MOSS-Audio-4B-Thinking.
- Incremental audio: `run_stream` with windowed Whisper over HTTP and NVIDIA
  WebSocket streaming, including transcript snapshots and a final note.
- Note generation from supplied plain or diarized transcripts, without speech
  recognition.
- Typer CLI with Rich progress, `run` and `setup` commands, shell completion, and
  `--version`.
- Observability: per-step checkpoints, OpenTelemetry spans and metrics with
  optional local JSONL export, CPU/RSS sampling of owned processes, optional
  operator profiles, and an HTML run report.

### Bug fixes

- Reject unknown keys in workflow files instead of ignoring them, and reject note
  steps without a template before any server starts.
- Keep engine timestamps instead of rejecting transcripts with unusual timing.
- Group windowed Whisper words into sentences.
- Read the MOSS checkpoint index as UTF-8 instead of the locale encoding
  (Windows).
- Show service loading before inference progress, across all adapters.
- Replace quantized weights from personal accounts with sources from identified
  organizations.

### Documentation

- English documentation for the CLI, Python API, presets, streaming, model sources,
  and the validated model/runtime/platform combinations.
- Contribution, security, and release guides.
- README starts with the most exercised workflows (`bonsai_note`, `whisper_bonsai`),
  lists models by role and family, and summarizes how a model gets a preset.

### Maintenance

- Model presets are grouped by role and family under `presets/models/`
  (`speech/`, `note/`, `audio_note/`). Preset names are unchanged, and duplicate
  names are rejected.
- Release under the MIT license, with citation metadata in `CITATION.cff`.
- Accept `openai` 3 and, in the `[streaming]` extra, `websockets` 17.
- Continuous integration for linting, formatting, base installation without Torch,
  and unit tests; Dependabot updates; pre-commit hooks.

[Unreleased]: https://github.com/eljoserass/scribnic/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/eljoserass/scribnic/releases/tag/v0.1.0
