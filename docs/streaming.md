# Incremental audio

A speech step opts in with `mode = "streaming"`. The backend picks the strategy from
the declared protocol; the runtime is the same resident server as offline.
`WorkflowSession` orchestrates and saves artifacts; it does not implement windows
or WebSockets.

| Workflow | Processing | Service input |
| --- | --- | --- |
| `nvidia_cpp_streaming` | Cache-aware ASR + diarization | PCM over the native WebSocket |
| `nvidia_cpp_asr_streaming` | Same ASR without the diarizer | PCM over the native WebSocket |
| `nemotron_bonsai_streaming` | Pieces cut at pauses, each recognized once | None: runs inside Scribnic |
| `nemotron_qwen_streaming` | The same, with a larger note model | None: runs inside Scribnic |
| `whisper_bonsai_streaming` | Overlapping windows, encoder recomputed | Small WAV files over HTTP |
| `lfm3_audio_note` | Causal encoder and incremental prefill; direct note | PCM over the llama-server WebSocket |

Whisper and NVIDIA produce one final transcript and then one note. Use
`--output transcript` with Whisper and NVIDIA ASR, or `--output diarized_transcript`
with diarized NVIDIA. LFM3 produces a note directly, with no transcript or
transcript updates; see [LFM3-Audio](lfm3.md).

```bash
# Consume the file as fast as inference allows.
uv run scribnic run consultation.wav --workflow nemotron_bonsai_streaming
uv run --extra streaming scribnic run consultation.wav --workflow nvidia_cpp_streaming

# Simulate audio arriving during a consultation, through the same pipeline.
uv run scribnic run consultation.wav --workflow nemotron_bonsai_streaming --realtime
```

## Record from the microphone

```bash
uv run scribnic run                  # Default microphone, nemotron_bonsai_streaming.
uv run scribnic devices              # List the inputs.
uv run scribnic run --device "USB"   # A number, a name, or part of a name.
```

The speech model loads first and the device opens after it, so recording starts when
the screen says so. **Enter** finishes: audio still waiting is transcribed and then
the note is written. **Ctrl+C** cancels with exit code 130. Both keep everything
captured in `runtime/recording-*.wav`, and a cancelled run prints the command that
turns that file into a note.

Text appears at the speaker's pauses, every 4 to 10 seconds, and does not change
afterwards. With `whisper_bonsai_streaming` the newest words are dimmer because the
next window may revise them. The screen warns
when the microphone seems muted, or when more than five seconds of audio wait for
transcription. Recording needs an interactive terminal; scripts pass a file or use
the Python API.

Capture uses [miniaudio](https://pypi.org/project/miniaudio/). Its wheels for Linux
(x86_64 and ARM64), macOS, and Windows need no compiler and no PortAudio. Linux
needs a running PipeWire or PulseAudio, or ALSA (`libasound2`). On macOS, allow the
terminal under Privacy & Security > Microphone; without permission macOS delivers
silence.

```python
from scribnic import Microphone, open_workflow

with open_workflow("nemotron_bonsai_streaming") as session:
    session.start(output="transcript")  # Load speech before opening the device.
    with Microphone() as microphone:  # Another thread calls microphone.stop().
        result = session.run_stream(microphone, output_dir="runs/visit")
```

| Event | Result |
| --- | --- |
| `stop()` | The device closes, queued audio is delivered, and iteration ends |
| Consumer slower than speech | Audio queues up to 30 minutes (57.6 MB), then `MicrophoneError` |
| Disconnection, or 5 s without audio | `MicrophoneError` |
| Whole recording below -60 dBFS | `SilentRecordingError`: a muted microphone must not become a note |

After an error or a cancellation, audio that recognition had not read is still added
to the saved WAV. Losses inside the operating system are not signalled to
applications; Scribnic logs a warning when a device delivers clearly less audio than
the elapsed time.

## Sources and Python API

`run_stream` takes an iterable of `bytes`: PCM16 little-endian, mono, 16 kHz, in
whole frames. The source can be a `Microphone`, replay a WAV, or receive audio from
another application. The caller owns the source and must be able to stop it when it
blocks. A source that captures ahead can offer `drain()`, as `Microphone` does, so
that a run that ends early still saves what was captured.

```python
from pathlib import Path
from scribnic import open_workflow, wav_chunks

with open_workflow("nemotron_bonsai_streaming") as session:
    session.start(output="transcript")  # Load speech before opening the device.
    result = session.run_stream(
        wav_chunks(Path("consultation.wav"), realtime=True),
        output_dir="runs/consultation-incremental",
    )
    print(result.note.text)
```

Use `session.start(output="diarized_transcript")` for diarized NVIDIA. Preloading
only the speech step lets the note generator load later.

`on_update` is an optional callback receiving
`TranscriptUpdate(text, audio_seconds, final, settled)`. Each update replaces the
previous text rather than appending to it. Whisper may revise the overlap; `settled`
counts the leading characters that will not change, or is `None` when unknown.
NVIDIA publishes finalized blocks and keeps native deltas in the log, because its
contract does not identify every revision unambiguously. `final=True` means the
input ended.

`cancel` takes a `threading.Event`, checked between input blocks. It cannot unblock
an external device; that belongs to the capture code. Reading applies consumer
backpressure and never drops audio silently. A hardware callback must manage its
own queue or write to disk, as `Microphone` does; it cannot assume Python always
keeps pace.

The run saves `runtime/recording-*.wav`, records it as an `AudioFile` with duration
and hash, and reuses the usual storage, reports, CPU/RSS sampling, and spans. Audio
already received is kept if the run is interrupted. Without `output_dir`, the
recording goes to the diagnostics cache.

## Pieces cut at pauses

`nemotron_bonsai_streaming` uses [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp),
which runs inside Scribnic: there is no server, port, or upload. Its model is more
accurate with whole sentences than word by word, so the recording is cut where nobody
speaks. A piece ends at the first pause of 400 ms after `min_piece_seconds` (4). If
nobody pauses, it ends at the quietest moment before `max_piece_seconds` (10), which
may fall inside a word. Pieces do not overlap and none is recognized twice. Files go
through the same steps.

Word errors on seven synthetic Spanish recordings of 1.5 to 5 minutes, 2,699 words,
with numbers written the same way on both sides:

| | Word errors | Speed on the RK3588 |
| --- | ---: | ---: |
| Whisper small, 10 s windows (`whisper_bonsai_streaming`) | 8.0% | 2.4× real time |
| Nemotron 3.5 ASR 0.6B, word by word | 5.6% | (3.3×) |
| Nemotron Labs Unified 0.6B, pieces of 4 to 10 s (the preset) | 2.9% | 3.8× (4.1×) |
| The same, pieces of 8 to 20 s | 2.6% | (4.1×) |
| The same, whole file | 2.1% | not measured |

Speeds in brackets are of the engine alone; the others, of a file sent to
`scribnic serve`. None of 32 clips without speech gave text. The voices are synthetic and clear: real
consultations, with noise and people talking over each other, still need measuring.

The model's own word-by-word mode reached 0.6× on that board, too slow to follow
speech. The board's Mali graphics chip ran out of memory with this model, so the preset
uses the CPU; `runtime_settings.device = "auto"` lets a computer use its graphics card.

A crash in the engine would end Scribnic too, since they share a process. A cancelled
recording ends when the piece in progress does, about 2.5 s at most on that board.

## Read the conversation before the note

On a small computer most of the wait for a note is the model reading what was said.
With `read_ahead = true` in the note step's `runtime_settings`, as in
`nemotron_bonsai_streaming`, the note model reads during the recording. When the
recording ends only the last words are left.

```toml
[steps.note.runtime_settings]
read_ahead = true
```

- It works with `openai_chat` on `llama_cpp`, and only when the note model is already
  loaded: always in `scribnic serve`, or after `session.start()`.
- It only reads words that will not change, so it helps most with speech engines that
  do not revise their text.
- The note request is the same with and without it, but the wording of the note can
  differ, even at temperature 0. Reading in parts rounds numbers differently, and a
  small model often hesitates between two words.
- If reading early fails, the note model reads everything at the end, as before.
- Speech and reading share the processor during the recording.

## Whisper windows

The preset uses `window_seconds = 10` and `overlap_seconds = 2`, so each window
advances 8 s; override them in `[steps.speech.model_settings]`. The client requests
per-word timestamps, shifts them to the original audio, and reconciles the overlap
by text. Without a compatible anchor it uses the temporal midpoint and clips the
intervals that cross it, keeping word order. If only one of the two windows has
words in the overlap, they are all kept. The policy is recorded in the result
and native timestamps stay in the JSONL log. The last window with new audio is
always processed. The final transcript groups words into sentences at pauses longer
than `sentence_gap_seconds` (1 s by default), as with NeMo.

Whisper normally encodes 30 s for every request, most of it padding here.
`encoder_context_seconds = 12.8` encodes only the window and a margin. It cannot be
shorter than the window: Whisper drops the audio beyond its context without an error.
Remove the setting to encode 30 s again. If you raise `window_seconds`, raise it too.

Each window goes through Silero voice detection first, as in the offline workflows.
whisper-server maps the times back to the window, so they stay relative to the
original audio. A recording without speech gives an empty transcript and
[no note](python_api.md#recordings-without-speech).

On eight two-minute excerpts with Whisper small, detection changed word errors from
19.3% to 18.6%, and the words recognized correctly from 2,142 to 2,166 of 2,581. It
does not prevent every loss: Whisper can skip a whole phrase in a window, with or
without detection, and moving the window by 20 ms can be enough to lose or recover it.

`whisper_bonsai_streaming` waits for 500 ms of silence before cutting and keeps 200 ms
around the speech, instead of the preset's 100 and 30. On eight recordings that were
not used to choose them, word errors went from 18.1% to 16.4% (17.0% without
detection). None of 32 clips without speech reached the note. Quiet speech (-20 dB)
still lost one phrase. Use these values only with the 12.8 s encoder context: with
30 s they lost a whole diagnosis sentence.

Boundary errors and repetitions still need evaluation. The result is not
guaranteed to match offline inference, nor to use less compute: the model stays
loaded but the encoder reprocesses every window. The official `whisper-stream`
example also uses windows; its SDL capture is not needed for this PCM source and
does not turn the HTTP server into OpenAI Realtime.

## NVIDIA and network contracts

NeMo receives 200 ms chunks and keeps the acoustic cache and diarizer state for the
connection; chunk size is not the encoder's internal context. The client sends one
`commit` at the end, which in v0.2.0 finishes and resets recognition and speaker
state. Internal endpointing can produce intermediate finals without opening a new
request. The native protocol differs from OpenAI Realtime in session, events, IDs,
and diarization; see [NVIDIA NeMo](nvidia.md#input-modes).

## Memory and measurement

WAV validation reads in blocks and native events are written to JSONL rather than
kept in a list. Whisper retains one window of PCM; transcript text and the
diarizer's internal state can still grow with the consultation. Weights and compute
buffers stay resident, so total RAM is not constant. Streaming transcription does
not shrink the note generator's context: for long recordings, request only the
transcript and evaluate the note separately.

Request time includes waiting for the source. A `--realtime` replay and an
unpaced one measure different things; label them separately when comparing RTF.
The CLI records those flags in `telemetry/invocation.json`; a Python application
must record how it paces its source. Window/event JSONL files and final responses
are in `runtime/`. Run latency benchmarks without `--profile`.

Checked on WSL/Linux CPU with the same 24 s WAV for diarized NVIDIA and Whisper,
both followed by Bonsai. Live recording was checked there with a simulated device
that plays a public consultation at real-time pace, and for a few seconds with the
real WSL microphone. That shows execution and artifact generation; quality, other
platforms' devices, and hours-long recordings need their own validation.
