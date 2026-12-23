# Serve a box to a clinician's page

`scribnic serve` is for one setup: a small machine (the box) has the microphone and
the models, and the clinician's computer only has a web page. The page says "record"
and "finish"; the box answers with the transcript and the note. Audio from the box's
microphone never crosses the network.

One box handles one consultation at a time. The bundled workflows write Spanish notes.

## Start it

```sh
uv sync --locked --extra serve
uv run scribnic serve
```

```text
Connect to: http://127.0.0.1:8765
Access code: k7fm-2xqa-9wnd-hs4t
Loading the models of nemotron_bonsai_streaming
Models loaded. Ready.
```

The first start downloads the models. `Ctrl+C` stops the microphone, ends the
consultation and closes the engines.

| Option | Use |
| --- | --- |
| `--workflow` | Another workflow with a transcript step. Live recording needs a streaming one; others accept uploads only. |
| `--host`, `--port` | Where to listen. The default host only accepts the box itself. |
| `--device` | Microphone name or index. |
| `--data-dir` | Where consultations are kept. |
| `--keep-hours` | How long to keep a finished consultation that no page has collected. 24 by default. |
| `--offline` | Never download; fail if something is missing. |
| `--access-code-file` | Your own code, 12 characters or more, in a file only you can read. |
| `--allow-origin` | Exact origin of a page hosted elsewhere, such as `https://scribe.example`. Repeatable. |
| `--tls-cert`, `--tls-key` | Serve HTTPS with your certificate. |

### On a small ARM board

Tested on an RK3588 with Debian 12 and 16 GB, on the CPU. The first setup compiles
llama.cpp, which took 6 minutes and needs a C++ compiler and `uv` or CMake. The speech
engine comes compiled.

With a synthetic Spanish consultation of 90 s:

| | `nemotron_bonsai_streaming` | `nemotron_qwen_streaming` | `whisper_bonsai_streaming` |
| --- | --- | --- | --- |
| First text after speech begins, live | 11 s | 11 s | 14 s |
| Transcript complete after "finish", live | 1 s | 1 s | 4 s |
| Note after "finish", live | 6 s | 44 s | 39 s |
| Transcribing the same audio as a file | 24 s | 24 s | 38 s |
| Memory of the note model | 1.6 GB | 6.5 GB | 1.6 GB |

"Live" replays the audio at the speed of speech, without a microphone. The speech
model and Scribnic together take 1.2 GB of memory.

`nemotron_qwen_streaming` writes better notes and is slower, because Qwen3.5-4B is a
larger model than Bonsai 2 2B. Choose it with
`scribnic serve --workflow nemotron_qwen_streaming`. About 2.6 GB of its memory is the
model file, which the system can take back. The first two columns read the
conversation while people speak; see
[streaming](streaming.md#read-the-conversation-before-the-note).

A longer conversation gives a longer wait; see
[#52](https://github.com/eljoserass/scribnic/issues/52).

## Connect the clinician's computer

**A direct cable is the simple option.** Join both computers with a network cable or a
USB network link, give each end a fixed address, and listen only there:

```sh
uv run scribnic serve --host 192.168.100.1
```

**Over a hospital network, use HTTPS.** Plain HTTP lets others on the network read
transcripts, notes and the access code. The server warns about this at startup.

Open the printed address in a browser and type the code. The page loads without the
code; everything else needs it.

## The API

Every request below `/v1` carries `Authorization: Bearer <access code>`.

| Request | Answer |
| --- | --- |
| `GET /v1/status` | `state` is `loading`, `ready`, `busy` or `error` |
| `POST /v1/consultations` with `{"source": "microphone"}` | 201, starts recording |
| `POST /v1/consultations` with a WAV body, `Content-Type: audio/wav` | 201, mono PCM16 at 16 kHz, up to 512 MiB |
| `GET /v1/consultations/{id}` | the consultation |
| `GET /v1/consultations/{id}/events` | server-sent events with the whole consultation, until it ends |
| `POST /v1/consultations/{id}/finish` | 202, ends the recording; the note follows |
| `POST /v1/consultations/{id}/cancel` | 202, abandons it |
| `DELETE /v1/consultations/{id}` | 204, removes it from the box |

```sh
BOX=http://127.0.0.1:8765/v1
AUTH="Authorization: Bearer k7fm-2xqa-9wnd-hs4t"
curl -H "$AUTH" -H "Content-Type: audio/wav" --data-binary @visit.wav $BOX/consultations
curl -N -H "$AUTH" $BOX/consultations/ID/events
curl -H "$AUTH" -X DELETE $BOX/consultations/ID
```

A consultation has `status` (`recording`, `transcribing`, `writing_note`, `done`,
`error` or `cancelled`), `transcript`, `note`, `error`, `audio_seconds` and
`input_level`. Each `transcript` replaces the previous one. If the note fails, the
transcript is still there.

Errors look like `{"error": {"code": "busy", "message": "..."}}`. After an engine
fails, or when a note is cancelled, the box loads its models again: `state` is
`loading` for a few seconds.

## What is stored, and where

The box runs the models; the clinician's computer keeps the consultations. While one
is in progress its files are on the box. When it ends, the page saves the transcript
and the note in the browser, checks that they are there, and sends `DELETE`. The
recording is deleted with the rest: the page never receives it.

The data directory is `~/.local/share/scribnic-serve` on Linux. Only its owner can
open it; the server refuses to start otherwise.

| Path | Content | Removed |
| --- | --- | --- |
| `consultations/<id>/` | recording, transcript, note, engine output | on `DELETE`, or `--keep-hours` after the end |
| `engines/` | logs of the running engines: timings, no text in our tests | emptied on `DELETE`, removed at startup |
| `usage.jsonl` | one line per consultation: times, durations, status, workflow, models, error code | never |
| `access-code` | the code | delete it to get a new one at the next start |

- **A consultation nobody collects expires.** If the page is closed before the end,
  it collects the consultation at its next visit. After `--keep-hours` the box deletes
  it anyway. After a restart the time counts from the start of the consultation.
- With `curl` or your own client, send the `DELETE` yourself once you have the note.
- `speech_seconds` in the usage log includes the time spent recording.
- Deleting removes files; it does not overwrite the disk. Encrypt the box's disk.
- The note engine keeps the last conversation in memory until the next one or until
  the server stops.
- `scribnic run`, and Python calls without `output_dir`, are separate. The latter
  leave recordings and transcripts in `~/.cache/scribnic/logs`.

## Security in short

- Wrong codes are answered after a second. Several at once from one address block
  that address until they are answered.
- The code is printed only on a terminal. In a redirected log you get the file's path.
- Request logs are off. Engine errors, which can quote text, go to the page and not to
  the console.
- Other web pages cannot use the API unless you name them with `--allow-origin`.
- If the server is killed outright (`kill -9`, out of memory), its engines keep
  running. Run it as a systemd service: systemd then stops them too.
