# Note models

Text note generators use backend `openai_chat` on a local llama-server. Qwen3.5 and
LFM3 text select runtime preset `llama_cpp` (upstream b11946); Bonsai selects
`llama_cpp_prism`. Each workflow accepts a plain or diarized transcript and writes a
Spanish SOAP note, so several generators can be evaluated on the same input,
including reference text, without repeating audio recognition.

## Variants

Sizes are the published weight files in decimal GB; runtime memory adds cache,
activations, and buffers. Only the selected workflow's model is prepared.

| Model | Format | Weights | Workflow |
| --- | --- | ---: | --- |
| Bonsai 2 2B | PQ2_0 | 0.52 GB | `bonsai_note` |
| Bonsai 2 4B | PQ2_0 | 1.15 GB | `bonsai_4b_note` |
| Qwen3.5-0.8B | Q4_K_M | 0.53 GB | `qwen35_08b_q4_k_m_note` |
| Qwen3.5-0.8B | Q8_0 | 0.81 GB | `qwen35_08b_q8_0_note` |
| Qwen3.5-2B | Q4_K_M | 1.28 GB | `qwen35_2b_q4_k_m_note` |
| Qwen3.5-2B | Q8_0 | 2.01 GB | `qwen35_2b_q8_0_note` |
| Qwen3.5-4B | Q4_K_M | 2.74 GB | `qwen35_4b_q4_k_m_note` |
| Qwen3.5-4B | Q8_0 | 4.48 GB | `qwen35_4b_q8_0_note` |
| LFM3-1.7B | Q4_K_M | 1.10 GB | `lfm3_17b_q4_k_m_note` |
| LFM3-1.7B | Q8_0 | 1.85 GB | `lfm3_17b_q8_0_note` |
| LFM3-1.7B QAD | Q4_0 | 1.05 GB | `lfm3_17b_qad_q4_0_note` |

QAD is a checkpoint trained to compensate for quantization, stored as Q4_0; it is
kept separate from the ordinary Q4_K_M. PQ2_0 and Q4_K_M are different weight
types too.

Sources (each preset pins repository, revision, and SHA256):

- Qwen: [0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF),
  [2B](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF), and
  [4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), converted by Unsloth AI
  from Qwen's models. Qwen publishes no GGUF for these sizes.
- Bonsai: [2B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) and
  [4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) from Prism ML,
  using the Prism fork's kernels.
- [LFM3-1.7B GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) from Liquid. The
  direct audio workflow is [`lfm3_audio_note`](lfm3.md).

Qwen and Bonsai declare Apache-2.0. LFM3 uses the
[LFM Open License v1.0](https://www.liquid.ai/lfm-license), with an annual revenue
threshold for free commercial use.

## Run from text or a saved transcript

```bash
# Download and verify one variant without loading it.
uv run scribnic setup --workflow qwen35_08b_q4_k_m_note

# Generate from plain text, then reuse exactly the same text with another model.
uv run scribnic run conversation.txt \
  --workflow qwen35_08b_q4_k_m_note --output-dir runs/qwen08-q4
uv run scribnic run conversation.txt \
  --workflow lfm3_17b_qad_q4_0_note --output-dir runs/lfm3-text-qad

# Recognize audio once and reuse the transcript.
uv run scribnic run consultation.wav --workflow whisper_bonsai_vad \
  --output transcript --output-dir runs/shared-transcript
uv run scribnic run runs/shared-transcript/transcript.json \
  --workflow qwen35_08b_q4_k_m_note --output-dir runs/qwen08-from-whisper
```

`whisper_qwen35_08b_q8_0` runs Whisper small Q8 with VAD and Qwen3.5-0.8B Q8 in one
command. To use any of these generators in another pipeline, keep that pipeline's
speech steps and set the note step's model and runtime:

```toml
[steps.note]
backend = "openai_chat"
model = "Qwen3.5-0.8B-Q4_K_M"
runtime = "llama_cpp"
template = "soap_es"
source = "speech"

[steps.note.model_settings]
temperature = 0.0
```

For LFM3, keep the workflow's `thinking = true` together with its `server_options`
table and zero reasoning budget. The template leaves the protocol block open and
the server closes it immediately, with no free reasoning tokens; prefilling a
closed block produced an orphan `</think>` with b11946. Override tables replace the
whole table. The client still rejects thinking tags in the final content rather
than stripping them.

## Long consultations

The model context is what limits a transcript. All text note workflows use 32,768
tokens. That holds about one hour of speech together with the longest allowed note.

**How the size was chosen.** Tokens were counted with llama-server's own tokenizer:

| Transcript | Tokens per word |
| --- | ---: |
| 57 English consultations (PriMock57) | 1.66 on average, 1.87 at most |
| The same 57 in Spanish | 1.87 on average, 2.13 at most |

These are Bonsai and Qwen figures, speaker labels included; LFM3 reaches 2.19. One
hour at 150 to 170 words per minute is then 15,000 to 23,000 tokens, plus 285 for the
instructions and up to 2,048 for the note.

**What it costs in memory.** Peak llama-server RSS on Linux x86_64, CPU only:

| Model | Context 8,192 | Context 32,768 |
| --- | ---: | ---: |
| Bonsai 2 2B | 1.38 GB | 1.69 GB |
| Bonsai 2 4B | 2.95 GB | 3.77 GB |
| Qwen3.5-4B Q4_K_M | 4.79 GB | 5.61 GB |

A session can write many notes without growing, because the server's cache of earlier
prompts is off (`cache-ram = 0`). With that cache on, Bonsai 2B gained 0.29 GB with
each one-hour consultation.

Memory is reserved at startup, so short consultations pay for it too. To save it,
set a smaller context in the workflow:

```toml
[steps.note.runtime_settings]
context_size = 8192
```

**When a transcript does not fit**, the run stops with an error that gives the tokens
needed and the `context_size` to set. Nothing is truncated, and note steps refuse
`context-shift = true`. `max_input_chars` in `[steps.note.model_settings]` is an
optional extra cap; no preset sets it.

**What a one-hour note misses.** We wrote one Spanish consultation of 8,526 words
(15,198 tokens with the prompt) and placed six facts at known positions. One run per
model, on a laptop CPU with six threads that other jobs were also using:

| Fact (position in the transcript) | Bonsai 2B | Bonsai 4B | Qwen3.5-4B Q4_K_M |
| --- | --- | --- | --- |
| Amoxicillin allergy (4%) | Missing | Missing | Kept |
| HbA1c 8.3% (15%) | Missing | Missing | Kept |
| Fall in the shower three weeks ago (27%) | Missing | Missing | Kept |
| Sister with colon cancer at 52 (52%) | Missing | Missing | Partial: no age |
| Blood pressure 162/94 (70%) | Missing | Kept | Kept |
| Apixaban 5 mg twice a day (94%) | Partial: no dose | Kept | Kept |
| **Time to note** | 142 s | 465 s | 415 s |

A complete note is not a correct note:

- **Bonsai 2B** is not usable at this length. It answered in English, reported chest
  pain and fainting that the patient denies, and listed ibuprofen and enalapril as
  treatment although both were stopped. At temperature 0 it kept none of the six.
- **Bonsai 4B** wrote three wrong doses: losartan 5 mg (said: 50), bisoprolol 1.25 mg
  (said: 2.5), and metformin 2,000 mg (said: 1,000).
- **Qwen3.5-4B** wrote paracetamol 1 g a day at most (said: up to three), a heart rate
  of 120 (said: 112), and left out the follow-up date.

This is one invented consultation, so it shows what can go wrong, not how often.

## Review the note

> **Experimental.** We have not measured yet whether a review makes notes better or
> worse. No bundled workflow uses it.

Small models leave facts out of a note. A review gives the same model a second chance
to include them. It adds waiting time, because the model answers more requests.

| Method | What the model does | Prompts |
| --- | --- | --- |
| `facts_first` | Lists the facts, then writes the note with the list in view | `facts` |
| `check` | Writes the note, lists the facts without seeing it, says which ones the note lacks, and adds them | `facts`, `check`, optional `correct` |
| `revise` | Writes the note, then is asked to improve it | `revise` |

Add a table to the note step:

```toml
[steps.note.review]
method = "check"
facts = "facts.md"
check = "check.md"
correct = "correct.md"
max_facts = 40
facts_per_request = 4
```

Scribnic brings no review prompts: write them as files next to the workflow. This is
a `check.md`:

```text
NOTE:
{note}

FACTS:
{facts}

For each fact, answer "present" if the note states it and "absent" if it does not.
```

- `check` and `correct` must contain `{note}` and `{facts}`. In `correct`, `{facts}` is
  the list of missing ones. These two requests do not include the transcript.
- `facts` and `revise` need no fields: the model has the transcript in view.
- Leave `correct` out to get the missing facts and keep the note as it was written, for
  example to show them to the clinician.
- The model may list up to `max_facts` facts, 40 if you leave it out. A list that
  reaches the limit may be incomplete.
- `check` asks about `facts_per_request` facts at a time, 4 if you leave it out. Asked
  about many at once, a small model answers "present" to nearly all: in a trial on one
  consultation, with the same prompt, Bonsai 4B called none of 33 facts missing when
  asked about all of them, and 4 when asked in groups of 4. All 4 were missing. Smaller
  groups take longer.

**What you get.** `note.text` is the final note. `note.review` has the listed `facts`,
the `missing` ones, and the `draft` from before the review. All of it is saved in
`note.json`. The step's `usage` and `timings` add up all the requests, and `passes` has
each one.

**If the review fails**, you get the draft, and `note.review.error` says why.
`facts_first` has no draft, so there the run fails.

**Server.** The lists are JSON, so the server must support `response_format` with a JSON
schema. These requests ignore the step's temperature and penalties. A penalty on
repeated words would push the model from "present" to "absent".

## Comparison conditions

The workflows share the `soap_es` template, seed 42, at most 2,048 output tokens, and
a 32,768-token context. Each family keeps its author's sampling profile:

| Family | Profile |
| --- | --- |
| Qwen3.5 | Temperature 0 |
| Bonsai 4B | Prism's non-thinking profile: temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5, repetition 1.0 over 64 tokens ([source](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/SMALL-MODELS.md)) |
| LFM3 text | Temperature 0.1, top-k 50, repetition 1.1, top-p 1, min-p 0 ([source](https://huggingface.co/LiquidAI/LFM3-1.7B#inference)) |

Comparing families therefore means recording sampling settings as well as prompt,
input, and quantization; each run already saves its effective configuration.
Bonsai 4B and LFM3-1.7B Q8_0 were run on the same reference text with Bonsai 2B as
a control; see the [text note evaluation](text_note_evaluation.md). The other
variants still need real inference. When choosing, compare figures, doses,
intervals, negations, follow-up, and fact attribution alongside resources.
