"""A note step that reviews its own note: what it asks, keeps and refuses."""

import json
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from helpers import MODEL, serve

from scribnic import Note, NoteReview, Transcript, open_workflow
from scribnic.artifacts import StepOutput
from scribnic.backends.note_review import add_measurements, add_timings, fill
from scribnic.backends.openai_chat import OpenAIChat
from scribnic.config import (
    StepConfig,
    WorkflowConfig,
    load_workflow,
    validate_settings,
)
from scribnic.downloads import PreparedStep
from scribnic.storage import artifact_from_dict, artifact_to_dict, load_artifact

VISIT = "Paciente: tos desde ayer. Es alérgica a la penicilina."
DRAFT = "S: Tos {facts} desde ayer."
BETTER = "S: Tos desde ayer. Alergia a penicilina."
COUGH = "Tos desde ayer"
ALLERGY = "Alergia a la penicilina"
FACTS = json.dumps({"facts": [COUGH, ALLERGY]})
ONE_MISSING = '{"f1": "present", "f2": "absent"}'
NONE_MISSING = '{"f1": "present", "f2": "present"}'
PROMPTS = {
    "note.md": "Escribe la nota.",
    "facts.md": "Lista los hechos.",
    "check.md": "Nota: {note}\nHechos:\n{facts}",
    "correct.md": "Corrige: {note}\nFaltan:\n{facts}",
    "revise.md": "Revisa tu nota.",
}
CHECK = 'method = "check"\nfacts = "facts.md"\ncheck = "check.md"\n'
CORRECT = CHECK + 'correct = "correct.md"\n'
FACTS_FIRST = 'method = "facts_first"\nfacts = "facts.md"\n'
REVISE = 'method = "revise"\nrevise = "revise.md"\n'
SYSTEM = {"role": "system", "content": "Escribe la nota."}
USER = {"role": "user", "content": "TRANSCRIPCIÓN:\n" + VISIT}


def load_step(
    review: str | None, *, backend: str = "openai_chat", **prompts: str
) -> StepConfig:
    """Load a Bonsai 4B note step from a workflow file, as an author writes it.

    Args:
        review: Content of the step's review table, or None for no table.
        backend: Backend of the step.
        prompts: Prompt files to replace, by name without suffix.
    """
    text = (
        f'[steps.note]\nbackend = "{backend}"\ntemplate = "note.md"\n'
        'model = "Ternary-Bonsai-2-4B-PQ2_0"\nruntime = "llama_cpp_prism"\n'
    )
    if review is not None:
        text += "\n[steps.note.review]\n" + review
    files = PROMPTS | {f"{name}.md": prompt for name, prompt in prompts.items()}
    with tempfile.TemporaryDirectory() as directory:
        for name, prompt in files.items():
            (Path(directory) / name).write_text(prompt, encoding="utf-8")
        path = Path(directory) / "workflow.toml"
        path.write_text(text, encoding="utf-8")
        return load_workflow(path).steps[0]


@contextmanager
def scripted_server(*answers: str | int) -> Iterator[tuple[str, list[bytes]]]:
    """Answer each chat request with the next text, or fail with an HTTP status."""
    bodies: list[bytes] = []
    script = iter(answers)

    class Handler(BaseHTTPRequestHandler):
        """A llama-server that measures 10 tokens read and 5 written per request."""

        def log_message(self, *_: object) -> None:
            """Keep the test output quiet."""

        def do_POST(self) -> None:
            """Give the next answer of the script, or read ahead."""
            body = self.rfile.read(int(self.headers["Content-Length"]))
            bodies.append(body)
            status = 200
            if self.path == "/apply-template":
                content = {"prompt": render(json.loads(body))}
            elif self.path == "/completion":
                content = {}
            elif isinstance(answer := next(script), int):
                status, content = answer, {"error": {"message": f"echo {VISIT}"}}
            else:
                content = completion(answer, number=len(bodies))
            data = json.dumps(content).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with serve(Handler) as url:
        yield url, bodies


def render(body: dict) -> str:
    """Join the messages as a chat template does."""
    return "".join(f"<{item['role']}>{item['content']}" for item in body["messages"])


def connect(step: StepConfig, url: str, **settings: object) -> OpenAIChat:
    """Build the backend of a step for a server that is already running."""
    settings |= {"base_url": url, "check_models": False}
    runtime = replace(step.runtime, engine="external_endpoint", settings=settings)
    return OpenAIChat(replace(step, runtime=runtime), PreparedStep(Path("unused")))


def completion(text: str, *, number: int) -> dict[str, object]:
    """Build a chat completion; each request reads 10 tokens slower than the last."""
    message = {"role": "assistant", "content": text}
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": number},
        },
        "timings": {
            "prompt_n": 10,
            "prompt_ms": 100.0 * number,
            "prompt_per_token_ms": 10.0 * number,
            "prompt_per_second": 100.0 / number,
            "predicted_n": 5,
            "predicted_ms": 50.0,
            "predicted_per_second": 100.0,
        },
    }


def run(step: StepConfig, *answers: str | int) -> tuple[StepOutput, list[dict]]:
    """Write one note against a scripted server and return the requests it got."""
    with scripted_server(*answers) as (url, bodies):
        with closing(connect(step, url)) as backend:
            output = backend.run(Transcript.from_text(VISIT))
    return output, [json.loads(body) for body in bodies]


def names(output: StepOutput) -> list[str]:
    """Return the names of the passes in order."""
    return [record["name"] for record in output.metadata["passes"]]


class WithoutReviewTests(unittest.TestCase):
    """A step that declares no review must not notice that reviews exist."""

    def test_the_request_is_the_one_sent_before_reviews_existed(self) -> None:
        """Compare keys, order and values with a request recorded at fb638c3."""
        output, requests = run(load_step(None), DRAFT)
        expected = {
            "model": "ternary-bonsai-2-4b-pq2_0",
            "messages": [SYSTEM, USER],
            "max_tokens": 2048,
            "presence_penalty": 1.5,
            "seed": 42,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "repeat_last_n": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        self.assertEqual(
            [json.dumps(item) for item in requests], [json.dumps(expected)]
        )
        self.assertEqual(output.artifact, Note(DRAFT))

    def test_the_metadata_is_what_the_server_measured(self) -> None:
        """One request needs no sums and no list of passes."""
        metadata = run(load_step(None), DRAFT)[0].metadata
        self.assertNotIn("passes", metadata)
        self.assertEqual(metadata["timings"], completion("", number=1)["timings"])
        self.assertEqual(metadata["usage"]["total_tokens"], 15)
        self.assertEqual(metadata["model"], MODEL)


class MethodTests(unittest.TestCase):
    """The requests of each method and the note that results."""

    def test_facts_first_writes_the_note_in_the_same_conversation(self) -> None:
        """The second request continues the first, so the server reuses it."""
        output, (listing, writing) = run(load_step(FACTS_FIRST), FACTS, BETTER)
        self.assertEqual(
            listing["messages"],
            [{"role": "system", "content": "Lista los hechos."}, USER],
        )
        schema = listing["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["facts"]["maxItems"], 40)
        self.assertEqual(schema["required"], ["facts"])
        self.assertEqual(
            writing["messages"],
            [
                *listing["messages"],
                {"role": "assistant", "content": FACTS},
                {"role": "user", "content": "Escribe la nota."},
            ],
        )
        self.assertNotIn("response_format", writing)
        self.assertEqual(
            output.artifact,
            Note(BETTER, NoteReview("facts_first", facts=(COUGH, ALLERGY))),
        )
        self.assertEqual(names(output), ["facts", "note"])

    def test_check_adds_the_facts_that_the_draft_lacks(self) -> None:
        """The list never sees the draft, and each fact gets a closed answer."""
        output, requests = run(load_step(CORRECT), DRAFT, FACTS, ONE_MISSING, BETTER)
        draft, listing, check, correct = requests
        self.assertEqual(draft["messages"], [SYSTEM, USER])
        self.assertNotIn(DRAFT, json.dumps(listing, ensure_ascii=False))
        self.assertEqual(listing["messages"][1], USER)
        # "{facts}" inside the draft stays as the model wrote it.
        text = f"Nota: {DRAFT}\nHechos:\nf1: {COUGH}\nf2: {ALLERGY}"
        self.assertEqual(check["messages"], [{"role": "user", "content": text}])
        schema = check["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["required"], ["f1", "f2"])
        self.assertEqual(schema["properties"]["f2"]["enum"], ["present", "absent"])
        text = f"Corrige: {DRAFT}\nFaltan:\n- {ALLERGY}"
        self.assertEqual(correct["messages"], [{"role": "user", "content": text}])
        self.assertEqual(
            output.artifact,
            Note(BETTER, NoteReview("check", (COUGH, ALLERGY), (ALLERGY,), DRAFT)),
        )
        self.assertEqual(names(output), ["note", "facts", "check", "correct"])

    def test_json_answers_do_not_inherit_the_sampling_of_the_note(self) -> None:
        """A penalty on repeated words would turn "present" into "absent"."""
        step = load_step(CORRECT)
        profile = step.model.settings | {"repeat_penalty": 1.1}
        step = replace(step, model=replace(step.model, settings=profile))
        _, requests = run(step, DRAFT, FACTS, ONE_MISSING, BETTER)
        keys = ("temperature", "presence_penalty", "frequency_penalty")
        sampling = [
            tuple(item.get(key) for key in (*keys, "repeat_penalty"))
            for item in requests
        ]
        text, fixed = (0.7, 1.5, None, 1.1), (0, 0, 0, 1)
        self.assertEqual(sampling, [text, fixed, fixed, text])
        for item in requests:
            self.assertEqual(item["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(item["top_p"], 0.8)

    def test_check_asks_about_a_few_facts_at_a_time(self) -> None:
        """Each group has its own request, and their answers are put together."""
        step = load_step(CHECK + "facts_per_request = 1\n")
        answers = (DRAFT, FACTS, '{"f1": "present"}', '{"f1": "absent"}')
        with (
            scripted_server(*answers) as (url, bodies),
            closing(connect(step, url)) as backend,
        ):
            output = backend.run(Transcript.from_text(VISIT))
        self.assertEqual(output.artifact.review.missing, (ALLERGY,))
        last = json.loads(bodies[-1])["messages"][0]["content"]
        self.assertIn(f"f1: {ALLERGY}", last)
        self.assertNotIn(COUGH + "\n", last)
        names = [item["name"] for item in output.metadata["passes"]]
        self.assertEqual(names, ["note", "facts", "check", "check"])

    def test_a_step_without_a_review_describes_itself_as_before(self) -> None:
        """Tools compare saved configurations to know whether a workflow changed."""
        plain = WorkflowConfig("w", (load_step(None),))
        reviewed = WorkflowConfig("w", (load_step(CHECK),))
        self.assertNotIn("review", plain.to_dict()["steps"][0])
        self.assertEqual(reviewed.to_dict()["steps"][0]["review"]["method"], "check")

    def test_check_without_a_correct_prompt_only_reports(self) -> None:
        """The clinician decides what to do with the missing facts."""
        output, requests = run(load_step(CHECK), DRAFT, FACTS, ONE_MISSING)
        self.assertEqual(len(requests), 3)
        self.assertEqual(output.artifact.text, DRAFT)
        self.assertEqual(output.artifact.review.missing, (ALLERGY,))

    def test_a_complete_draft_is_not_rewritten(self) -> None:
        """Nothing missing means no more waiting."""
        output, requests = run(load_step(CORRECT), DRAFT, FACTS, NONE_MISSING)
        self.assertEqual(len(requests), 3)
        self.assertEqual(
            output.artifact,
            Note(DRAFT, NoteReview("check", (COUGH, ALLERGY), draft=DRAFT)),
        )

    def test_an_empty_list_of_facts_is_an_answer(self) -> None:
        """There is nothing to check, and facts_first still writes its note."""
        output, requests = run(load_step(CORRECT), DRAFT, '{"facts": [" "]}')
        self.assertEqual(len(requests), 2)
        self.assertEqual(output.artifact, Note(DRAFT, NoteReview("check", draft=DRAFT)))
        output, _ = run(load_step(FACTS_FIRST), '{"facts": []}', DRAFT)
        self.assertEqual(output.artifact, Note(DRAFT, NoteReview("facts_first")))

    def test_revise_continues_the_conversation_of_the_draft(self) -> None:
        """The model sees the transcript and its note again."""
        output, (draft, revise) = run(load_step(REVISE), DRAFT, BETTER)
        self.assertEqual(
            revise["messages"],
            [
                *draft["messages"],
                {"role": "assistant", "content": DRAFT},
                {"role": "user", "content": "Revisa tu nota."},
            ],
        )
        self.assertEqual(
            output.artifact, Note(BETTER, NoteReview("revise", draft=DRAFT))
        )
        self.assertEqual(names(output), ["note", "revise"])


class FailureTests(unittest.TestCase):
    """A review may fail, but it must not cost the note or hide an omission."""

    def test_an_invalid_answer_keeps_the_draft_and_says_why(self) -> None:
        """A fact without a clear answer is never taken as present."""
        many = json.dumps({"facts": ["a", "b", "c"]})
        limited = CORRECT + "max_facts = 2\n"
        for review, answers, expected in (
            (CORRECT, (FACTS, '{"f1": "present"}'), "1 of 2 facts"),
            (CORRECT, (FACTS, '{"f1": "present", "f2": "maybe"}'), "other than"),
            (CORRECT, (FACTS, '{"f1": "present", "f2": ["absent"]}'), "other than"),
            (CORRECT, (FACTS, ONE_MISSING[:-1] + ', "f3": "absent"}'), "1 unknown"),
            (CORRECT, (FACTS, "[]"), "not a JSON object"),
            (CORRECT, ("- Tos",), "not valid JSON"),
            (CORRECT, ('{"facts": [1]}',), "list of facts"),
            (limited, (many,), "max_facts is 2"),
        ):
            with (
                self.subTest(answers=answers),
                self.assertLogs("scribnic.backends.note_review", "WARNING") as logs,
            ):
                output, _ = run(load_step(review), DRAFT, *answers)
                self.assertEqual(output.artifact.text, DRAFT)
                self.assertEqual(output.artifact.review.draft, DRAFT)
                self.assertEqual(output.artifact.review.missing, ())
                self.assertIn(expected, output.artifact.review.error)
                self.assertNotIn("Tos", "".join(logs.output))

    def test_a_server_failure_keeps_the_draft_and_what_was_known(self) -> None:
        """The log and metadata do not quote the server, which may echo the visit."""
        for review, answers, passes, missing in (
            (REVISE, (500,), ["note", "revise"], ()),
            (CORRECT, (500,), ["note", "facts"], ()),
            (CORRECT, (FACTS, ONE_MISSING, 500), [], (ALLERGY,)),
        ):
            with (
                self.subTest(answers=answers),
                self.assertLogs("scribnic.backends.note_review", "WARNING") as logs,
            ):
                output, _ = run(load_step(review), DRAFT, *answers)
                self.assertEqual(output.artifact.text, DRAFT)
                self.assertIn("failed", output.artifact.review.error)
                self.assertEqual(output.artifact.review.missing, missing)
                passes = passes or ["note", "facts", "check", "correct"]
                self.assertEqual(names(output), passes)
                self.assertIsNone(output.metadata["passes"][-1]["usage"])
                self.assertNotIn("penicilina", "".join(logs.output))
                self.assertNotIn("penicilina", json.dumps(output.metadata))

    def test_without_a_draft_a_failure_is_a_failure(self) -> None:
        """There is no note to return."""
        for review, answers in (
            (FACTS_FIRST, (500,)),
            (FACTS_FIRST, ("no",)),
            (FACTS_FIRST, (FACTS, 500)),
            (CORRECT, (500,)),
        ):
            with self.subTest(answers=answers), self.assertRaises(ValueError):
                run(load_step(review), *answers)

    def test_a_server_that_died_in_the_review_is_started_again(self) -> None:
        """The run succeeds, so nobody else would replace the engine."""
        with scripted_server(DRAFT, 500, DRAFT, BETTER) as (url, _):
            step = load_step(REVISE)
            backend = connect(step, url)
            backend.step = step  # An owned llama-server, whose process has ended.
            with closing(backend), self.assertLogs(level="WARNING"):
                first = backend.run(Transcript.from_text(VISIT))
                self.assertIsNone(backend.client)
                second = backend.run(Transcript.from_text(VISIT))
        self.assertEqual(first.artifact.text, DRAFT)
        self.assertEqual(second.artifact.text, BETTER)


class MeasurementTests(unittest.TestCase):
    """The step reports the work of all its passes."""

    def test_passes_are_added_and_rates_computed_again(self) -> None:
        """Two passes read 10 tokens each, in 100 and 200 ms."""
        metadata = run(load_step(REVISE), DRAFT, BETTER)[0].metadata
        self.assertEqual(metadata["usage"]["prompt_tokens"], 20)
        self.assertEqual(metadata["usage"]["total_tokens"], 30)
        details = metadata["usage"]["prompt_tokens_details"]
        self.assertEqual(details["cached_tokens"], 3)
        timings = metadata["timings"]
        self.assertEqual(list(timings), list(completion("", number=1)["timings"]))
        self.assertEqual((timings["prompt_n"], timings["prompt_ms"]), (20, 300))
        self.assertAlmostEqual(timings["prompt_per_token_ms"], 15)
        self.assertAlmostEqual(timings["prompt_per_second"], 1000 / 15)
        self.assertAlmostEqual(timings["predicted_per_second"], 100)
        for record in metadata["passes"]:
            self.assertEqual(set(record), {"name", "seconds", "usage", "timings"})
            self.assertGreater(record["seconds"], 0)
            self.assertEqual(record["usage"]["total_tokens"], 15)

    def test_unknown_measurements_are_not_zero(self) -> None:
        """Some servers measure nothing, and a cached prompt has no speed."""
        self.assertIsNone(add_measurements([None, None]))
        self.assertEqual(add_measurements([{"a": None}, {"a": None}]), {"a": None})
        self.assertEqual(add_measurements([None, {"a": 1}]), {"a": 1})
        cached = {"prompt_n": 0, "prompt_ms": 0.0, "prompt_per_second": None}
        self.assertEqual(add_timings([cached, cached]), cached)


class ReadAheadTests(unittest.TestCase):
    """What is read during the visit is the beginning of the first request."""

    def test_the_first_request_decides_what_is_read(self) -> None:
        """Only facts_first starts with another prompt."""
        for review, instruction in (
            (FACTS_FIRST, "Lista los hechos."),
            (CHECK, "Escribe la nota."),
            (None, "Escribe la nota."),
        ):
            with (
                self.subTest(review=review),
                scripted_server(FACTS, FACTS, NONE_MISSING) as (url, bodies),
                closing(connect(load_step(review), url, read_ahead=True)) as backend,
            ):
                backend.start()
                backend.read_ahead(VISIT)
                backend._reader._thread.join(5)
                backend.run(Transcript.from_text(VISIT))
                rendering, reading, request = map(json.loads, bodies[:3])
                self.assertIn(instruction, reading["prompt"])
                self.assertTrue(reading["prompt"].endswith("alérgica a la"))
                self.assertTrue(render(request).startswith(reading["prompt"]))
                self.assertEqual(
                    rendering.get("response_format"), request.get("response_format")
                )


class ConfigurationTests(unittest.TestCase):
    """Mistakes are found when the workflow is loaded, not after a consultation."""

    def test_a_review_is_read_with_its_prompts(self) -> None:
        """Prompts are kept as text, like the note template."""
        step = load_step(CORRECT + "max_facts = 12\n")
        validate_settings(step)
        self.assertEqual(step.review.correct, PROMPTS["correct.md"])
        self.assertEqual(step.review.max_facts, 12)
        self.assertEqual(load_step(CHECK).review.max_facts, 40)
        self.assertIsNone(load_step(None).review)

    def test_mistakes_name_what_to_change(self) -> None:
        """Each table below has one mistake."""
        for review, expected in (
            ('method = "guess"\n', "Accepted: facts_first, check, revise"),
            ("max_facts = 3\n", "has method None"),
            (CHECK + "typo = 1\n", "Unknown key.* typo"),
            ('method = "check"\nfacts = "facts.md"\n', "needs 'check'"),
            ('method = "check"\ncheck = "check.md"\n', "needs 'facts'"),
            ('method = "facts_first"\n', "needs 'facts'"),
            ('method = "revise"\n', "needs 'revise'"),
            (FACTS_FIRST + 'check = "check.md"\n', "Unknown key.* check"),
            (REVISE + "max_facts = 3\n", "Unknown key.* max_facts"),
            (CHECK + "max_facts = 0\n", "max_facts must be positive"),
            (CHECK + "max_facts = true\n", "max_facts must be an integer"),
            (CHECK.replace("check.md", "none.md"), "Unknown notes preset"),
        ):
            with (
                self.subTest(review=review),
                self.assertRaisesRegex(ValueError, expected),
            ):
                load_step(review)

    def test_prompts_need_the_note_and_the_facts(self) -> None:
        """Without them the model would answer about nothing."""
        for name in ("check", "correct"):
            for prompt, missing in (("{note}", "{facts}"), ("{facts}", "{note}")):
                with (
                    self.subTest(name=name, missing=missing),
                    self.assertRaisesRegex(ValueError, f"'{name}'.*{missing}"),
                ):
                    load_step(CORRECT, **{name: prompt})
        with self.assertRaisesRegex(ValueError, "empty"):
            load_step(REVISE, revise=" \n")

    def test_other_backends_cannot_review(self) -> None:
        """Checked for files and for configurations built in Python."""
        speech = load_workflow("whisper_bonsai").steps[0]
        with self.assertRaisesRegex(ValueError, "openai_chat"):
            validate_settings(replace(speech, review=load_step(REVISE).review))
        with self.assertRaisesRegex(ValueError, "openai_chat"):
            load_step(REVISE, backend="moss_audio")

    def test_fields_are_filled_in_one_pass(self) -> None:
        """Text that looks like a field stays text; other braces are untouched."""
        filled = fill("{note}|{facts}|{x}|{note}", note="{facts}", facts="{note}")
        self.assertEqual(filled, "{facts}|{note}|{x}|{facts}")


class StorageTests(unittest.TestCase):
    """Reviews are saved with the note, and older notes still load."""

    def test_a_review_survives_json(self) -> None:
        """Lists become tuples again."""
        review = NoteReview("check", (COUGH, ALLERGY), (ALLERGY,), DRAFT, "why")
        for note in (Note(BETTER, review), Note(BETTER)):
            data = json.loads(json.dumps(artifact_to_dict(note)))
            self.assertEqual(artifact_from_dict(data), note)
        self.assertEqual(
            artifact_to_dict(Note(BETTER, review))["review"],
            {
                "method": "check",
                "facts": (COUGH, ALLERGY),
                "missing": (ALLERGY,),
                "draft": DRAFT,
                "error": "why",
            },
        )

    def test_a_note_saved_before_reviews_loads(self) -> None:
        """Those files have no review key."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "note.json"
            path.write_text('{"schema_version": 1, "kind": "note", "text": "S: Tos."}')
            self.assertEqual(load_artifact(path), Note("S: Tos."))

    def test_a_run_saves_the_review_and_shows_the_final_note(self) -> None:
        """note.txt holds the note alone; the prompts are in the configuration."""
        with (
            scripted_server(DRAFT, FACTS, ONE_MISSING, BETTER) as (url, _),
            tempfile.TemporaryDirectory() as directory,
        ):
            step = load_step(CORRECT)
            settings = {"base_url": url, "check_models": False}
            runtime = replace(
                step.runtime, engine="external_endpoint", settings=settings
            )
            config = replace(
                load_workflow("bonsai_note"), steps=(replace(step, runtime=runtime),)
            )
            output = Path(directory) / "run"
            with open_workflow(config) as session:
                result = session.run(Transcript.from_text(VISIT), output_dir=output)
            self.assertEqual(load_artifact(output / "note.json"), result.note)
            self.assertEqual((output / "note.txt").read_text("utf-8"), BETTER + "\n")
            saved = json.loads((output / "run.json").read_text("utf-8"))
        self.assertEqual(result.note.review.missing, (ALLERGY,))
        self.assertEqual(
            saved["configuration"]["steps"][0]["review"]["check"], PROMPTS["check.md"]
        )
        self.assertEqual(len(saved["steps"][0]["metadata"]["passes"]), 4)


if __name__ == "__main__":
    unittest.main()
