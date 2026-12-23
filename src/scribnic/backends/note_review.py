"""Write a note in one or several requests to the same model.

Small models leave facts out of a note and do not notice when asked whether something
is missing. A review makes the model list the facts of the conversation, or look at
its note again. This module decides what is asked and in which order; the backend that
owns the connection sends each request.
"""

import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from time import perf_counter

from ..artifacts import Note, NoteReview
from ..config import ReviewConfig, StepConfig
from ..notes import note_instruction

_log = logging.getLogger(__name__)
_FIELD = re.compile(r"\{(note|facts)\}")

Message = dict[str, str]
Measurements = dict[str, object]


@dataclass(frozen=True)
class ModelRequest:
    """One request to the note model.

    `name` identifies the pass in the metadata and `writes` names the answer in error
    messages. `schema` is the JSON schema the answer must follow, or None for text.
    """

    name: str
    messages: tuple[Message, ...]
    writes: str = "note"
    schema: dict[str, object] | None = None


@dataclass(frozen=True)
class Answer:
    """The complete text the model wrote and what the server measured."""

    text: str
    model: str
    usage: Measurements | None = None
    timings: Measurements | None = None


class NotePasses:
    """Send the requests of one note and keep what each of them measured."""

    def __init__(self, send: Callable[[ModelRequest], Answer]) -> None:
        """Start without passes.

        Args:
            send: Send one request and return its complete answer. It raises
                ValueError if there is none.
        """
        self._send = send
        self.model: str | None = None
        self.records: list[dict[str, object]] = []

    def ask(self, request: ModelRequest) -> str:
        """Return the model's answer, recording the pass even if it fails."""
        started = perf_counter()
        answer = None
        try:
            answer = self._send(request)
        finally:
            self.records.append(
                {
                    "name": request.name,
                    "seconds": perf_counter() - started,
                    "usage": answer.usage if answer else None,
                    "timings": answer.timings if answer else None,
                }
            )
        self.model = answer.model
        return answer.text

    def usage(self) -> Measurements | None:
        """Return the tokens of all passes together."""
        return add_measurements([record["usage"] for record in self.records])

    def timings(self) -> Measurements | None:
        """Return llama-server's timings of all passes together."""
        return add_timings([record["timings"] for record in self.records])


def add_measurements(items: Sequence[Measurements | None]) -> Measurements | None:
    """Add equal keys, also in nested tables. Unknown values do not count.

    Returns:
        The sums, or None if nothing was measured. One measurement alone is returned
        as it is.
    """
    known = [item for item in items if item is not None]
    if len(known) < 2:
        return known[0] if known else None
    total: Measurements = {}
    for key in dict.fromkeys(key for item in known for key in item):
        values = [item[key] for item in known if item.get(key) is not None]
        if not values:
            total[key] = None
        elif isinstance(values[0], dict):
            total[key] = add_measurements(values)
        else:
            total[key] = sum(values)
    return total


def add_timings(items: Sequence[Measurements | None]) -> Measurements | None:
    """Add llama-server timings, computing the rates again from the sums."""
    total = add_measurements(items)
    if total is None or sum(item is not None for item in items) < 2:
        return total
    for stage in ("prompt", "predicted"):
        tokens = total.get(f"{stage}_n")
        milliseconds = total.get(f"{stage}_ms")
        measured = bool(tokens and milliseconds)
        rates = {
            f"{stage}_per_token_ms": milliseconds / tokens if measured else None,
            f"{stage}_per_second": 1000 * tokens / milliseconds if measured else None,
        }
        total.update({key: rate for key, rate in rates.items() if key in total})
    return total


def first_request(step: StepConfig, conversation: str) -> ModelRequest:
    """Build the request that opens a note step, the one worth reading ahead."""
    if step.review is not None and step.review.method == "facts_first":
        return _facts_request(step, conversation)
    return ModelRequest("note", _about(conversation, note_instruction(step)))


def write_note(step: StepConfig, conversation: str, passes: NotePasses) -> Note:
    """Write the note of a conversation with the review its step declares.

    Args:
        step: A validated note step.
        conversation: The transcript as the model reads it.
        passes: Sends the requests and keeps their measurements.

    Returns:
        The note. If a review fails when a draft exists, the note is that draft and
        `review.error` says why.

    Raises:
        ValueError: If there is no note at all.
    """
    opening = first_request(step, conversation)
    if step.review is None:
        return Note(passes.ask(opening))
    if step.review.method == "facts_first":
        return _write_from_facts(step, opening, passes)
    draft = passes.ask(opening)
    if step.review.method == "revise":
        return _revise(step, opening, draft, passes)
    return _check(step, conversation, draft, passes)


def _write_from_facts(
    step: StepConfig, opening: ModelRequest, passes: NotePasses
) -> Note:
    """List the facts, then write the note in the same conversation."""
    answer = passes.ask(opening)
    facts = read_facts(answer, max_facts=step.review.max_facts)
    messages = _continue(opening, answer, note_instruction(step))
    text = passes.ask(ModelRequest("note", messages))
    return Note(text, NoteReview("facts_first", facts=facts))


def _revise(
    step: StepConfig, opening: ModelRequest, draft: str, passes: NotePasses
) -> Note:
    """Ask for a better note in the conversation that wrote the draft."""
    review = NoteReview("revise", draft=draft)
    messages = _continue(opening, draft, step.review.revise)
    try:
        text = passes.ask(ModelRequest("revise", messages, writes="revised note"))
    except ValueError as error:
        return _keep_draft(review, error)
    return Note(text, review)


def _check(step: StepConfig, conversation: str, draft: str, passes: NotePasses) -> Note:
    """Look for each fact of the conversation in the draft and add the missing ones.

    The facts are listed without showing the draft, so that its omissions do not
    become omissions of the list.
    """
    prompts = step.review
    review = NoteReview("check", draft=draft)
    text = draft
    try:
        listed = passes.ask(_facts_request(step, conversation))
        facts = read_facts(listed, max_facts=prompts.max_facts)
        review = replace(review, facts=facts)
        missing = _find_missing(prompts, draft, facts, passes)
        review = replace(review, missing=missing)
        if review.missing and prompts.correct is not None:
            lines = "\n".join(f"- {fact}" for fact in review.missing)
            messages = (_user(fill(prompts.correct, note=draft, facts=lines)),)
            text = passes.ask(ModelRequest("correct", messages, writes="revised note"))
    except ValueError as error:
        return _keep_draft(review, error)
    return Note(text, review)


def _find_missing(
    prompts: ReviewConfig, draft: str, facts: tuple[str, ...], passes: NotePasses
) -> tuple[str, ...]:
    """Ask about a few facts at a time and return those absent from the draft.

    Raises:
        ValueError: If any answer is invalid. The facts already found are dropped, so
            that a partial check does not pass for a complete one.
    """
    missing: list[str] = []
    for start in range(0, len(facts), prompts.facts_per_request):
        batch = facts[start : start + prompts.facts_per_request]
        answer = passes.ask(_check_request(prompts.check, draft, batch))
        missing += read_missing(answer, batch)
    return tuple(missing)


def _keep_draft(review: NoteReview, error: ValueError) -> Note:
    """Return the draft as the note. The log does not quote the error."""
    _log.warning(
        "The %s review of the note failed (%s). The draft was kept.",
        review.method,
        type(error).__name__,
    )
    return Note(review.draft, replace(review, error=str(error)))


def _facts_request(step: StepConfig, conversation: str) -> ModelRequest:
    """Ask for the facts of the conversation."""
    schema = _object(
        {
            "facts": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": step.review.max_facts,
            }
        }
    )
    messages = _about(conversation, step.review.facts)
    return ModelRequest("facts", messages, writes="list of facts", schema=schema)


def _check_request(prompt: str, draft: str, facts: tuple[str, ...]) -> ModelRequest:
    """Ask whether the draft states each fact, with only two possible answers."""
    lines = "\n".join(f"{key}: {fact}" for key, fact in _numbered(facts).items())
    label = {"type": "string", "enum": ["present", "absent"]}
    return ModelRequest(
        "check",
        (_user(fill(prompt, note=draft, facts=lines)),),
        writes="check of the facts",
        schema=_object(dict.fromkeys(_numbered(facts), label)),
    )


def read_facts(answer: str, *, max_facts: int) -> tuple[str, ...]:
    """Return the listed facts, one line each and without blank ones.

    Raises:
        ValueError: If the answer does not follow the schema of the request.
    """
    data = _read_object(answer, "list of facts")
    facts = data.get("facts")
    if (
        set(data) != {"facts"}
        or not isinstance(facts, list)
        or not all(isinstance(fact, str) for fact in facts)
    ):
        raise ValueError('The list of facts is not {"facts": [text, ...]}.')
    if len(facts) > max_facts:
        raise ValueError(
            f"The model listed {len(facts)} facts and max_facts is {max_facts}."
        )
    lines = (" ".join(fact.split()) for fact in facts)
    return tuple(line for line in lines if line)


def read_missing(answer: str, facts: tuple[str, ...]) -> tuple[str, ...]:
    """Return the facts answered as absent from the draft.

    Raises:
        ValueError: If a fact has no answer or one that is not "present" or "absent".
            Guessing "present" would hide an omission.
    """
    labels = _read_object(answer, "check of the facts")
    numbered = _numbered(facts)
    if set(labels) != set(numbered):
        raise ValueError(
            f"The check of the facts answered {len(set(labels) & set(numbered))} of "
            f"{len(numbered)} facts and {len(set(labels) - set(numbered))} unknown ones."
        )
    if not all(label in ("present", "absent") for label in labels.values()):
        raise ValueError(
            "The check of the facts has answers other than present and absent."
        )
    return tuple(fact for key, fact in numbered.items() if labels[key] == "absent")


def fill(prompt: str, *, note: str, facts: str) -> str:
    """Put the note and the facts in a prompt.

    Both go in at once, so a note that contains "{facts}" keeps it as text.
    """
    values = {"note": note, "facts": facts}
    return _FIELD.sub(lambda field: values[field[1]], prompt)


def _numbered(facts: tuple[str, ...]) -> dict[str, str]:
    """Give each fact the short name used in the check: f1, f2, ..."""
    return {f"f{number}": fact for number, fact in enumerate(facts, start=1)}


def _read_object(answer: str, writes: str) -> dict[str, object]:
    """Parse a JSON object without quoting its content in the error."""
    try:
        data = json.loads(answer)
    except json.JSONDecodeError as error:
        raise ValueError(f"The {writes} is not valid JSON.") from error
    if not isinstance(data, dict):
        raise ValueError(f"The {writes} is not a JSON object.")
    return data


def _object(properties: dict[str, object]) -> dict[str, object]:
    """Return the schema of an object that has exactly these properties."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _about(conversation: str, instruction: str) -> tuple[Message, ...]:
    """Give the model an instruction and the transcript it is about."""
    return (
        {"role": "system", "content": instruction},
        _user("TRANSCRIPCIÓN:\n" + conversation),
    )


def _continue(
    request: ModelRequest, answer: str, instruction: str
) -> tuple[Message, ...]:
    """Continue a conversation, so that the server reuses what it has read."""
    return (
        *request.messages,
        {"role": "assistant", "content": answer},
        _user(instruction),
    )


def _user(content: str) -> Message:
    """Return a user message."""
    return {"role": "user", "content": content}
