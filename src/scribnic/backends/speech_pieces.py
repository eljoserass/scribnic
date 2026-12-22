"""Consecutive pieces of a recording, cut at pauses, for whole-file recognizers.

The most accurate recognizers take a complete recording, which costs more memory the
longer it is and gives no text until the end. Here the recording is cut where nobody
speaks, each piece is recognized once, and the texts are joined. Pieces do not
overlap, so there is nothing to reconcile and published text never changes.
"""

import json
import math
from array import array
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ..audio_stream import BYTES_PER_SECOND, SAMPLE_RATE, SnapshotCallback
from .transcription_formats import parse_words

LEVEL_SECONDS = 0.1
LEVEL_BYTES = int(LEVEL_SECONDS * SAMPLE_RATE) * 2
PAUSE_LEVELS = 4  # 400 ms: longer than the closure of a consonant inside a word.
PAUSE_RATIO = 0.1  # A pause is at least 20 dB below the speech of its piece.
FALLBACK_LEVELS = 2  # Without a pause, cut in the quietest 200 ms.


@dataclass(frozen=True, kw_only=True)
class PieceSettings:
    """Shortest and longest piece in seconds; only the last one may be shorter."""

    min_piece_seconds: float = 4
    max_piece_seconds: float = 10

    def __post_init__(self) -> None:
        """Reject limits that leave no room to look for a pause."""
        values = (self.min_piece_seconds, self.max_piece_seconds)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("Speech piece limits must be finite numbers.")
        if not 1 <= self.min_piece_seconds <= self.max_piece_seconds - 1:
            raise ValueError("Require 1 <= min_piece_seconds <= max_piece_seconds - 1.")

    @classmethod
    def read(cls, settings: dict[str, object]) -> "PieceSettings":
        """Take the limits that a model's settings give, and defaults for the rest."""
        names = ("min_piece_seconds", "max_piece_seconds")
        return cls(**{name: settings[name] for name in names if name in settings})


def _level(pcm: bytes) -> float:
    """Return the root mean square amplitude of one block of PCM16."""
    samples = array("h", pcm)
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


def _pause_cut(levels: list[float]) -> int | None:
    """Return the middle of a pause that ends the audio so far, if there is one.

    The level of speech is the 80th percentile, so a cough or a knock does not make
    the speech around it look like a pause.
    """
    speech = sorted(levels)[int(len(levels) * 0.8)]
    if max(levels[-PAUSE_LEVELS:]) >= speech * PAUSE_RATIO:
        return None
    return len(levels) - PAUSE_LEVELS // 2


def _quietest_cut(levels: list[float], *, first: int) -> int:
    """Return the middle of the quietest moment from index `first` onwards."""
    start = min(
        range(first, len(levels) - FALLBACK_LEVELS + 1),
        key=lambda index: sum(levels[index : index + FALLBACK_LEVELS]),
    )
    return start + FALLBACK_LEVELS // 2


def cut_at_pauses(chunks: Iterable[bytes], settings: PieceSettings) -> Iterator[bytes]:
    """Yield consecutive pieces that together are exactly the incoming PCM.

    A piece ends at the first pause after `min_piece_seconds`. If nobody pauses, it
    ends at the quietest moment before `max_piece_seconds`, which may fall inside a
    word. At most one piece is held in memory.
    """
    minimum = round(settings.min_piece_seconds / LEVEL_SECONDS)
    maximum = round(settings.max_piece_seconds / LEVEL_SECONDS)
    buffer = bytearray()
    levels: list[float] = []
    for chunk in chunks:
        buffer.extend(chunk)
        while len(buffer) >= (len(levels) + 1) * LEVEL_BYTES:
            start = len(levels) * LEVEL_BYTES
            levels.append(_level(bytes(buffer[start : start + LEVEL_BYTES])))
            if len(levels) < minimum + PAUSE_LEVELS:
                continue
            cut = _pause_cut(levels)
            if cut is None and len(levels) >= maximum:
                cut = _quietest_cut(levels, first=minimum)
            if cut is not None:
                yield bytes(buffer[: cut * LEVEL_BYTES])
                del buffer[: cut * LEVEL_BYTES]
                del levels[:cut]
    if buffer:
        yield bytes(buffer)


def transcribe_pieces(
    chunks: Iterable[bytes],
    *,
    request: Callable[[bytes], dict],
    settings: PieceSettings,
    sentence_gap_seconds: float,
    event_path: Path,
    on_update: SnapshotCallback | None = None,
) -> dict:
    """Recognize each piece as soon as it is complete and join their words.

    Args:
        chunks: Mono PCM16 at 16 kHz. The caller owns capture and pacing, and waits
            while a piece is being recognized.
        request: Recognizes the PCM of one piece and returns `text` and `words`.
        settings: Limits of a piece.
        sentence_gap_seconds: Pause that starts a new line, as in the final transcript.
        event_path: JSONL file that receives the native response of every piece.
        on_update: Receives the whole text after each piece, all of it settled.

    Returns:
        The text and the words, with times relative to the whole recording.
    """
    words: list[dict] = []
    text = ""
    start = 0.0
    count = 0
    event_path.parent.mkdir(parents=True, exist_ok=True)
    with event_path.open("w", encoding="utf-8") as log:
        for pcm in cut_at_pauses(chunks, settings):
            payload = request(pcm)
            duration = len(pcm) / BYTES_PER_SECOND
            event = {
                "start_seconds": start,
                "audio_seconds": duration,
                "response": payload,
            }
            log.write(json.dumps(event, ensure_ascii=False) + "\n")
            log.flush()
            words.extend(_shifted(payload, seconds=start))
            text = " ".join(filter(None, (text, (payload.get("text") or "").strip())))
            start += duration
            count += 1
            if on_update is not None:
                snapshot = parse_words(
                    {"words": words},
                    diarized=False,
                    sentence_gap_seconds=sentence_gap_seconds,
                ).text
                on_update(snapshot, settled=len(snapshot))
    return {
        "text": text,
        "words": words,
        "pieces": {
            "min_piece_seconds": settings.min_piece_seconds,
            "max_piece_seconds": settings.max_piece_seconds,
            "requests": count,
            "native_pieces_path": str(event_path),
        },
    }


def _shifted(payload: dict, *, seconds: float) -> list[dict]:
    """Move the word times of one piece to their place in the recording."""
    words = payload.get("words") or []
    if (payload.get("text") or "").strip() and not words:
        raise ValueError("Speech returned text without requested word timestamps.")
    try:
        return [
            word | {"start": word["start"] + seconds, "end": word["end"] + seconds}
            for word in words
        ]
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid speech word transcription.") from error
