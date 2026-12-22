"""Tell spoken words from the labels speech engines write for other sounds.

Whisper answers music, noise, and silence with text such as `[Música]`. Two rules
follow, with different costs when they are wrong:

- Removing text from a transcript could lose clinical content, so only a short
  list of labels with no clinical meaning is removed. `[inaudible]`, `(tos)`, or
  `(llanto)` stay.
- Deciding that a recording has no words loses nothing, because the transcript is
  kept. There any short bracketed text counts as a label, listed or not.
"""

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TypeVar

from .artifacts import SpeakerSegment, TextSegment

Segment = TypeVar("Segment", TextSegment, SpeakerSegment)

# Longer bracketed passages are text that somebody wrote, not a sound label.
_BRACKETED = re.compile(r"\[[^\[\]]{1,60}\]|\([^()]{1,60}\)")
_WORD = re.compile(r"\w")
_REMOVED = "\0"
_REMOVABLE_LABELS = frozenset(
    {
        "aplausos",
        "applause",
        "blank audio",
        "music",
        "music playing",
        "música",
        "música de fondo",
        "música suave",
        "silence",
        "silencio",
    }
)


def contains_words(text: str) -> bool:
    """Return whether any word remains outside short bracketed sound labels."""
    return _WORD.search(_BRACKETED.sub(" ", text)) is not None


def remove_sound_labels(segments: Sequence[Segment]) -> list[Segment]:
    """Remove the listed labels, and the segments they leave without words.

    Args:
        segments: Consecutive transcript segments. They may be single words, so a
            label such as `[Música de fondo]` can span several of them.

    Returns:
        New segments with their original times; all other text is unchanged.
    """
    text = " ".join(segment.text for segment in segments)
    masked = _BRACKETED.sub(_mask_label, text)
    kept = []
    offset = 0
    for segment in segments:
        remaining = masked[offset : offset + len(segment.text)]
        offset += len(segment.text) + 1
        if _REMOVED not in remaining:
            kept.append(segment)
            continue
        remaining = " ".join(remaining.replace(_REMOVED, " ").split())
        if _WORD.search(remaining):
            kept.append(replace(segment, text=remaining))
    return kept


def _mask_label(match: re.Match[str]) -> str:
    """Blank out a removable label without moving the text around it."""
    label = match[0][1:-1].casefold().replace("_", " ")
    if " ".join(label.split()) in _REMOVABLE_LABELS:
        return _REMOVED * len(match[0])
    return match[0]
