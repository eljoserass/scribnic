"""Draw a live recording in the terminal; own no device and no inference state."""

from collections import deque
from time import monotonic
from typing import Protocol

from rich.console import Console, ConsoleOptions, RenderResult
from rich.spinner import Spinner
from rich.text import Text

from .audio_stream import TranscriptUpdate
from .reporting import timestamp

MARGIN = 2
MAX_TEXT_WIDTH = 88  # Longer lines are harder to follow at a glance.
MAX_TEXT_LINES = 8
FIXED_LINES = 8  # Every line of the screen that is not transcript.
METER = "▁▂▃▄▅▆▇█"
METER_CELLS = 12
METER_SECONDS = 0.1

BACKLOG_SECONDS = 5.0
SILENCE_SECONDS = 4.0
SILENT_LEVEL = 0.15  # About -51 dBFS; speech near a microphone is well above.


class RecordingSource(Protocol):
    """What the screen reads from a microphone while it captures."""

    name: str
    level: float

    @property
    def captured_seconds(self) -> float:
        """Seconds of audio captured so far."""
        ...

    @property
    def queued_seconds(self) -> float:
        """Seconds of audio that recognition has not read."""
        ...


class RecordingScreen:
    """A Rich renderable redrawn several times per second from its source.

    The transcript and the finishing flag are replaced by other threads; each
    frame reads them once. Wrapping is recomputed only for new text or width, so
    a long visit costs no more per frame than a short one.
    """

    def __init__(self, source: RecordingSource) -> None:
        """Observe an open source, which must outlive the screen."""
        self.source = source
        self.finishing = False
        self._update: TranscriptUpdate | None = None
        self._wrapped: tuple[TranscriptUpdate, int, list[Text]] | None = None
        self._levels = deque([0.0] * METER_CELLS, maxlen=METER_CELLS)
        self._last_level = 0.0
        self._heard = False
        self._spinner = Spinner("dots", style="cyan")

    def update(self, update: TranscriptUpdate) -> None:
        """Replace the transcript shown with a newer snapshot."""
        self._update = update

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        """Lay out status, transcript, notice and keys within the terminal size."""
        width = min(max(options.max_width - 2 * MARGIN, 10), MAX_TEXT_WIDTH)
        rows = max(1, min(MAX_TEXT_LINES, console.size.height - FIXED_LINES))
        lines = self._transcript(console, width)[-rows:]
        lines += [Text()] * (rows - len(lines))
        blank = Text()
        screen = [blank, self._status(), blank, *lines, blank, self._notice(width)]
        for line in [*screen, blank, self._keys()]:
            line = line.copy()
            line.truncate(width, overflow="ellipsis")
            line.pad_left(MARGIN)
            yield line

    def _status(self) -> Text:
        """Show the state, captured time, recent loudness and device in one line."""
        elapsed = timestamp(self.source.captured_seconds)
        if self.finishing:
            return Text.assemble(
                ("■ Recorded", "bold"), f"  {elapsed}  ", (self.source.name, "dim")
            )
        self._sample_level()
        meter = "".join(
            METER[min(len(METER) - 1, int(level * len(METER)))]
            for level in self._levels
        )
        return Text.assemble(
            ("●", "bold red"),
            (" Recording", "bold"),
            f"  {elapsed}  ",
            (meter, "green"),
            "  ",
            (self.source.name, "dim"),
        )

    def _sample_level(self) -> None:
        """Move the meter at a steady pace, however often frames are drawn."""
        now = monotonic()
        if now - self._last_level < METER_SECONDS:
            return
        self._last_level = now
        level = self.source.level
        self._levels.append(level)
        self._heard = self._heard or level >= SILENT_LEVEL

    def _transcript(self, console: Console, width: int) -> list[Text]:
        """Wrap the current text, dimming the end that may still be revised."""
        update = self._update
        if update is None or not update.text:
            return [Text("Listening…", style="dim")]
        if self._wrapped is None or self._wrapped[:2] != (update, width):
            text = Text(update.text)
            if update.settled is not None:
                text.stylize("dim", update.settled)
            self._wrapped = (update, width, list(text.wrap(console, width)))
        return self._wrapped[2]

    def _notice(self, width: int) -> Text:
        """Report the remaining work, a backlog, or a silent microphone, if any."""
        captured, update = self.source.captured_seconds, self._update
        if self.finishing:
            message = " Processing the recording"
            if update is not None:
                message = (
                    f" Transcribing the last {captured - update.audio_seconds:.0f} s"
                )
            return Text.assemble(self._spinner.render(monotonic()), message)
        backlog = self.source.queued_seconds
        if backlog > BACKLOG_SECONDS:
            return Text(
                f"{backlog:.0f} s of audio waiting to be transcribed", style="yellow"
            )
        if not self._heard and captured > SILENCE_SECONDS:
            message = "No sound yet. Is the microphone muted?"
            others = " See others: scribnic devices"
            if len(message + others) <= width:
                message += others
            return Text(message, style="yellow")
        return Text()

    def _keys(self) -> Text:
        """List the keys that work in the current state."""
        cancel = [("Ctrl+C", "bold"), (" cancel", "dim")]
        if self.finishing:
            return Text.assemble(*cancel)
        return Text.assemble(
            ("Enter", "bold"), (" finish", "dim"), (" · ", "dim"), *cancel
        )
