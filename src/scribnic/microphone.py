"""Live microphone capture as bounded, frame-aligned mono PCM16 at 16 kHz.

miniaudio reaches the operating system's audio service and converts the device's
own rate and channels. Its wheels need no system package, and it is imported only
when a device is listed or opened, so importing Scribnic never touches audio.
"""

import logging
import math
import threading
from array import array
from collections import deque
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from time import monotonic
from types import ModuleType
from typing import Protocol

from .audio import BYTES_PER_SECOND, SAMPLE_RATE

# Audio waiting for the consumer: 30 minutes are 57.6 MB. Reaching the bound means
# recognition is far slower than speech, and it is reported rather than dropped.
MAX_QUEUED_MINUTES = 30
MAX_QUEUED_BYTES = MAX_QUEUED_MINUTES * 60 * BYTES_PER_SECOND

PERIOD_MILLISECONDS = 100
# Sound already spoken is still inside the device when stop() is called.
TAIL_BYTES = 2 * BYTES_PER_SECOND * PERIOD_MILLISECONDS // 1000
TAIL_TIMEOUT_SECONDS = 0.5
OPEN_TIMEOUT_SECONDS = 5.0
STALL_SECONDS = 5.0
# Short waits keep Ctrl+C responsive on Windows, where a lock wait ignores it.
WAIT_SECONDS = 0.2
QUIETEST_DECIBELS = -60.0

_BACKENDS = ("WASAPI", "DSOUND", "WINMM", "COREAUDIO", "PULSEAUDIO", "ALSA")
_ALSA_NULL_DEVICE = "Discard all samples"
_INSTALL_HINT = (
    "On Linux it needs PipeWire, PulseAudio, or ALSA (package libasound2, "
    "or libasound2t64 on recent Debian and Ubuntu)."
)


class MicrophoneError(RuntimeError):
    """The input device is missing, failed, or delivered more than can be queued."""


class SilentRecordingError(MicrophoneError):
    """The device recorded nothing but silence, as a muted microphone does."""


@dataclass(frozen=True)
class InputDevice:
    """One selectable input; `index` is its position in the current device list."""

    index: int
    name: str
    default: bool = False


class _OpenDevice(Protocol):
    """A capturing device that delivers audio until it is closed."""

    def close(self) -> None:
        """Stop capture and release the device; repeated calls do nothing."""
        ...


def _miniaudio() -> ModuleType:
    """Import the capture library, explaining how to repair an incomplete install."""
    try:
        import miniaudio
    except ImportError as error:
        raise MicrophoneError(
            f"Recording needs the miniaudio package, which did not load: {error}. "
            "Reinstall Scribnic with its dependencies."
        ) from error
    return miniaudio


def _backends(library: ModuleType) -> list:
    """Select real audio services; miniaudio's fallback would record pure silence."""
    return [getattr(library.Backend, name) for name in _BACKENDS]


def _find_devices() -> list[tuple[InputDevice, object]]:
    """List input devices with the native identifier that opens each one.

    PulseAudio also offers a "monitor" of every output, which records what the
    machine plays. Those are left out, even when one is the system default, as on
    a box without its microphone plugged in.
    """
    library = _miniaudio()
    ffi, lib = library.ffi, library.lib
    try:
        devices = library.Devices(_backends(library))
        captures = devices.get_captures()
    except library.MiniaudioError as error:
        raise MicrophoneError(
            f"No audio service is available. {_INSTALL_HINT}"
        ) from error
    # The Python wrapper omits which device is the default one.
    infos, count = ffi.new("ma_device_info**"), ffi.new("ma_uint32*")
    lib.ma_context_get_devices(devices._context, ffi.NULL, ffi.NULL, infos, count)
    defaults = {
        bytes(ffi.buffer(ffi.addressof(infos[0][position].id)))
        for position in range(count[0])
        if infos[0][position].isDefault
    }

    def is_monitor(identifier: object) -> bool:
        """Read PulseAudio's own name; the one for people is translated."""
        if devices.backend != "PulseAudio":
            return False
        return ffi.string(ffi.cast("char *", identifier)).endswith(b".monitor")

    usable = [
        capture
        for capture in captures
        if not capture["name"].startswith(_ALSA_NULL_DEVICE)
        and not is_monitor(capture["id"])
    ]
    return [
        (
            InputDevice(index, item["name"], bytes(ffi.buffer(item["id"])) in defaults),
            item["id"],
        )
        for index, item in enumerate(usable)
    ]


def _open_device(
    identifier: object | None,
    *,
    receive: Callable[[array], None],
    stopped: Callable[[], None],
) -> _OpenDevice:
    """Start capture on a device, or on the system default when it is None.

    Args:
        identifier: Native identifier from `_find_devices`.
        receive: Called on the audio thread with each block of int16 samples.
        stopped: Called when the device stops, including when Scribnic closes it.

    Returns:
        The capturing device, owned by the caller.
    """
    library = _miniaudio()

    def forward() -> Generator[None, array, None]:
        """Hand every captured block to the receiver for the device's lifetime."""
        while True:
            receive((yield))

    callback = forward()
    next(callback)
    device = library.CaptureDevice(
        input_format=library.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=SAMPLE_RATE,
        buffersize_msec=PERIOD_MILLISECONDS,
        device_id=identifier,
        backends=_backends(library),
        app_name="Scribnic",
    )
    device.stop_callback = stopped
    try:
        device.start(callback)
    except library.MiniaudioError:
        device.close()
        raise
    return device


def input_devices() -> list[InputDevice]:
    """List the microphones and other inputs of this machine without opening any.

    Raises:
        MicrophoneError: If this system offers no audio service.
    """
    return [device for device, _ in _find_devices()]


def _select(
    device: str | int | None, found: list[tuple[InputDevice, object]]
) -> tuple[InputDevice, object | None]:
    """Match an index, an exact name, or a unique part of a name.

    The default input is opened without an identifier, so the operating system
    keeps deciding which one it is. Without a usable default, the only microphone
    is taken, and among several the user must choose.
    """
    if not found:
        raise MicrophoneError("No microphone found. Connect one and try again.")
    if device is None:
        default = next((item for item, _ in found if item.default), None)
        if default is not None:
            return default, None
        if len(found) == 1:
            return found[0]
        raise MicrophoneError(
            "The system's default input is not a microphone. Select one with "
            f"--device. Available: {_names(found)}."
        )
    if isinstance(device, int) or device.isdecimal():
        matches = [entry for entry in found if entry[0].index == int(device)]
    else:
        wanted = device.casefold()
        matches = [entry for entry in found if entry[0].name.casefold() == wanted] or [
            entry for entry in found if wanted in entry[0].name.casefold()
        ]
    if len(matches) == 1:
        return matches[0]
    problem = "matches several inputs" if matches else "is not an input device"
    raise MicrophoneError(f"{str(device)!r} {problem}. Available: {_names(found)}.")


def _names(found: list[tuple[InputDevice, object]]) -> str:
    """List inputs for an error message, with the index that selects each one."""
    return "; ".join(f"{item.index}: {item.name}" for item, _ in found)


def _level(samples: array) -> float:
    """Map RMS loudness from -60 dBFS..0 dBFS to 0..1, as a meter shows it."""
    if not samples:
        return 0.0
    rms = math.sqrt(math.sumprod(samples, samples) / len(samples)) / 32768
    if rms <= 0:
        return 0.0
    decibels = 20 * math.log10(rms)
    return min(1.0, max(0.0, 1 - decibels / QUIETEST_DECIBELS))


class Microphone:
    """Context manager owning one input device; iterate it for PCM16 mono 16 kHz.

    Entering opens the device and returns once audio is arriving. The audio thread
    fills a queue bounded by `MAX_QUEUED_BYTES`, so a slow consumer does not lose
    audio. A disconnection, a stall, a full queue, or a recording that was silent
    from start to end raises `MicrophoneError` from the iterator, and `drain` still
    returns what had been captured. One instance makes one recording.

    Attributes:
        name: Human-readable device name, available once open.
        level: Latest loudness on a decibel scale; 0.0 is -60 dBFS or less.
        captured_seconds: Audio captured so far, read or not.
        queued_seconds: Audio captured and not yet read by the consumer.
    """

    def __init__(self, device: str | int | None = None) -> None:
        """Select an index, a name or part of it, or the default; open nothing."""
        self.device = device
        self.name = ""
        self.level = 0.0
        self._condition = threading.Condition()
        self._stop_lock = threading.Lock()
        self._queue: deque[bytes] = deque()
        self._queued_bytes = 0
        self._captured_bytes = 0
        self._heard = False
        self._first_audio = 0.0
        self._last_audio = 0.0
        self._error: MicrophoneError | None = None
        self._entered = False
        self._stopping = False
        self._ended = False
        self._open: _OpenDevice | None = None

    @property
    def captured_seconds(self) -> float:
        """Return the seconds of audio captured so far."""
        return self._captured_bytes / BYTES_PER_SECOND

    @property
    def queued_seconds(self) -> float:
        """Return the seconds of audio waiting for the consumer."""
        return self._queued_bytes / BYTES_PER_SECOND

    def check(self) -> None:
        """Verify that the selected device exists, without opening it.

        Raises:
            MicrophoneError: If there is no such device or no audio service.
        """
        _select(self.device, _find_devices())

    def __enter__(self) -> "Microphone":
        """Open the device and wait for its first audio.

        Raises:
            MicrophoneError: If the device cannot be opened or stays mute.
        """
        if self._entered:
            raise MicrophoneError("A Microphone makes one recording; create another.")
        self._entered = True
        selected, identifier = _select(self.device, _find_devices())
        self.name = selected.name
        self._last_audio = monotonic()
        try:
            self._open = _open_device(
                identifier, receive=self._receive, stopped=self._stopped
            )
        except MicrophoneError:
            raise
        except Exception as error:  # The library is optional, and so is its type.
            raise MicrophoneError(
                f"Could not open {self.name!r}: {error}. Check that no other "
                "application holds it and that this one may use the microphone."
            ) from error
        try:
            self._wait_first_audio()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        """Release the device on every exit path."""
        self.stop()

    def _wait_first_audio(self) -> None:
        """Return when capture is really running, so no first words are missed."""
        deadline = monotonic() + OPEN_TIMEOUT_SECONDS
        with self._condition:
            while not self._captured_bytes and self._error is None:
                if monotonic() >= deadline:
                    self._error = MicrophoneError(
                        f"{self.name!r} opened but delivers no audio."
                    )
                self._condition.wait(WAIT_SECONDS)
            if self._error is not None:
                raise self._error

    def _receive(self, samples: array) -> None:
        """Queue one block on the audio thread, or record that it did not fit."""
        pcm = samples.tobytes()
        level = _level(samples)
        with self._condition:
            if self._stopping or self._error is not None:
                return
            if self._queued_bytes + len(pcm) > MAX_QUEUED_BYTES:
                self._error = MicrophoneError(
                    f"Recording stopped: {MAX_QUEUED_MINUTES} minutes of audio are "
                    "waiting because transcription is slower than speech. Use a "
                    "smaller speech model."
                )
            else:
                self._queue.append(pcm)
                self._queued_bytes += len(pcm)
                self._captured_bytes += len(pcm)
                self._last_audio = monotonic()
                self._first_audio = self._first_audio or self._last_audio
                self.level = level
                self._heard = self._heard or level > 0
            self._condition.notify_all()

    def _stopped(self) -> None:
        """Turn a stop that Scribnic did not request into a device failure."""
        with self._condition:
            if not self._stopping and self._error is None:
                self._error = MicrophoneError(
                    f"{self.name!r} was disconnected or stopped."
                )
            self._condition.notify_all()

    def __iter__(self) -> Iterator[bytes]:
        """Yield captured blocks in order until `stop`, waiting for new audio.

        Raises:
            MicrophoneError: On disconnection, stall, or a full queue.
            SilentRecordingError: At the end, when every block was below -60 dBFS.
                Speech is far louder, and models invent text and even a clinical
                note from the silence of a muted microphone.
        """
        while (chunk := self._next()) is not None:
            yield chunk

    def _next(self) -> bytes | None:
        """Return the oldest block, or None once a stopped device is drained."""
        with self._condition:
            while True:
                if self._error is not None:
                    raise self._error
                if self._queue:
                    return self._pop()
                if self._ended and not self._heard:
                    self._error = SilentRecordingError(
                        f"{self.name!r} recorded only silence. Check that it is not "
                        "muted and that this application may use it."
                    )
                    continue
                if self._ended:
                    return None
                if monotonic() - self._last_audio > STALL_SECONDS:
                    self._error = MicrophoneError(
                        f"{self.name!r} stopped delivering audio."
                    )
                    continue
                self._condition.wait(WAIT_SECONDS)

    def _pop(self) -> bytes:
        """Take the oldest block; the caller holds the condition."""
        chunk = self._queue.popleft()
        self._queued_bytes -= len(chunk)
        return chunk

    def stop(self) -> None:
        """End the input: release the device, then let the consumer finish.

        Queued audio is still delivered before iteration ends. The call waits a
        fraction of a second so that the last word is not cut. It may come from
        any thread, more than once. It is not a cancellation.
        """
        with self._stop_lock:
            device = self._open
            with self._condition:
                if device is not None and self._error is None:
                    target = self._captured_bytes + TAIL_BYTES
                    self._condition.wait_for(
                        lambda: self._captured_bytes >= target or self._error,
                        timeout=TAIL_TIMEOUT_SECONDS,
                    )
                self._stopping = True
            # Closing joins the audio thread, which may be waiting for the condition.
            if device is not None:
                device.close()
                self._open = None
                self._warn_if_short()
            with self._condition:
                self._ended = True
                self.level = 0.0
                self._condition.notify_all()

    def _warn_if_short(self) -> None:
        """Report audio lost below this process, which the system does not signal."""
        if not self._captured_bytes:
            return
        elapsed = self._last_audio - self._first_audio
        missing = elapsed - self.captured_seconds
        if missing > 2 + elapsed / 1000:
            logging.getLogger(__name__).warning(
                "%s delivered %.0f s less audio than elapsed time; the recording "
                "may have gaps.",
                self.name,
                missing,
            )

    def drain(self) -> Iterator[bytes]:
        """Stop capture and yield the audio that was captured but never read.

        Unlike iteration it does not raise after a failure, so a cancelled or
        failed recording can still be saved whole.
        """
        self.stop()
        while self._queue:
            with self._condition:
                chunk = self._pop()
            yield chunk
