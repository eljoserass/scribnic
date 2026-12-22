"""Verify capture ownership, bounds and failures with fake input devices."""

import sys
import tempfile
import threading
import time
import unittest
from array import array
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scribnic import microphone, wav_chunks
from scribnic.audio_stream import PCMRecording
from scribnic.microphone import (
    InputDevice,
    Microphone,
    MicrophoneError,
    SilentRecordingError,
    input_devices,
)

BLOCK = array("h", [1000, -1000] * 800)  # 100 ms
DEVICES = [
    (InputDevice(0, "Monitor of Speakers"), "native-0"),
    (InputDevice(1, "Room Microphone", default=True), "native-1"),
    (InputDevice(2, "Room Camera"), "native-2"),
]


class FakeDevice:
    """Deliver blocks on demand, in place of the audio thread."""

    def __init__(self, *, first_block: bool = True) -> None:
        """Choose whether audio arrives as soon as the device opens."""
        self.first_block = first_block
        self.identifier: object | None = None
        self.closed = 0

    def open(self, identifier, *, receive, stopped) -> "FakeDevice":
        """Replace `microphone._open_device`."""
        self.identifier = identifier
        self.receive, self.stopped = receive, stopped
        if self.first_block:
            receive(BLOCK)
        return self

    def close(self) -> None:
        """Count releases and notify like the real library does."""
        self.closed += 1
        self.stopped()


@contextmanager
def fake_device(**options) -> Iterator[FakeDevice]:
    """Install one fake device behind the public class, without real waits."""
    device = FakeDevice(**options)
    with (
        patch.object(microphone, "_find_devices", lambda: DEVICES),
        patch.object(microphone, "_open_device", device.open),
        patch.object(microphone, "TAIL_TIMEOUT_SECONDS", 0.01),
        patch.object(microphone, "OPEN_TIMEOUT_SECONDS", 0.05),
        patch.object(microphone, "WAIT_SECONDS", 0.01),
    ):
        yield device


class MicrophoneTests(unittest.TestCase):
    """Exercise one recording's lifecycle through the public contract."""

    def test_stop_delivers_queued_audio_then_ends(self) -> None:
        """End of input is not cancellation: everything captured is read."""
        with fake_device() as device, Microphone() as source:
            self.assertEqual(source.name, "Room Microphone")
            self.assertIsNone(device.identifier)  # The system resolves its default.
            for _ in range(4):
                device.receive(BLOCK)
            self.assertAlmostEqual(source.queued_seconds, 0.5)
            self.assertGreater(source.level, 0.4)
            source.stop()
            self.assertEqual(device.closed, 1)
            self.assertEqual(b"".join(source), BLOCK.tobytes() * 5)
            self.assertAlmostEqual(source.captured_seconds, 0.5)
            self.assertEqual(source.queued_seconds, 0)
        self.assertEqual(device.closed, 1)

    def test_stop_from_another_thread_unblocks_a_waiting_consumer(self) -> None:
        """A consumer waiting for audio ends when a user interface stops it."""
        with fake_device(), Microphone() as source:
            timer = threading.Timer(0.05, source.stop)
            timer.start()
            self.assertEqual(len(list(source)), 1)
            timer.join()

    def test_stop_waits_for_the_last_spoken_sound(self) -> None:
        """Blocks still inside the device when stop is called are recorded."""
        with fake_device() as device, Microphone() as source:
            with patch.object(microphone, "TAIL_TIMEOUT_SECONDS", 5):
                stopper = threading.Thread(target=source.stop)
                stopper.start()
                device.receive(BLOCK)
                while stopper.is_alive():
                    device.receive(BLOCK)
                    time.sleep(0.005)
            self.assertGreaterEqual(len(list(source)), 3)

    def test_full_queue_is_an_error_and_keeps_what_was_captured(self) -> None:
        """Never drop audio silently when recognition cannot keep pace."""
        limit = len(BLOCK) * 2 * 3
        with patch.object(microphone, "MAX_QUEUED_BYTES", limit), fake_device() as mic:
            with Microphone() as source:
                for _ in range(5):
                    mic.receive(BLOCK)
                with self.assertRaisesRegex(MicrophoneError, "slower than speech"):
                    next(iter(source))
                self.assertEqual(len(b"".join(source.drain())), limit)

    def test_disconnection_and_stall_raise_from_the_iterator(self) -> None:
        """A device that goes away must not look like the end of the visit."""
        with fake_device() as device, Microphone() as source:
            device.stopped()
            with self.assertRaisesRegex(MicrophoneError, "disconnected"):
                list(source)
        self.assertEqual(device.closed, 1)
        with (
            fake_device(),
            patch.object(microphone, "STALL_SECONDS", 0.03),
            Microphone() as source,
        ):
            with self.assertRaisesRegex(MicrophoneError, "stopped delivering"):
                list(source)

    def test_device_without_audio_fails_on_open_and_is_released(self) -> None:
        """Do not announce a recording that is not happening."""
        with fake_device(first_block=False) as device:
            with self.assertRaisesRegex(MicrophoneError, "delivers no audio"):
                with Microphone():
                    self.fail("The microphone must not open.")
        self.assertEqual(device.closed, 1)

    def test_open_failure_names_the_device(self) -> None:
        """Library errors become one actionable error type."""
        with (
            fake_device(),
            patch.object(microphone, "_open_device", side_effect=OSError("busy")),
        ):
            with self.assertRaisesRegex(MicrophoneError, "'Room Microphone': busy"):
                with Microphone():
                    self.fail("The microphone must not open.")

    def test_selection_by_index_name_and_part_of_a_name(self) -> None:
        """Reject unknown and ambiguous names with the list of choices."""
        for device, expected in (
            (2, "native-2"),
            ("1", "native-1"),
            ("cam", "native-2"),
        ):
            with fake_device() as fake, Microphone(device):
                self.assertEqual(fake.identifier, expected)
        with fake_device():
            with self.assertRaisesRegex(MicrophoneError, "several.*2: Room Camera"):
                Microphone("room").check()
            with self.assertRaisesRegex(MicrophoneError, "'9' is not an input"):
                Microphone(9).check()
            with patch.object(microphone, "_find_devices", list):
                with self.assertRaisesRegex(MicrophoneError, "No microphone found"):
                    Microphone().check()

    def test_without_a_default_only_an_unambiguous_microphone_is_taken(self) -> None:
        """A guess among several microphones could record the wrong room."""
        entries = [(InputDevice(0, "Desk"), "desk"), (InputDevice(1, "Door"), "door")]
        with fake_device() as fake:
            with (
                patch.object(microphone, "_find_devices", lambda: entries[:1]),
                Microphone(),
            ):
                self.assertEqual(fake.identifier, "desk")
            with patch.object(microphone, "_find_devices", lambda: entries):
                with self.assertRaisesRegex(MicrophoneError, "--device.*1: Door"):
                    Microphone().check()

    def test_monitors_of_outputs_are_not_microphones(self) -> None:
        """The default input of a box may be what its own screen is playing."""
        import miniaudio

        ffi = miniaudio.ffi
        names = (b"alsa_output.hdmi.monitor", b"alsa_input.usb", b"alsa_input.other")
        infos = ffi.new("ma_device_info[]", len(names))
        for info, name in zip(infos, names, strict=True):
            ffi.buffer(ffi.addressof(info.id))[: len(name)] = name
            info.name = b"Same name"

        def find(default: int, backend: str) -> list[tuple[str, bool]]:
            """List the inputs that a computer with these devices would offer."""

            def get_devices(context, _outputs, _output_count, found, count) -> None:
                """Fill in the native list, as the C library does."""
                found[0], count[0] = infos, len(names)

            for position, info in enumerate(infos):
                info.isDefault = position == default
            devices = SimpleNamespace(
                backend=backend,
                _context=None,
                get_captures=lambda: [
                    {"name": "Same name", "id": ffi.addressof(info.id)}
                    for info in infos
                ],
            )
            library = SimpleNamespace(ma_context_get_devices=get_devices)
            with (
                patch.object(miniaudio, "Devices", return_value=devices),
                patch.object(miniaudio, "lib", library),
            ):
                return [
                    (ffi.string(ffi.cast("char *", native)).decode(), item.default)
                    for item, native in microphone._find_devices()
                ]

        microphones = [("alsa_input.usb", False), ("alsa_input.other", False)]
        self.assertEqual(find(0, "PulseAudio"), microphones)
        microphones[1] = ("alsa_input.other", True)
        self.assertEqual(find(2, "PulseAudio"), microphones)
        self.assertEqual(len(find(2, "ALSA")), 3)

    def test_missing_library_and_missing_audio_service_explain_the_repair(self) -> None:
        """Name what to install; importing Scribnic never needs either."""
        with patch.dict(sys.modules, {"miniaudio": None}):
            with self.assertRaisesRegex(MicrophoneError, "miniaudio package"):
                input_devices()
        import miniaudio

        with patch.object(
            miniaudio, "Devices", side_effect=miniaudio.MiniaudioError("no backend")
        ):
            with self.assertRaisesRegex(MicrophoneError, "libasound2"):
                input_devices()

    def test_real_library_captures_from_its_silent_backend(self) -> None:
        """Check the library calls on every platform without audio hardware.

        Its silence is what a muted microphone delivers: all of it is read, and the
        recording then fails instead of becoming an invented note.
        """
        with patch.object(microphone, "_BACKENDS", ("NULL",)):
            self.assertTrue(input_devices())
            with Microphone() as source:
                threading.Timer(0.3, source.stop).start()
                blocks = []
                with self.assertRaisesRegex(SilentRecordingError, "only silence"):
                    for block in source:
                        blocks.append(block)
        pcm = b"".join(blocks)
        self.assertGreater(len(pcm), 3200)
        self.assertFalse(any(pcm))
        self.assertEqual(len(pcm) / 32000, source.captured_seconds)


class InterruptedRecordingTests(unittest.TestCase):
    """A cancelled recording keeps the audio that recognition never read."""

    def test_cancelled_and_failed_recordings_save_the_queue(self) -> None:
        """The WAV holds every captured block, in order, on both paths."""
        for failure in ("cancel", "disconnect", "interrupt"):
            with (
                self.subTest(failure),
                tempfile.TemporaryDirectory() as directory,
                fake_device() as device,
                Microphone() as microphone_source,
            ):
                path = Path(directory) / "recording.wav"
                cancel = threading.Event()
                blocks = [array("h", [value] * 1600) for value in range(1, 5)]
                with self.assertRaises(
                    (InterruptedError, MicrophoneError, KeyboardInterrupt)
                ):
                    with PCMRecording(
                        microphone_source, path, cancel=cancel
                    ) as recording:
                        for _ in recording:
                            for block in blocks:
                                device.receive(block)
                            if failure == "cancel":
                                cancel.set()
                            elif failure == "disconnect":
                                device.stopped()
                            else:
                                raise KeyboardInterrupt
                expected = b"".join(block.tobytes() for block in [BLOCK, *blocks])
                self.assertEqual(b"".join(wav_chunks(path)), expected)
                self.assertAlmostEqual(recording.duration, 0.5)


if __name__ == "__main__":
    unittest.main()
