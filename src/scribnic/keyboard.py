"""Wait for the Enter key without blocking the thread that runs inference."""

import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack

POLL_SECONDS = 0.1
_ENTER = {"\r", "\n"}


class EnterKey:
    """Context manager calling a function once when Enter is pressed.

    While active it owns the terminal's input: typed characters are neither shown
    nor left for the shell, and Ctrl+C still interrupts the main thread. The
    callback runs on a daemon thread that ends with the context.
    """

    def __init__(self, on_enter: Callable[[], None]) -> None:
        """Keep the callback; the terminal is not touched until entering."""
        self.on_enter = on_enter
        self._closing = threading.Event()
        self._cleanup = ExitStack()

    def __enter__(self) -> "EnterKey":
        """Silence the terminal's input and start listening."""
        if sys.platform != "win32":
            self._cleanup.callback(_silence_input(sys.stdin.fileno()))
        thread = threading.Thread(target=self._listen, name="enter-key", daemon=True)
        thread.start()
        self._cleanup.callback(thread.join)
        self._cleanup.callback(self._closing.set)
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop listening and restore the terminal."""
        self._cleanup.close()

    def _listen(self) -> None:
        """Call back on Enter, or when the terminal closes and no key can come."""
        for key in _keys(self._closing):
            if key in _ENTER:
                break
        if not self._closing.is_set():
            self.on_enter()


def _silence_input(descriptor: int) -> Callable[[], None]:
    """Disable echo and line editing, discard earlier keys, and return the undo."""
    import termios

    original = termios.tcgetattr(descriptor)
    silent = termios.tcgetattr(descriptor)
    silent[3] &= ~(termios.ECHO | termios.ICANON)
    termios.tcsetattr(descriptor, termios.TCSAFLUSH, silent)
    return lambda: termios.tcsetattr(descriptor, termios.TCSAFLUSH, original)


def _keys(closing: threading.Event) -> Iterator[str]:
    """Yield typed characters until closing or the end of terminal input."""
    if sys.platform == "win32":
        import _thread
        import msvcrt

        while msvcrt.kbhit():
            msvcrt.getwch()
        while not closing.wait(POLL_SECONDS):
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key == "\x03":  # Ctrl+C read as a character while polling.
                    _thread.interrupt_main()
                yield key
        return
    import os
    import select

    descriptor = sys.stdin.fileno()
    while not closing.is_set():
        if not select.select([descriptor], [], [], POLL_SECONDS)[0]:
            continue
        typed = os.read(descriptor, 1024)
        if not typed:
            return
        yield from typed.decode(errors="ignore")
