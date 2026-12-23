"""Let llama-server read a transcript while people are still speaking.

On a small computer most of the wait for a note is the model reading the
conversation. llama-server keeps what it has read, so a request that continues the
previous one only reads the new words.

The text goes to `/completion`, which leaves the prompt open. A chat request would
close the user's message, and models with a recurrent state, such as Bonsai 2 and
Qwen3.5, cannot go back to the middle of one: they would start over each time.
"""

import logging
import threading
from collections.abc import Callable

_log = logging.getLogger(__name__)
_MARK = "\u2063TRANSCRIPT\u2063"


class PromptReader:
    """Send a growing transcript to the server, one request at a time.

    Only the newest text waits while a request is running, so a slow model never
    builds a queue. Reading ahead is an optimization: a failure is logged without any
    clinical text and the note is written as if nothing had been read.
    """

    def __init__(
        self,
        post: Callable[[str, dict[str, object]], dict[str, object]],
        chat: Callable[[str], dict[str, object]],
    ) -> None:
        """Configure the reader without contacting the server.

        Args:
            post: Send a JSON body to a path of the server and return its answer.
            chat: Build the messages and template options of the note's request for a
                conversation, exactly as the note itself will send them.
        """
        self._post = post
        self._chat = chat
        self._lock = threading.Lock()
        self._pending: str | None = None
        self._thread: threading.Thread | None = None
        self._opening: str | None = None

    def offer(self, text: str) -> None:
        """Read this transcript as soon as the server is free. Returns at once.

        Args:
            text: The conversation so far. Its words must not change afterwards.
        """
        with self._lock:
            self._pending = text
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._work, name="scribnic-read-ahead", daemon=True
                )
                self._thread.start()

    def settle(self) -> None:
        """Forget waiting text and let the request in progress end.

        What it is reading is part of the note's prompt, so waiting loses no time.
        """
        with self._lock:
            self._pending = None
            thread = self._thread
        if thread is not None:
            thread.join()

    def _work(self) -> None:
        """Send the newest text until none is waiting."""
        while True:
            with self._lock:
                text, self._pending = self._pending, None
                if text is None:
                    self._thread = None
                    return
            try:
                self._read(text)
            except Exception as error:  # Never let an optimization cost the note.
                _log.debug("Reading ahead failed: %s", type(error).__name__)

    def _read(self, text: str) -> None:
        """Make the server read the prompt up to the last complete word."""
        if self._opening is None:
            rendered = self._post("apply-template", self._chat(_MARK))["prompt"]
            self._opening = str(rendered).partition(_MARK)[0]
        # The last word may still join the next characters in one token.
        complete = text.rpartition(" ")[0]
        self._post(
            "completion",
            {
                "prompt": self._opening + complete,
                "n_predict": 0,
                "cache_prompt": True,
            },
        )
