"""HTTP access to one box: the clinician's page, a JSON API and its access code.

Everything clinical happens in `scribnic.consultations`; this module only checks
requests, translates them and owns the listening socket. It needs `scribnic[serve]`.
"""

import asyncio
import hmac
import ipaddress
import json
import logging
import mimetypes
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import threading
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path

import psutil
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import BaseRoute, Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .config import load_workflow
from .consultations import (
    DEFAULT_KEEP_HOURS,
    UPLOAD_NAME,
    ConsultationError,
    ConsultationService,
    MicrophoneSource,
    OpenMicrophone,
)
from .workflow import open_workflow

DEFAULT_PORT = 8765
MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # About four and a half hours of audio.
MAX_JSON_BYTES = 4096
UPLOAD_STALL_SECONDS = 60
EVENT_INTERVAL_SECONDS = 0.25
KEEP_ALIVE_SECONDS = 15
WRONG_CODE_DELAY_SECONDS = 1.0
MAX_PENDING_WRONG_CODES = 5
MIN_CODE_LENGTH = 12
_CODE_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"

_STATUS_CODES = {
    "unauthorized": 401,
    "not_found": 404,
    "method_not_allowed": 405,
    "busy": 409,
    "wrong_state": 409,
    "too_large": 413,
    "invalid_input": 422,
    "internal": 500,
    "not_ready": 503,
}


def _error(code: str, message: str) -> JSONResponse:
    """Build an error answer in the shape every client expects."""
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status_code=_STATUS_CODES[code]
    )


class _AccessCode:
    """Require the access code as a bearer token and slow down guessing.

    A wrong code is answered after a delay. While an address has several wrong
    codes waiting, its further requests are refused without looking at the code,
    so opening many connections at once does not speed up guessing.
    """

    def __init__(self, app: ASGIApp, *, code: str) -> None:
        """Protect an application with one shared code."""
        self.app = app
        self.expected = f"Bearer {code}".encode()
        self.pending: Counter[str] = Counter()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass on requests with the right code; the body is not read otherwise."""
        address = scope["client"][0] if scope.get("client") else ""
        supplied = dict(scope["headers"]).get(b"authorization", b"")
        if self.pending[address] >= MAX_PENDING_WRONG_CODES:
            answer = _error("unauthorized", "Too many wrong codes. Wait a moment.")
        elif hmac.compare_digest(supplied, self.expected):
            await self.app(scope, receive, send)
            return
        else:
            self.pending[address] += 1
            try:
                await asyncio.sleep(WRONG_CODE_DELAY_SECONDS)
            finally:
                self.pending[address] -= 1
                if not self.pending[address]:
                    del self.pending[address]
            answer = _error("unauthorized", "The access code is missing or wrong.")
        answer.headers["WWW-Authenticate"] = "Bearer"
        await answer(scope, receive, send)


class _SafeHeaders:
    """Keep clinical answers out of caches and the page out of foreign frames."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the whole application."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Add the headers to every answer."""
        cache = b"no-store" if scope["path"].startswith("/v1") else b"no-cache"
        added = [
            (b"cache-control", cache),
            (b"x-content-type-options", b"nosniff"),
            (b"referrer-policy", b"no-referrer"),
            (b"content-security-policy", b"frame-ancestors 'none'"),
        ]

        async def send_with_headers(message: Message) -> None:
            """Extend the message that opens the answer."""
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *added]
            await send(message)

        await self.app(scope, receive, send_with_headers)


async def _bounded_body(request: Request, *, maximum: int) -> AsyncIterator[bytes]:
    """Yield a request body, refusing it as soon as it exceeds a size in bytes."""
    too_large = ConsultationError(
        "too_large", f"The body is larger than {maximum} bytes."
    )
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > maximum:
        raise too_large
    received = 0
    stream = aiter(request.stream())
    while True:
        try:
            async with asyncio.timeout(UPLOAD_STALL_SECONDS):
                chunk = await anext(stream, None)
        except TimeoutError as error:
            raise ConsultationError("invalid_input", "The upload stalled.") from error
        if chunk is None:
            return
        received += len(chunk)
        if received > maximum:
            raise too_large
        yield chunk


class _Api:
    """Translate HTTP requests into calls on one consultation service."""

    def __init__(self, service: ConsultationService) -> None:
        """Keep the service; its owner closes it."""
        self.service = service

    def routes(self) -> list[BaseRoute]:
        """List the endpoints below /v1."""
        item = "/consultations/{id}"
        return [
            Route("/status", self.status),
            Route("/consultations", self.create, methods=["POST"]),
            Route(item, self.read, methods=["GET"]),
            Route(item, self.delete, methods=["DELETE"]),
            Route(item + "/events", self.events),
            Route(item + "/finish", self.finish, methods=["POST"]),
            Route(item + "/cancel", self.cancel, methods=["POST"]),
        ]

    async def status(self, request: Request) -> Response:
        """Say whether the box can take a consultation."""
        return JSONResponse({"version": __version__, **self.service.status()})

    async def create(self, request: Request) -> Response:
        """Start a consultation from the microphone or from an uploaded WAV."""
        content_type = request.headers.get("content-type", "").split(";")[0].strip()
        if content_type in {"audio/wav", "audio/x-wav", "audio/wave"}:
            consultation = await self._receive_upload(request)
        elif content_type == "application/json":
            body = _bounded_body(request, maximum=MAX_JSON_BYTES)
            try:
                requested = json.loads(b"".join([chunk async for chunk in body]))
            except ValueError:
                requested = None
            if requested != {"source": "microphone"}:
                raise ConsultationError(
                    "invalid_input", 'Send {"source": "microphone"} or a WAV file.'
                )
            consultation = await run_in_threadpool(self.service.start_microphone)
        else:
            raise ConsultationError(
                "invalid_input", "Use Content-Type application/json or audio/wav."
            )
        return JSONResponse(consultation, status_code=201)

    async def _receive_upload(self, request: Request) -> dict[str, object]:
        """Stream a WAV to disk and start its consultation, or leave no trace."""
        self.service.check_available()
        directory = self.service.new_directory()
        try:
            with (directory / UPLOAD_NAME).open("wb") as output:
                async for chunk in _bounded_body(request, maximum=MAX_UPLOAD_BYTES):
                    output.write(chunk)
            return await run_in_threadpool(self.service.start_upload, directory)
        except BaseException:  # Includes a client that disconnects.
            shutil.rmtree(directory)
            raise

    async def read(self, request: Request) -> Response:
        """Return a consultation."""
        consultation = self.service.get(request.path_params["id"])
        return JSONResponse(self.service.view(consultation))

    async def delete(self, request: Request) -> Response:
        """Remove a finished consultation from the box."""
        await run_in_threadpool(self.service.delete, request.path_params["id"])
        return Response(status_code=204)

    async def finish(self, request: Request) -> Response:
        """End a recording."""
        view = await run_in_threadpool(self.service.finish, request.path_params["id"])
        return JSONResponse(view, status_code=202)

    async def cancel(self, request: Request) -> Response:
        """Abandon a consultation."""
        view = await run_in_threadpool(self.service.cancel, request.path_params["id"])
        return JSONResponse(view, status_code=202)

    async def events(self, request: Request) -> Response:
        """Stream the consultation until it ends."""
        self.service.get(request.path_params["id"])
        return StreamingResponse(
            self._events(request.path_params["id"]), media_type="text/event-stream"
        )

    async def _events(self, identifier: str) -> AsyncIterator[str]:
        """Yield the whole consultation at once and after every change.

        Sampling, rather than a queue per client, also covers the input level and
        gives a slow client the newest state instead of a backlog.
        """
        consultation = self.service.get(identifier)
        previous = None
        silent_seconds = 0.0
        while True:
            view = self.service.view(consultation)
            if view != previous:
                data = json.dumps(view, ensure_ascii=False)
                yield f"event: consultation\ndata: {data}\n\n"
                previous = view
                silent_seconds = 0.0
            elif silent_seconds >= KEEP_ALIVE_SECONDS:
                yield ": keep-alive\n\n"
                silent_seconds = 0.0
            if not consultation.active:
                # The status may have settled after the snapshot was taken.
                if self.service.view(consultation) == previous:
                    return
                continue
            await asyncio.sleep(EVENT_INTERVAL_SECONDS)
            silent_seconds += EVENT_INTERVAL_SECONDS


async def _service_error(request: Request, error: Exception) -> Response:
    """Answer a refused request."""
    return _error(error.code, str(error))


async def _http_error(request: Request, error: Exception) -> Response:
    """Answer an unknown path or method."""
    if error.status_code == 405:
        return _error("method_not_allowed", "This path does not accept that method.")
    return _error("not_found", "There is nothing at this address.")


async def _internal_error(request: Request, error: Exception) -> Response:
    """Answer an unexpected failure without quoting it."""
    return _error("internal", "The box failed to handle the request.")


def _checked_origin(origin: str) -> str:
    """Accept one exact web origin; a wildcard would let any page try codes."""
    if not re.fullmatch(r"https?://[^/*?#@\s]+", origin):
        raise ValueError(f"Give an origin such as https://scribe.example, not {origin}")
    return origin


def create_app(
    service: ConsultationService,
    *,
    code: str,
    allow_origins: tuple[str, ...] = (),
    web_directory: Path | None = None,
) -> ASGIApp:
    """Build the application around a service that the caller loads and closes.

    Args:
        service: The box's only consultation service.
        code: Access code that every /v1 request must carry.
        allow_origins: Exact origins of pages hosted elsewhere, none by default.
        web_directory: Static client served at `/` without a code.
    """
    guard = Middleware(_AccessCode, code=code)
    routes: list[BaseRoute] = [
        Mount("/v1", routes=_Api(service).routes(), middleware=[guard])
    ]
    if web_directory is not None:
        # Windows can map .js to text/plain, which browsers refuse for modules.
        mimetypes.add_type("text/javascript", ".js")
        routes.append(Mount("/", StaticFiles(directory=web_directory, html=True)))
    app: ASGIApp = Starlette(
        routes=routes,
        middleware=[Middleware(_SafeHeaders)],
        exception_handlers={
            ConsultationError: _service_error,
            HTTPException: _http_error,
            Exception: _internal_error,
        },
    )
    if not allow_origins:
        return app
    # Outermost, so preflights need no code and every error keeps its CORS header.
    return CORSMiddleware(
        app,
        allow_origins=[_checked_origin(origin) for origin in allow_origins],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        allow_private_network=True,
    )


def default_data_directory() -> Path:
    """Return the per-user directory for consultations, outside the model cache."""
    if platform.system() == "Windows":
        base = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData/Local"))
        return base / "scribnic-serve"
    if platform.system() == "Darwin":
        return Path.home() / "Library/Application Support/scribnic-serve"
    base = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "scribnic-serve"


def _require_private(path: Path) -> None:
    """Refuse a file or directory that other accounts of the box can open."""
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise ValueError(
            f"Other accounts can open {path}. Run: chmod go-rwx '{path}' and retry."
        )


def private_directory(path: Path) -> Path:
    """Create the data directory for its owner only, or check an existing one."""
    path = path.expanduser().resolve()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _require_private(path)
    return path


def access_code(path: Path) -> str:
    """Read the access code, generating a random one the first time.

    Raises:
        ValueError: If the file is readable by others or its code is too weak.
    """
    if not path.exists():
        groups = (
            "".join(secrets.choice(_CODE_ALPHABET) for _ in "1234") for _ in "1234"
        )
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write("-".join(groups) + "\n")
    _require_private(path)
    code = path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(rf"[!-~]{{{MIN_CODE_LENGTH},}}", code):
        raise ValueError(
            f"The code in {path} needs at least {MIN_CODE_LENGTH} letters, digits "
            "or symbols without spaces. Delete the file to get a new one."
        )
    return code


def _addresses(host: str) -> list[str]:
    """List the addresses a clinician can type for a listening host."""
    if host not in {"0.0.0.0", "::"}:
        return [host]
    addresses = [
        address.address
        for interface in psutil.net_if_addrs().values()
        for address in interface
        if address.family == socket.AF_INET and not address.address.startswith("127.")
    ]
    return addresses or ["127.0.0.1"]


def _is_loopback(host: str) -> bool:
    """Tell whether only this machine can reach a host."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _announce_address(
    announce: Callable[[str], None], *, host: str, port: int, encrypted: bool
) -> None:
    """Print where to connect and warn when the network could read the traffic."""
    scheme = "https" if encrypted else "http"
    for address in _addresses(host):
        shown = f"[{address}]" if ":" in address else address
        announce(f"Connect to: {scheme}://{shown}:{port}")
    if not encrypted and not _is_loopback(host):
        announce(
            "WARNING: plain HTTP. Anyone on this network can read transcripts, notes "
            "and the access code. Use a direct cable to the box, or --tls-cert and "
            "--tls-key."
        )


def _default_microphone(device: str | None) -> OpenMicrophone:
    """Open the box's microphone only when a consultation asks for it."""

    def open_microphone() -> MicrophoneSource:
        """Import the capture library lazily; uploads work without it."""
        from .microphone import Microphone

        return Microphone(device)

    return open_microphone


class _Server(uvicorn.Server):
    """A uvicorn server that ends the consultation before waiting for its clients."""

    def __init__(self, config: uvicorn.Config, service: ConsultationService) -> None:
        """Keep the service that must stop first."""
        super().__init__(config)
        self.service = service

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        """Stop microphone and engines; open event streams then end by themselves."""
        await run_in_threadpool(self.service.close)
        await super().shutdown(sockets)


@contextmanager
def _exit_signals(server: _Server) -> Iterator[None]:
    """Turn termination signals into an orderly stop instead of a sudden death.

    uvicorn raises the signal again after stopping, when the default action would
    skip the remaining cleanup. A closed terminal (SIGHUP) counts as a stop too.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {}
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) is not signal.SIG_IGN:
            previous[number] = signal.signal(number, server.handle_exit)
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def serve(
    workflow: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    data_directory: Path | None = None,
    offline: bool = False,
    device: str | None = None,
    allow_origins: tuple[str, ...] = (),
    access_code_file: Path | None = None,
    tls_cert: Path | None = None,
    tls_key: Path | None = None,
    keep_hours: float = DEFAULT_KEEP_HOURS,
    show_code: bool = True,
    announce: Callable[[str], None] = print,
    open_microphone: OpenMicrophone | None = None,
) -> None:
    """Serve one box until it is interrupted, then stop its engines.

    Args:
        workflow: Workflow with a transcript step; a streaming one for live audio.
        host: Address to listen on; the default only accepts this machine.
        port: TCP port to listen on.
        data_directory: Owner-only directory for clinical data and the usage log.
        offline: Require cached models and engines instead of downloading them.
        device: Microphone name or index, or the system default.
        allow_origins: Exact origins of pages hosted elsewhere.
        access_code_file: File holding the code; it is created when missing.
        tls_cert: Certificate chain in PEM format, together with `tls_key`.
        tls_key: Private key in PEM format.
        keep_hours: How long to keep a finished consultation nobody collects.
        show_code: Announce the code itself, not only the path of its file.
        announce: Receive startup and loading messages, free of clinical text.
        open_microphone: Replace the box's microphone, for example in tests.

    Raises:
        ValueError: If an option, the workflow or a file's permissions is unsuitable.
        OSError: If the port is taken or a file cannot be used.
    """
    if (tls_cert is None) != (tls_key is None):
        raise ValueError("Give both --tls-cert and --tls-key, or neither.")
    config = load_workflow(workflow)
    data = private_directory(data_directory or default_data_directory())
    code_path = access_code_file or data / "access-code"
    code = access_code(code_path.expanduser().resolve())
    # Engine errors can quote their input. Clients get them; the console does not.
    logging.getLogger("scribnic.workflow").setLevel(logging.CRITICAL + 1)

    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    # Bind first: a second server must fail before touching the data directory.
    with socket.create_server((host, port), family=family) as listener:
        service = ConsultationService(
            config,
            data,
            open_session=lambda: open_workflow(config, download=not offline),
            open_microphone=open_microphone or _default_microphone(device),
            announce=announce,
            keep_hours=keep_hours,
        )
        web = Path(str(files("scribnic") / "web"))
        app = create_app(
            service,
            code=code,
            allow_origins=allow_origins,
            web_directory=web if web.is_dir() else None,
        )
        settings = uvicorn.Config(
            app,
            log_level="warning",
            access_log=False,
            server_header=False,
            lifespan="off",
            ws="none",
            timeout_graceful_shutdown=5,
            ssl_certfile=tls_cert,
            ssl_keyfile=tls_key,
        )
        settings.load()
        _announce_address(
            announce,
            host=host,
            port=listener.getsockname()[1],
            encrypted=tls_cert is not None,
        )
        announce(f"Access code: {code}" if show_code else f"Access code in {code_path}")
        announce(f"Loading the models of {config.name}")
        server = _Server(settings, service)
        with _exit_signals(server):
            try:
                service.load()
                server.run(sockets=[listener])
            finally:
                service.close()
    announce("Stopped.")
