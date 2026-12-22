"""A stand-in for the AI box: the HTTP API with a scripted synthetic consultation.

It has no models, microphone, or Scribnic imports, so the web page can be developed
and tested anywhere. Run it and open the printed address:

    python tests/fake_box.py --scenario normal --speed 5

The dialogue and note are invented; they describe no real person.
"""

import argparse
import json
import threading
import time
import uuid
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parents[1] / "src" / "scribnic" / "web"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
TERMINAL = {"done", "error", "cancelled"}
TICK_SECONDS = 0.1
SECONDS_PER_LINE = 3.0
MAX_UPLOAD_BYTES = 50_000_000

DIALOGUE = (
    "Buenos días, siéntese. Cuénteme, ¿qué le trae por aquí?",
    "Pues mire, llevo unos diez días con tos, sobre todo por la noche.",
    "¿La tos es seca o echa algo al toser?",
    "Al principio era seca. Desde hace tres días echo algo de flema blanca.",
    "¿Ha tenido fiebre, dolor en el pecho o sensación de ahogo?",
    "Fiebre no. Ahogo tampoco. Me noto cansada, pero porque duermo mal.",
    "¿Toma algún medicamento a diario? ¿Alguna alergia?",
    "Enalapril de diez, por la tensión, desde hace dos meses. Alergias, ninguna.",
    "¿Fuma o ha fumado?",
    "Lo dejé hace ocho años.",
    "Voy a auscultarla. Respire hondo. Muy bien, los pulmones suenan limpios.",
    "La saturación está en noventa y ocho y no tiene fiebre.",
    "El enalapril a veces da tos. Vamos a cambiarlo por losartán de cincuenta.",
    "¿Y si no se me quita?",
    "Vuelva en tres semanas, o antes si aparece fiebre, y pedimos una radiografía.",
)
NOTE = """Motivo de consulta
Tos de diez días de evolución.

Historia actual
Tos de predominio nocturno, inicialmente seca y con expectoración blanquecina desde \
hace tres días. Niega fiebre, dolor torácico y disnea. Refiere cansancio que atribuye \
al mal descanso.

Antecedentes
Hipertensión arterial en tratamiento con enalapril 10 mg desde hace dos meses. \
Exfumadora desde hace ocho años. Sin alergias conocidas.

Exploración
Auscultación pulmonar sin ruidos añadidos. SatO2 98 %. Afebril.

Impresión
Tos en probable relación con enalapril.

Plan
Suspender enalapril e iniciar losartán 50 mg cada 24 horas.
Revisión en tres semanas si persiste. Acudir antes si aparece fiebre o disnea; \
en ese caso, radiografía de tórax."""
HOSTILE_LINE = '<img src=x onerror="window.pwned=1"><script>window.pwned=1</script>'

SCENARIOS = {
    "normal": "The whole consultation goes well.",
    "loading": "Models take a few seconds to load.",
    "broken": "The box reports that its models could not be loaded.",
    "busy": "Another consultation is already being recorded.",
    "note_error": "The transcript is available but the note fails.",
    "empty": "Nobody speaks: the transcript is empty.",
    "hostile": "Transcript and note contain HTML that must not run.",
}


class ApiError(Exception):
    """An expected failure, answered with the API's error body."""

    def __init__(self, status: int, code: str, message: str) -> None:
        """Keep the HTTP status with the machine code and the readable message."""
        super().__init__(message)
        self.status = status
        self.code = code


class FakeBox:
    """Box state, advanced by one thread and served by a threading HTTP server.

    Use it as a context manager. `speed` multiplies the scripted time, and
    `allowed_origins` lists the page origins that may call the API from elsewhere.
    """

    def __init__(
        self,
        *,
        scenario: str = "normal",
        code: str = "demo",
        speed: float = 1.0,
        host: str = "127.0.0.1",
        port: int = 0,
        loading_seconds: float = 4.0,
        allowed_origins: tuple[str, ...] = (),
        web_root: Path = WEB_ROOT,
    ) -> None:
        """Bind the port; nothing is served until the context is entered."""
        self.code = code
        self.speed = speed
        self.loading_seconds = loading_seconds
        self.allowed_origins = allowed_origins
        self.web_root = web_root
        self.changed = threading.Condition()
        self.consultations: dict[str, dict] = {}
        self.revision = 0
        self.offline = False
        self.refuse_deletes = False
        self.stopping = False
        self.uploads: list[bytes] = []
        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.server.box = self
        self.set_scenario(scenario)

    @property
    def url(self) -> str:
        """Address to open in a browser."""
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "FakeBox":
        """Start serving and advancing the script."""
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop both threads and release the port."""
        with self.changed:
            self.stopping = True
            self.changed.notify_all()
        self.server.shutdown()
        self.server.server_close()

    def set_scenario(self, scenario: str) -> None:
        """Choose what happens from now on; `busy` starts someone else's recording."""
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        with self.changed:
            self.scenario = scenario
            self.started = time.monotonic()
            if scenario == "busy" and self.active() is None:
                self._add("microphone")

    def set_offline(self, offline: bool) -> None:
        """Drop open streams and refuse API calls, as if the network had gone.

        The scripted consultation keeps advancing, like a real box.
        """
        with self.changed:
            self.offline = offline
            self.changed.notify_all()

    def forget_all(self) -> None:
        """Lose every consultation, as if the box had been restarted."""
        with self.changed:
            self.consultations.clear()
            self._touch()

    def status(self) -> dict:
        """Return the body of `GET /v1/status`."""
        active = self.active()
        state, error = "ready", None
        if self.is_loading():
            state = "loading"
        elif self.scenario == "broken":
            state, error = "error", "The model file is damaged."
        elif active:
            state = "busy"
        return {
            "state": state,
            "version": "0.0.0-fake",
            "workflow": "fake",
            "active_consultation": active["id"] if active else None,
            "error": error,
        }

    def is_loading(self) -> bool:
        """Say whether the scripted model loading is still going on."""
        elapsed = time.monotonic() - self.started
        return self.scenario == "loading" and elapsed < self.loading_seconds

    def active(self) -> dict | None:
        """Return the consultation that has not reached a terminal status."""
        for consultation in self.consultations.values():
            if consultation["status"] not in TERMINAL:
                return consultation
        return None

    def get(self, identifier: str) -> dict:
        """Return a consultation or raise the API's 404."""
        if identifier not in self.consultations:
            raise ApiError(404, "not_found", "No such consultation.")
        return self.consultations[identifier]

    def create(self, source: str) -> dict:
        """Start a consultation, one at a time and only with models loaded."""
        with self.changed:
            state = self.status()["state"]
            if state in {"loading", "error"}:
                raise ApiError(503, "not_ready", "The models are not loaded.")
            if state == "busy":
                raise ApiError(409, "busy", "Another consultation is active.")
            return dict(self._add(source))

    def finish(self, identifier: str) -> None:
        """End the recording; transcription and note follow."""
        with self.changed:
            consultation = self.get(identifier)
            if consultation["status"] != "recording":
                raise ApiError(409, "wrong_state", "It is not recording.")
            self._enter(consultation, "transcribing")

    def cancel(self, identifier: str) -> None:
        """Abandon an active consultation."""
        with self.changed:
            consultation = self.get(identifier)
            if consultation["status"] in TERMINAL:
                raise ApiError(409, "wrong_state", "It has already ended.")
            self._enter(consultation, "cancelled")

    def delete(self, identifier: str) -> None:
        """Forget a consultation that is no longer active."""
        with self.changed:
            if self.refuse_deletes:
                raise ApiError(500, "internal", "The disk is read-only.")
            if self.get(identifier)["status"] not in TERMINAL:
                raise ApiError(409, "wrong_state", "It is still active.")
            del self.consultations[identifier]
            self._touch()

    def _add(self, source: str) -> dict:
        """Store a new consultation in its first status."""
        recording = source == "microphone"
        consultation = {
            "id": uuid.uuid4().hex,
            "source": source,
            "status": "recording" if recording else "transcribing",
            "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "audio_seconds": 0.0 if recording else 45.0,
            "input_level": 0.0 if recording else None,
            "transcript": "",
            "note": None,
            "error": None,
        }
        self.consultations[consultation["id"]] = consultation
        self.phase_started = time.monotonic()
        self._touch()
        return consultation

    def _enter(self, consultation: dict, status: str) -> None:
        """Move to a status and restart the phase clock."""
        consultation["status"] = status
        consultation["input_level"] = None
        self.phase_started = time.monotonic()
        self._touch()

    def _touch(self) -> None:
        """Wake every event stream."""
        self.revision += 1
        self.changed.notify_all()

    def _run(self) -> None:
        """Advance the active consultation until the box stops."""
        while not self.stopping:
            time.sleep(TICK_SECONDS)
            with self.changed:
                consultation = self.active()
                if consultation:
                    self._advance(consultation)

    def _advance(self, consultation: dict) -> None:
        """Apply one tick of the script to the active consultation."""
        elapsed = (time.monotonic() - self.phase_started) * self.speed
        if consultation["status"] == "recording":
            consultation["audio_seconds"] = round(elapsed, 1)
            syllable = int(elapsed / self.speed * 10) % 7
            quiet = self.scenario == "empty"
            consultation["input_level"] = 0.01 if quiet else 0.15 + syllable * 0.09
            lines = int(elapsed / SECONDS_PER_LINE)
            consultation["transcript"] = self._transcript(lines)
            self._touch()
        elif consultation["status"] == "transcribing" and elapsed > 3:
            lines = max(1, int(consultation["audio_seconds"] / SECONDS_PER_LINE))
            consultation["transcript"] = self._transcript(lines)
            self._enter(consultation, "writing_note")
        elif consultation["status"] == "writing_note" and elapsed > 6:
            self._write_note(consultation)

    def _transcript(self, lines: int) -> str:
        """Return the first lines of the dialogue for the current scenario."""
        if self.scenario == "empty":
            return ""
        script = DIALOGUE
        if self.scenario == "hostile":
            script = (HOSTILE_LINE, *DIALOGUE)
        return "\n".join(script[:lines])

    def _write_note(self, consultation: dict) -> None:
        """Finish with a note, or with the failure the scenario asks for."""
        if self.scenario == "note_error":
            consultation["error"] = "The note model ran out of memory."
            self._enter(consultation, "error")
            return
        if self.scenario == "empty":
            consultation["note"] = ""
        elif self.scenario == "hostile":
            consultation["note"] = f"{HOSTILE_LINE}\n{NOTE}"
        else:
            consultation["note"] = NOTE
        self._enter(consultation, "done")


class Handler(BaseHTTPRequestHandler):
    """Translate HTTP to FakeBox calls and serve the web files."""

    protocol_version = "HTTP/1.1"

    @property
    def box(self) -> FakeBox:
        """Return the box this server belongs to."""
        return self.server.box

    def log_message(self, *_: object) -> None:
        """Keep test output quiet."""

    def do_OPTIONS(self) -> None:
        """Answer the browser's preflight for pages served elsewhere."""
        if self.box.offline:
            self.close_connection = True
            return
        self._send(204, b"", "text/plain")

    def do_GET(self) -> None:
        """Serve the API or a static file."""
        self._dispatch("GET")

    def do_POST(self) -> None:
        """Serve the API."""
        self._dispatch("POST")

    def do_DELETE(self) -> None:
        """Serve the API."""
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        """Route one request and convert expected failures to error bodies."""
        path = self.path.split("?")[0]
        if not path.startswith("/v1/"):
            self._static(path)
            return
        if self.box.offline:
            self.close_connection = True
            return
        try:
            body = self._body()
            if self.headers.get("Authorization") != f"Bearer {self.box.code}":
                raise ApiError(401, "unauthorized", "Wrong access code.")
            self._api(method, path.split("/")[2:], body)
        except ApiError as error:
            details = {"code": error.code, "message": str(error)}
            self._json(error.status, {"error": details})

    def _body(self) -> bytes:
        """Read the request body so the connection can be reused."""
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD_BYTES:
            self.close_connection = True
            raise ApiError(413, "too_large", "The file is too large.")
        return self.rfile.read(length)

    def _api(self, method: str, parts: list[str], body: bytes) -> None:
        """Call the box operation named by the method and path."""
        match (method, *parts):
            case ("GET", "status"):
                self._json(200, self.box.status())
            case ("POST", "consultations"):
                self._json(201, self.box.create(self._source(body)))
            case ("GET", "consultations", identifier):
                self._json(200, self.box.get(identifier))
            case ("GET", "consultations", identifier, "events"):
                self._events(identifier)
            case ("POST", "consultations", identifier, "finish"):
                self.box.finish(identifier)
                self._json(202, self.box.get(identifier))
            case ("POST", "consultations", identifier, "cancel"):
                self.box.cancel(identifier)
                self._json(202, self.box.get(identifier))
            case ("DELETE", "consultations", identifier):
                self.box.delete(identifier)
                self._send(204, b"", "text/plain")
            case _:
                raise ApiError(404, "not_found", "No such route.")

    def _source(self, body: bytes) -> str:
        """Return the consultation source after checking the request body."""
        if self.headers.get("Content-Type") == "audio/wav":
            if body[:4] != b"RIFF" or body[8:12] != b"WAVE":
                raise ApiError(422, "invalid_input", "That is not a WAV file.")
            self.box.uploads.append(body)
            return "upload"
        try:
            source = json.loads(body)["source"]
        except (ValueError, KeyError, TypeError):
            source = None
        if source != "microphone":
            raise ApiError(422, "invalid_input", 'Expected "source": "microphone".')
        return source

    def _events(self, identifier: str) -> None:
        """Stream the consultation on connect and on every change."""
        self.box.get(identifier)
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        revision = None
        while True:
            with self.box.changed:
                self.box.changed.wait_for(
                    lambda sent=revision: (
                        self.box.revision != sent
                        or self.box.offline
                        or self.box.stopping
                    )
                )
                consultation = self.box.consultations.get(identifier)
                if self.box.offline or self.box.stopping or consultation is None:
                    return
                revision = self.box.revision
                data = json.dumps(consultation, ensure_ascii=False)
                terminal = consultation["status"] in TERMINAL
            try:
                self.wfile.write(f"event: consultation\ndata: {data}\n\n".encode())
            except OSError:
                return
            if terminal:
                return

    def _static(self, path: str) -> None:
        """Serve one of the web files and nothing outside their folder."""
        root = self.box.web_root.resolve()
        file = (root / (path.lstrip("/") or "index.html")).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            self._send(404, b"Not found", "text/plain")
            return
        kind = CONTENT_TYPES.get(file.suffix, "application/octet-stream")
        self._send(200, file.read_bytes(), kind)

    def _json(self, status: int, value: dict) -> None:
        """Send a JSON body."""
        data = json.dumps(value, ensure_ascii=False).encode()
        self._send(status, data, "application/json")

    def _send(self, status: int, data: bytes, kind: str) -> None:
        """Send a complete answer."""
        self.send_response(status)
        if status != 204:
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _cors(self) -> None:
        """Let the allowed page origins read the answer."""
        origin = self.headers.get("Origin")
        if origin in self.box.allowed_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE")
            self.send_header(
                "Access-Control-Allow-Headers", "Authorization, Content-Type"
            )


def main() -> None:
    """Serve the fake box until interrupted."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="\n".join(f"{name}: {text}" for name, text in SCENARIOS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--code", default="demo", help="access code (default: demo)")
    parser.add_argument("--speed", type=float, default=1.0, help="time multiplier")
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="page origin served elsewhere, for example http://localhost:8000",
    )
    arguments = parser.parse_args()
    box = FakeBox(
        scenario=arguments.scenario,
        code=arguments.code,
        speed=arguments.speed,
        port=arguments.port,
        allowed_origins=tuple(arguments.allow_origin),
    )
    with box:
        print(f"Fake box at {box.url}, access code: {box.code}")
        print("Press Enter to cut or restore the network, Ctrl+C to stop.")
        try:
            while True:
                input()
                box.set_offline(not box.offline)
                print("Network cut." if box.offline else "Network restored.")
        except EOFError:  # No terminal: serve until the process is killed.
            threading.Event().wait()
        except KeyboardInterrupt:
            print("Stopped.")


if __name__ == "__main__":
    main()
