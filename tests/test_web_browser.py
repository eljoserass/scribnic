"""The web page in a real browser against the fake box.

Playwright is not a dependency of Scribnic; without it these tests are skipped:

    uvx playwright install chromium-headless-shell
    uv run --no-project --with playwright python -m unittest discover \
        -s tests -p "test_web_*.py" -v
"""

import functools
import re
import threading
import unittest
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from fake_box import HOSTILE_LINE, NOTE, WEB_ROOT, FakeBox

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    sync_playwright = None

LOGIC = Path(__file__).with_name("web_logic.js")
# A name that is not localhost, so the page is as restricted as on http://<box-ip>.
LAN_HOST = "box.test"


@unittest.skipIf(sync_playwright is None, "Playwright is not installed")
class BrowserTests(unittest.TestCase):
    """One browser for the class; a new profile, page, and box for each test."""

    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        rule = f"--host-resolver-rules=MAP {LAN_HOST} 127.0.0.1"
        cls.browser = cls.playwright.chromium.launch(args=[rule])
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(locale="es-ES")
        self.context.set_default_timeout(10_000)
        self.addCleanup(self.context.close)
        self.complaints = []
        self.page = self.open_tab()

    def open_tab(self):
        """Open a tab that records script errors and policy violations."""
        page = self.context.new_page()
        page.on("pageerror", lambda error: self.complaints.append(str(error)))

        def on_console(message):
            expected = "Failed to load resource" in message.text
            if message.type == "error" and not expected:
                self.complaints.append(message.text)

        page.on("console", on_console)
        return page

    def tearDown(self):
        self.assertEqual(self.complaints, [])

    def box(self, scenario="normal", *, speed=20.0, **options):
        """Start a fake box that stops with the test."""
        box = FakeBox(scenario=scenario, speed=speed, **options)
        box.__enter__()
        self.addCleanup(box.__exit__)
        return box

    def address(self, box):
        """Return the box address as another computer would type it."""
        return box.url.replace("127.0.0.1", LAN_HOST)

    def connect(self, box, code="demo"):
        """Open the page from the box and submit the access code."""
        self.page.goto(self.address(box))
        self.page.get_by_label("Código de acceso").fill(code)
        self.button("Conectar").click()

    def button(self, name):
        """Return a button of the page by its exact name."""
        return self.page.get_by_role("button", name=name, exact=True)

    def lines(self):
        """Return the paragraphs of the transcript."""
        return self.page.locator(".lines:not(.empty) p")

    def note(self):
        """Return the note's text area."""
        return self.page.get_by_role("textbox", name="Nota")

    def record_until_note(self, box):
        """Go through a whole recording to the editable note."""
        self.connect(box)
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        self.button("Terminar").click()
        expect(self.note()).to_be_visible()

    def test_logic(self):
        self.page.route(
            "**/web_logic.js",
            lambda route: route.fulfill(path=LOGIC, content_type="text/javascript"),
        )
        self.page.goto(self.box().url)
        script = "import('/web_logic.js').then((module) => module.run())"
        outcome = self.page.evaluate(script)
        self.assertEqual(outcome["failures"], [])
        self.assertGreater(outcome["count"], 10)

    def test_whole_consultation(self):
        box = self.box()
        self.connect(box, code="wrong")
        expect(self.page.get_by_role("alert")).to_contain_text("no es correcto")
        self.page.get_by_label("Código de acceso").fill("demo")
        self.button("Conectar").click()
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        self.assertRegex(self.page.title(), r"^Grabando \d\d:\d\d$")
        self.button("Terminar").click()
        writing = self.page.get_by_role("main").get_by_text("Redactando la nota")
        expect(writing).to_be_visible()
        expect(self.note()).to_have_value(NOTE)
        self.assertEqual(self.page.title(), "Scribnic")

        # Typing is stored at once: no waiting between the last key and the reload.
        self.note().press("Control+End")
        self.note().press_sequentially(" Añadido por mí.")
        self.page.reload()
        expect(self.note()).to_have_value(f"{NOTE} Añadido por mí.")

        self.button("Firmar nota").click()
        expect(self.page.get_by_text("Firmada el")).to_be_visible()
        expect(self.note()).to_have_count(0)
        self.page.reload()
        expect(self.page.locator(".signed-text")).to_contain_text("Añadido por mí.")
        with self.page.expect_download() as download:
            self.button("Descargar").click()
        self.assertRegex(download.value.suggested_filename, r"^nota-[\d-]{15}\.txt$")
        saved = Path(download.value.path()).read_text(encoding="utf-8")
        self.assertEqual(saved, f"{NOTE} Añadido por mí.")

        self.button("Reabrir para editar").click()
        expect(self.note()).to_have_value(f"{NOTE} Añadido por mí.")
        expect(self.page.get_by_text("Se reabrió una versión firmada")).to_be_visible()

        # The box was only a stop on the way: nobody had to delete its copy.
        expect(self.page.get_by_text("El box ya no tiene")).to_be_visible()
        self.assertEqual(box.consultations, {})
        self.button("Borrar de aquí").click()
        self.button("Borrar la consulta").click()
        expect(self.page.get_by_text("Hoy no hay consultas")).to_be_visible()

    def test_copy_works_without_the_clipboard_api(self):
        self.record_until_note(self.box())
        self.assertFalse(self.page.evaluate("Boolean(navigator.clipboard)"))
        self.button("Firmar nota").click()
        self.button("Copiar nota").click()
        expect(self.page.get_by_text("Nota copiada.")).to_be_visible()
        # Paste into the page itself to read the clipboard back.
        self.page.evaluate(
            "document.body.append(Object.assign("
            "document.createElement('textarea'), {id: 'paste'}))"
        )
        self.page.locator("#paste").press("Control+V")
        expect(self.page.locator("#paste")).to_have_value(NOTE)

    def test_reload_during_a_recording(self):
        box = self.box(speed=5)
        self.connect(box)
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        self.page.reload()
        expect(self.button("Terminar")).to_be_enabled()
        count = self.lines().count()
        expect(self.lines().nth(count)).to_be_visible()

        # From the list too, and without starting anything else on the box.
        self.page.goto("about:blank")
        self.page.goto(self.address(box))
        expect(self.button("Terminar")).to_be_enabled()
        self.assertEqual(len(box.consultations), 1)

        # Leaving on purpose is respected, and the recording stays visible.
        self.page.get_by_role("link", name="Todas las consultas").click()
        expect(self.page.locator(".reminder")).to_contain_text("Grabando")
        expect(self.button("Grabar")).to_be_disabled()
        self.page.get_by_role("link", name="Volver a la consulta").click()
        expect(self.button("Terminar")).to_be_enabled()

    def test_connection_lost_while_recording(self):
        box = self.box(speed=5)
        self.connect(box)
        self.button("Grabar").click()
        expect(self.lines()).to_have_count(1)
        box.set_offline(True)
        notice = self.page.get_by_text("El box sigue grabando.")
        expect(notice).to_be_visible()
        expect(self.button("Terminar")).to_be_disabled()
        expect(self.lines()).not_to_have_count(0)
        self.page.reload()
        expect(notice).to_be_visible()
        expect(self.lines()).not_to_have_count(0)
        self.page.wait_for_timeout(1500)
        box.set_offline(False)
        expect(notice).to_be_hidden()
        # The text spoken during the cut is there.
        expect(self.lines().nth(2)).to_be_visible()
        self.button("Terminar").click()
        expect(self.note()).to_have_value(NOTE)

    def test_recording_left_on_another_box(self):
        box = self.box()
        self.connect(box)
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        self.page.get_by_role("link", name="Conexión").click()
        self.button("Olvidar dirección y código").click()
        self.page.get_by_role("link", name="Grabando").first.click()
        expect(self.page.get_by_text("no está conectada a él")).to_be_visible()
        self.button("Borrar de aquí").click()
        self.button("Borrar la consulta").click()
        expect(self.page.get_by_text("Hoy no hay consultas")).to_be_visible()
        self.assertIsNotNone(box.active())

    def test_box_restarted_while_recording(self):
        box = self.box()
        self.connect(box)
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        box.forget_all()
        expect(self.page.get_by_text("El box ha perdido esta consulta")).to_be_visible()
        expect(self.lines()).not_to_have_count(0)
        expect(self.note()).to_be_editable()

    def test_cancel_asks_first(self):
        box = self.box()
        self.connect(box)
        self.button("Grabar").click()
        self.button("Cancelar").click()
        self.button("Seguir").click()
        expect(self.button("Terminar")).to_be_enabled()
        self.button("Cancelar").click()
        self.button("Descartar").click()
        expect(self.page.get_by_text("Consulta cancelada")).to_be_visible()
        self.assertIsNone(box.active())

    def test_html_from_the_models_is_only_text(self):
        self.record_until_note(self.box("hostile"))
        expect(self.lines().first).to_have_text(HOSTILE_LINE)
        self.button("Firmar nota").click()
        expect(self.page.locator(".signed-text")).to_contain_text(HOSTILE_LINE)
        expect(self.page.locator(".rows .words")).to_contain_text("<img src=x")
        self.assertEqual(
            self.page.locator(
                "scribnic-transcript img, scribnic-note img, "
                "scribnic-consultations img, #app script"
            ).count(),
            0,
        )
        self.assertFalse(self.page.evaluate("'pwned' in window"))

    def test_failed_note_leaves_the_transcript(self):
        self.record_until_note(self.box("note_error"))
        expect(self.page.get_by_text("La nota ha fallado")).to_be_visible()
        expect(self.page.get_by_text("ran out of memory")).to_be_visible()
        expect(self.lines()).not_to_have_count(0)
        expect(self.button("Firmar nota")).to_be_disabled()
        self.note().fill("Escrita a mano")
        self.button("Firmar nota").click()
        expect(self.page.locator(".signed-text")).to_have_text("Escrita a mano")

    def test_empty_transcript(self):
        self.connect(self.box("empty", speed=40))
        self.button("Grabar").click()
        expect(self.page.get_by_text("Aún no hay texto")).to_be_visible()
        self.button("Terminar").click()
        expect(self.page.get_by_text("no ha reconocido ninguna voz")).to_be_visible()

    def test_loading_then_ready(self):
        self.connect(self.box("loading", loading_seconds=2))
        expect(self.page.get_by_text("Puede tardar unos minutos")).to_be_visible()
        expect(self.button("Grabar")).to_be_disabled()
        expect(self.button("Grabar")).to_be_enabled()

    def test_models_that_cannot_load(self):
        self.connect(self.box("broken"))
        expect(self.page.get_by_text("The model file is damaged")).to_be_visible()
        expect(self.button("Grabar")).to_be_disabled()

    def test_busy_with_a_consultation_started_elsewhere(self):
        self.connect(self.box("busy"))
        expect(self.page.get_by_text("no se empezó en este navegador")).to_be_visible()
        expect(self.button("Grabar")).to_be_disabled()
        self.button("Abrir esa consulta").click()
        expect(self.button("Terminar")).to_be_enabled()

    def test_saved_notes_work_without_the_box(self):
        box = self.box()
        self.record_until_note(box)
        box.set_offline(True)
        self.page.get_by_role("link", name="Nueva consulta").click()
        expect(self.page.get_by_text("El box no responde")).to_be_visible()
        self.page.get_by_role("link", name="Por firmar").click()
        self.note().fill("Sin red")
        self.button("Firmar nota").click()
        expect(self.page.get_by_text("Firmada el")).to_be_visible()

    def test_upload(self):
        box = self.box()
        self.connect(box)
        audio = BytesIO()
        with wave.open(audio, "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(16_000)
            file.writeframes(bytes(32_000))
        expect(self.button("Subir WAV")).to_be_enabled()
        picker = self.page.locator("input[type=file]")
        upload = {"name": "a.wav", "mimeType": "audio/wav", "buffer": b"not a wav"}
        picker.set_input_files(upload)
        expect(self.page.get_by_text("Tiene que ser un WAV")).to_be_visible()
        picker.set_input_files({**upload, "buffer": audio.getvalue()})
        expect(self.note()).to_have_value(NOTE)
        self.assertEqual(box.uploads, [audio.getvalue()])

    def test_two_tabs_share_the_note(self):
        box = self.box()
        self.record_until_note(box)
        other = self.open_tab()
        other.goto(self.page.url)
        expect(other.get_by_role("textbox", name="Nota")).to_have_value(NOTE)
        self.note().fill("Desde la primera")
        expect(other.get_by_role("textbox")).to_have_value("Desde la primera")
        self.button("Firmar nota").click()
        expect(other.get_by_text("Firmada el")).to_be_visible()

    def test_two_tabs_watch_the_same_end(self):
        """The slower tab must not take the box's empty answer for a loss."""
        box = self.box()
        self.connect(box)
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        other = self.open_tab()
        other.goto(self.page.url)
        expect(other.get_by_role("button", name="Terminar")).to_be_enabled()
        self.button("Terminar").click()
        for tab in (self.page, other):
            expect(tab.get_by_role("textbox", name="Nota")).to_have_value(NOTE)
            expect(tab.get_by_text("El box ya no tiene")).to_be_visible()
            expect(tab.get_by_text("ha perdido esta consulta")).to_have_count(0)
        self.assertEqual(box.consultations, {})

    def test_box_keeps_its_copy_until_it_can_be_collected(self):
        """A deletion that fails is tried again, also after a reload."""
        box = self.box()
        box.refuse_deletes = True
        self.record_until_note(box)
        waiting = self.page.get_by_text("Se borrarán en cuanto esta página")
        expect(waiting).to_be_visible()
        self.page.reload()
        expect(waiting).to_be_visible()
        self.assertEqual(len(box.consultations), 1)
        box.refuse_deletes = False
        expect(self.page.get_by_text("El box ya no tiene")).to_be_visible()
        self.assertEqual(box.consultations, {})
        expect(self.note()).to_have_value(NOTE)

    def test_nothing_is_deleted_that_the_browser_could_not_store(self):
        """With a full disk the box's copy is the only one, so it stays."""
        box = self.box()
        self.connect(box)
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        self.page.evaluate(
            "() => { IDBObjectStore.prototype.put = () => {"
            " throw new DOMException('full', 'QuotaExceededError'); }; }"
        )
        self.button("Terminar").click()
        expect(self.note()).to_have_value(NOTE)
        # Longer than the page's status poll, which is when it collects.
        self.page.wait_for_timeout(4000)
        self.assertEqual(len(box.consultations), 1)
        self.assertTrue(self.complaints)
        self.complaints.clear()

        # A new page starts with working storage and takes it then.
        self.page.reload()
        expect(self.page.get_by_text("El box ya no tiene")).to_be_visible()
        expect(self.note()).to_have_value(NOTE)
        self.assertEqual(box.consultations, {})

    def test_page_served_by_the_clinicians_computer(self):
        class Quiet(SimpleHTTPRequestHandler):
            def log_message(self, *_):
                pass

        handler = functools.partial(Quiet, directory=WEB_ROOT)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"

        self.page.goto(origin)
        expect(self.page.get_by_label("Dirección del box")).to_have_value(origin)
        self.page.get_by_label("Código de acceso").fill("demo")
        self.button("Conectar").click()
        expect(self.page.get_by_role("alert")).to_contain_text("no es un box")

        box = self.box(allowed_origins=(origin,))
        typed = re.sub("^http://", "", self.address(box))
        self.page.get_by_label("Dirección del box").fill(typed)
        self.button("Conectar").click()
        self.button("Grabar").click()
        expect(self.lines()).not_to_have_count(0)
        self.button("Terminar").click()
        expect(self.note()).to_have_value(NOTE)

    def test_whole_flow_with_the_keyboard(self):
        self.connect(self.box())
        expect(self.button("Grabar")).to_be_enabled()
        for name in ("Grabar", "Terminar", "Firmar nota"):
            expect(self.button(name)).to_be_enabled()
            for _ in range(15):
                if self.button(name).evaluate(
                    "e => e === e.getRootNode().activeElement"
                ):
                    break
                self.page.keyboard.press("Tab")
            self.page.keyboard.press("Enter")
        expect(self.page.get_by_text("Firmada el")).to_be_visible()


if __name__ == "__main__":
    unittest.main()
