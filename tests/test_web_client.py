"""Checks of the web page's files and of the fake box, without a browser."""

import http.client
import json
import re
import time
import unittest

from fake_box import WEB_ROOT, FakeBox


class WebFileTests(unittest.TestCase):
    """What must hold in the shipped files whatever the browser does."""

    def setUp(self):
        self.scripts = sorted(WEB_ROOT.rglob("*.js"))
        self.html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")

    def test_nothing_is_loaded_from_another_host(self):
        for path in [*self.scripts, *WEB_ROOT.glob("*.html"), *WEB_ROOT.glob("*.css")]:
            text = path.read_text(encoding="utf-8")
            with self.subTest(path.name):
                self.assertNotRegex(
                    text, r"(src=|href=|from |import |import\(|url\()[\"']?https?:"
                )

    def test_model_text_has_no_way_to_become_html(self):
        unsafe = r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|srcdoc"
        for path in self.scripts:
            with self.subTest(path.name):
                self.assertNotRegex(path.read_text(encoding="utf-8"), unsafe)

    def test_policy_allows_only_own_scripts_and_no_inline_code(self):
        policy = re.search(r'content="(default-src[^"]+)"', self.html).group(1)
        directives = dict(part.strip().split(" ", 1) for part in policy.split(";"))
        self.assertEqual(directives["default-src"], "'none'")
        self.assertEqual(directives["script-src"], "'self'")
        self.assertEqual(directives["style-src"], "'self'")
        self.assertNotRegex(self.html, r"\son\w+=|\sstyle=|<style|<script>")

    def test_every_imported_module_exists(self):
        for path in self.scripts:
            text = path.read_text(encoding="utf-8")
            for target in re.findall(r'(?:from|import) "(\.[^"]+)"', text):
                with self.subTest(module=path.name, target=target):
                    self.assertTrue((path.parent / target).is_file())

    def test_layers_only_use_the_ones_they_may(self):
        """The core and the components can leave this page without dragging it along."""
        allowed = {
            "core": {"core"},
            "text": {"text"},
            "components": {"components", "text"},
        }
        root = WEB_ROOT / "js"
        for layer, others in allowed.items():
            for path in (root / layer).glob("*.js"):
                text = path.read_text(encoding="utf-8")
                for target in re.findall(r'(?:from|import) "(\.[^"]+)"', text):
                    used = (path.parent / target).resolve().relative_to(root).parts[0]
                    with self.subTest(module=path.name, target=target):
                        self.assertIn(used, others)

    def test_core_and_texts_do_not_touch_the_screen(self):
        for layer in ("core", "text"):
            for path in (WEB_ROOT / "js" / layer).glob("*.js"):
                with self.subTest(path.name):
                    text = path.read_text(encoding="utf-8")
                    self.assertNotRegex(text, r"\bdocument\.|HTMLElement")

    def test_coral_is_only_for_recording(self):
        for path in [*self.scripts, *WEB_ROOT.glob("*.css")]:
            text = path.read_text(encoding="utf-8")
            for rule in re.findall(r"([^{};]+)\{[^{}]*var\(--(?:on-)?live", text):
                with self.subTest(file=path.name, rule=rule.strip()):
                    self.assertRegex(rule, r"recording|reminder|ready.*hover")


class FakeBoxTests(unittest.TestCase):
    """The fake answers as the HTTP API contract says."""

    def request(self, box, method, path, body=None, **headers):
        """Return the status and decoded body of one authorized request."""
        connection = http.client.HTTPConnection(*box.server.server_address, timeout=10)
        self.addCleanup(connection.close)
        headers = {"Authorization": "Bearer demo", **headers}
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        data = response.read()
        return response.status, json.loads(data) if data else None

    def start(self, box):
        """Start a microphone consultation."""
        body = json.dumps({"source": "microphone"})
        return self.request(box, "POST", "/v1/consultations", body)

    def test_consultation_from_recording_to_deletion(self):
        with FakeBox(speed=60) as box:
            status, created = self.start(box)
            self.assertEqual((status, created["status"]), (201, "recording"))
            path = f"/v1/consultations/{created['id']}"
            self.assertEqual(self.start(box)[0], 409)
            self.assertEqual(self.request(box, "DELETE", path)[0], 409)
            self.assertEqual(self.request(box, "GET", "/v1/status")[1]["state"], "busy")
            self.assertEqual(self.request(box, "POST", f"{path}/finish")[0], 202)
            deadline = time.monotonic() + 5
            while self.request(box, "GET", path)[1]["status"] != "done":
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.05)
            self.assertIn("losartán", self.request(box, "GET", path)[1]["note"])
            self.assertEqual(self.request(box, "DELETE", path)[0], 204)
            self.assertEqual(self.request(box, "GET", path)[0], 404)

    def test_errors_have_the_contract_shape(self):
        with FakeBox(scenario="loading", loading_seconds=60) as box:
            status, body = self.start(box)
            self.assertEqual((status, body["error"]["code"]), (503, "not_ready"))
            wrong = {"Authorization": "Bearer other"}
            status, body = self.request(box, "GET", "/v1/status", **wrong)
            self.assertEqual((status, body["error"]["code"]), (401, "unauthorized"))

    def test_a_file_that_is_not_wav_is_rejected(self):
        with FakeBox() as box:
            headers = {"Content-Type": "audio/wav"}
            path = "/v1/consultations"
            status, body = self.request(box, "POST", path, b"ID3 mp3 data", **headers)
            self.assertEqual((status, body["error"]["code"]), (422, "invalid_input"))


if __name__ == "__main__":
    unittest.main()
