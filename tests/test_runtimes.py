"""Native server startup, reuse, provenance and cleanup without real models."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scribnic.config import RuntimeConfig, load_workflow
from scribnic.downloads import PreparedStep, _select_asset, prepare_binary
from scribnic.runtimes import LlamaServer, WhisperServer
from scribnic.runtimes.server import default_threads


class FakeProcess:
    def __init__(self, *args, **kwargs):
        self.pid = 12345
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def wait(self, timeout):
        return self.returncode


def prepared(root: Path) -> PreparedStep:
    executable = root / "server"
    executable.write_bytes(b"fake server")
    return PreparedStep(root, root / "model", executable, root / "vad.bin")


class NativeServerTests(unittest.TestCase):
    def test_whisper_server_reuses_a_ready_model_and_binds_loopback(self):
        runtime = load_workflow("whisper_bonsai").steps[0].runtime
        with tempfile.TemporaryDirectory() as directory:
            server = WhisperServer(runtime, prepared(Path(directory)))
            with patch(
                "scribnic.runtimes.server.subprocess.Popen", side_effect=FakeProcess
            ) as launch:
                with patch("scribnic.runtimes.server._health", return_value=True):
                    first = server.start()
                    self.assertEqual(server.start(), first)
                process = server.process
                server.close()
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(
                server.command[server.command.index("--host") + 1], "127.0.0.1"
            )
            self.assertIn("/v1/audio/transcriptions", server.command)
            self.assertIn("--vad-model", server.command)
            self.assertTrue(process.terminated)
            self.assertTrue(server._log is None)

    def test_interrupted_startup_terminates_its_process(self):
        runtime = load_workflow("whisper_bonsai").steps[0].runtime
        with tempfile.TemporaryDirectory() as directory:
            server = WhisperServer(runtime, prepared(Path(directory)))
            with patch(
                "scribnic.runtimes.server.subprocess.Popen", side_effect=FakeProcess
            ):
                with patch(
                    "scribnic.runtimes.server._health", side_effect=KeyboardInterrupt
                ):
                    with self.assertRaises(KeyboardInterrupt):
                        server.start()
            self.assertTrue(server.process.terminated)
            self.assertIsNone(server._log)

    def test_prism_is_explicit_without_changing_the_llama_http_engine(self):
        runtime = load_workflow("bonsai_note").steps[0].runtime
        self.assertEqual(runtime.name, "llama_cpp_prism")
        self.assertEqual(runtime.engine, "llama_cpp")
        with tempfile.TemporaryDirectory() as directory:
            server = LlamaServer(runtime, prepared(Path(directory)), "bonsai")
            server.command = server._command(1234)
            metadata = server.metadata()
        self.assertEqual(metadata["distribution"], "prism")
        self.assertEqual(len(metadata["binary_sha256"]), 64)
        self.assertIn("--metrics", server.command)

    def test_linux_arm64_gets_an_engine_its_glibc_can_run(self) -> None:
        """Both llama.cpp distributions fall back to source on an older Linux."""
        prebuilt, source = "bin-ubuntu-arm64.tar.gz", "codeload.github.com"
        cases = (("glibc", "2.39", prebuilt), ("glibc", "2.38", prebuilt))
        cases += (("glibc", "2.36", source), ("glibc", "2.4", source))
        for workflow in ("bonsai_note", "qwen35_2b_q8_0_note"):
            runtime = load_workflow(workflow).steps[0].runtime
            for library, version, expected in cases:
                with self.subTest(runtime=runtime.name, glibc=version):
                    asset = self.select(runtime, "aarch64", (library, version))
                    self.assertIn(expected, asset["url"])

    def test_unknown_processor_builds_from_source(self) -> None:
        """A Linux without a prebuilt archive compiles instead of stopping."""
        runtime = load_workflow("bonsai_note").steps[0].runtime
        asset = self.select(runtime, "riscv64", ("glibc", "2.41"))
        self.assertEqual(asset["build_target"], "llama-server")

    def test_old_glibc_without_source_says_what_to_do(self) -> None:
        """The error names both versions and the setting that solves it."""
        archive = {"url": "x", "sha256": "x", "binary": "x", "min_glibc": "2.38"}
        runtime = RuntimeConfig("engine", "llama_cpp", {}, {"linux-arm64": archive})
        with self.assertRaisesRegex(ValueError, "2.38.*2.36.*runtime_settings.binary"):
            self.select(runtime, "aarch64", ("glibc", "2.36"))

    def test_source_asset_is_built_with_its_own_options(self) -> None:
        """The build reads the asset, since the runtime's archives need no build."""
        runtime = load_workflow("bonsai_note").steps[0].runtime
        source = runtime.assets["linux-source"]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scribnic.downloads._select_asset", return_value=source),
            patch("scribnic.downloads.download_file"),
            patch("scribnic.downloads._extract_archive"),
            patch("scribnic.downloads.shutil.which", return_value="cmake"),
            patch("scribnic.downloads.subprocess.run") as run,
        ):
            release = Path(directory, "runtimes/llama-cpp", runtime.settings["release"])
            binary = release / source["binary"]

            def compile_target(command: list[str], **options: object) -> None:
                """Produce the binary only when the build step names its target."""
                if "llama-server" in command:
                    binary.parent.mkdir(parents=True)
                    binary.touch()

            release.mkdir(parents=True)
            run.side_effect = compile_target
            self.assertEqual(prepare_binary(runtime, Path(directory), True), binary)
        configure = run.call_args_list[0].args[0]
        self.assertIn("-DBUILD_SHARED_LIBS=OFF", configure)
        self.assertIn(str(release / source["source_root"]), configure)

    def test_mixed_processor_only_uses_its_fast_cores(self) -> None:
        """Slow cores are left out; equal or unknown cores keep the usual count."""
        rk3588 = [414] * 4 + [1024, 1024, 1002, 1002]
        cases = ((rk3588, 4), ([1024] * 8, 6), ([], 6), ([400] * 2 + [1024] * 8, 6))
        for capacities, expected in cases:
            with (
                self.subTest(capacities=capacities),
                tempfile.TemporaryDirectory() as directory,
            ):
                for number, capacity in enumerate(capacities):
                    core = Path(directory, f"cpu{number}")
                    core.mkdir()
                    (core / "cpu_capacity").write_text(f"{capacity}\n")
                self.assertEqual(default_threads(Path(directory)), expected)

    @staticmethod
    def select(
        runtime: RuntimeConfig, machine: str, libc: tuple[str, str]
    ) -> dict[str, object]:
        """Choose an engine as a Linux with that processor and C library would."""
        with (
            patch("platform.system", return_value="Linux"),
            patch("platform.machine", return_value=machine),
            patch("platform.libc_ver", return_value=libc),
        ):
            return _select_asset(runtime)


if __name__ == "__main__":
    unittest.main()
