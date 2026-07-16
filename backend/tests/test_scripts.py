import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class ServeScriptTests(unittest.TestCase):
    def test_prefers_network_volume_source_over_installed_package(self) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        serve_script = backend_root / "scripts" / "serve.sh"

        with tempfile.TemporaryDirectory() as temp_dir:
            venv_bin = Path(temp_dir) / "venv" / "bin"
            venv_bin.mkdir(parents=True)
            fake_python = venv_bin / "python"
            fake_python.write_text(
                "#!/bin/sh\n"
                "printf '%s\\n' \"$PYTHONPATH\" \"$*\"\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o700)

            app_dir = "/runpod-volume/talkie-jspace-backend"
            env = {
                **os.environ,
                "APP_DIR": app_dir,
                "VENV_DIR": str(venv_bin.parent),
                "PYTHONPATH": "/older/site-packages",
            }
            result = subprocess.run(
                ["bash", str(serve_script)],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )

        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], f"{app_dir}:/older/site-packages")
        self.assertEqual(lines[1], "-m talkie_jspace.worker")


if __name__ == "__main__":
    unittest.main()
