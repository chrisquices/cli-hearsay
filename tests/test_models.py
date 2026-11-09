"""Check the actual speech models and native runtime in dist/hearsay."""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "dist/hearsay"


class Models(unittest.TestCase):
    def test_whisper_understands_qwen_through_silero(self):
        headers = subprocess.check_output(["otool", "-l", CLI], text=True)
        notes = {name: (int(offset), int(size)) for name, offset, size in re.findall(
            r"data_owner (\S+)\s+offset (\d+)\s+size (\d+)", headers)}
        for offset, size in notes.values():
            self.assertEqual(offset % 16384, 0)
            self.assertLessEqual(offset + size, CLI.stat().st_size)

        with tempfile.TemporaryDirectory() as tmp, CLI.open("rb") as binary:
            folder = Path(tmp)
            for name in ("engine.dylib", "libmlx.dylib", "mlx.metallib"):
                offset, size = notes[name]
                binary.seek(offset)
                (folder / name).write_bytes(binary.read(size))
            driver = folder / "roundtrip"
            subprocess.run([
                "clang++", "-std=c++20", "-fobjc-arc", "-Isrc", "-isystem", ".build/deps/mlx/include",
                "tests/models.mm", folder / "engine.dylib", folder / "libmlx.dylib",
                f"-Wl,-rpath,{folder}", "-framework", "Foundation", "-framework", "Metal", "-o", driver,
            ], cwd=ROOT, check=True)
            locations = [str(n) for name in ("index", "weights", "silero") for n in notes[name]]
            result = subprocess.run([driver, CLI, *locations], text=True, stdout=subprocess.PIPE, timeout=180)

        if result.returncode == 77:
            self.skipTest("A Metal device is required for model inference")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(re.findall(r"[a-z]+", result.stdout.lower()), "hello can you hear me".split())


if __name__ == "__main__":
    unittest.main()
