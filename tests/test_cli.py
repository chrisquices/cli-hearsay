"""Exercise the signed command line without loading models or opening audio devices."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave


CLI = Path(__file__).resolve().parents[1] / "dist/hearsay"


class Startup(unittest.TestCase):
    def reject(self, message, *args):
        result = subprocess.run([CLI, *args], input="", capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 1, result)
        self.assertEqual(result.stdout, "", "Invalid input should fail before loading the engine")
        self.assertRegex(result.stderr, message)

    def test_help_leaves_the_engine_off(self):
        result = subprocess.run([CLI, "--help"], capture_output=True, text=True, timeout=60)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--save-audio DIR", result.stdout)
        self.assertNotIn('"event":"loading"', result.stdout)

    def test_invalid_options_fail_before_warmup(self):
        for flag, values in {
            "--language": ["", "xx", "english"],
            "--interrupt": ["yes", "1"],
            "--temperature": ["-0.01", "1.51", "nan", "inf", "1.0junk"],
            "--silence-ms": ["-1", "0", "1.5", "2147483648"],
            "--save-audio": ["", "   "],
        }.items():
            for value in values:
                with self.subTest(flag=flag, value=value):
                    self.reject(flag, flag, value)
        self.reject("Unknown option", "speak", "Hello")
        self.reject("Missing value", "--save-audio")
        self.reject("Missing value", "--save-audio", "--language", "en")

    def test_failed_startup_does_not_create_the_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "voice clips"
            self.reject("Duplicate option", "--save-audio", folder, "--save-audio", folder)
            self.reject("--language", "--save-audio", folder, "--language", "xx")
            self.assertFalse(folder.exists())

    def test_save_directory_cannot_replace_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "keep"
            path.write_bytes(b"keep this file")
            self.reject("writable directory", "--save-audio", path)
            self.assertEqual(path.read_bytes(), b"keep this file")

    def test_rejects_unusable_reference_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice.wav"
            self.reject(r"only \.mp3 and \.wav", "--reference-voice", path.with_suffix(".aac"))
            self.reject("readable file", "--reference-voice", path)
            for frames, reason in [(160, "too short"), (16000, "silence only")]:
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 16000, 0, "NONE", ""))
                    audio.writeframes(bytes(frames * 2))
                self.reject(reason, "--reference-voice", path)
            disguised = path.rename(path.with_suffix(".mp3"))
            # Some Core Audio versions reject the file before reporting its format.
            self.reject("Cannot decode the reference voice|contents must match", "--reference-voice", disguised)


if __name__ == "__main__":
    unittest.main()
