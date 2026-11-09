"""Drive the JSON session on a Mac with no GPU, microphone or speaker access."""
from array import array
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build import CXX, LAME, MLX, ORT


class Session(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.exe = Path(build.name) / "session"
        subprocess.run([
            *CXX, "-Isrc", "tests/session.mm", "src/session.mm", "src/mp3.mm", "src/vad.cpp",
            ORT / "lib/libonnxruntime.a", LAME / "libmp3lame/.libs/libmp3lame.a",
            "-L", MLX / "lib", "-lmlx", f"-Wl,-rpath,{MLX / 'lib'}",
            "-framework", "Foundation", "-framework", "AVFoundation", "-framework", "AVFAudio",
            "-framework", "CoreML", "-framework", "Accelerate", "-framework", "CoreFoundation",
            "-framework", "CoreVideo", "-o", cls.exe,
        ], cwd=ROOT, check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clips = Path(tmp.name).resolve() / "Voice Clips"
        self.clips.mkdir()

    def launch(self, save=True, stall=False):
        args = [self.exe, self.clips] if save else [self.exe]
        env = dict(os.environ, HEARSAY_TEST_STALL_PLAYER="1") if stall else None
        self.proc = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env=env, bufsize=0)
        self.addCleanup(self.close)
        self.event("ready")

    def close(self):
        self.proc.stdin.close()
        try:
            self.assertEqual(self.proc.wait(timeout=5), 0)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()

    def send(self, op, **args):
        self.proc.stdin.write(json.dumps(dict(op=op, **args)).encode() + b"\n")

    def event(self, name, turn=None):
        readable, _, _ = select.select([self.proc.stdout], [], [], 5)
        self.assertTrue(readable, f"Timeout waiting for {name}")
        line = self.proc.stdout.readline()
        self.assertTrue(line, f"Session exited before {name}")
        event = json.loads(line)
        self.assertEqual(event["event"], name, event)
        if turn is not None:
            self.assertEqual(event["turn"], turn, event)
        return event

    def phrase(self, turn, text="low", streamed=False):
        self.send("speak", text=text, **({"turn": turn} if streamed else {}))
        self.event("generating", turn)
        self.event("speaking", turn)
        self.event("generation_finished", turn)

    def test_default_playback_has_no_file_or_path(self):
        self.launch(save=False)
        self.phrase(1)

        event = self.event("playback_finished", 1)
        self.assertNotIn("audio_path", event)
        self.assertEqual(event["audio_ms"], 240)
        self.assertEqual(list(self.clips.iterdir()), [])

    def test_streamed_phrases_make_one_decodable_mp3_in_order(self):
        self.launch()
        self.phrase(7, streamed=True)
        self.assertEqual(list(self.clips.iterdir()), [])
        self.send("speak", turn=7, text="high")
        self.send("finish", turn=7)
        self.event("generating", 7)
        self.event("generation_finished", 7)

        finished = self.event("playback_finished", 7)
        self.assertEqual(finished["audio_ms"], 480)
        path = Path(finished["audio_path"])
        self.assertEqual(path.parent, self.clips)
        self.assertEqual(path.suffix, ".mp3")
        self.assertEqual(list(self.clips.iterdir()), [path])
        decoded = path.with_suffix(".wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", path, decoded],
                       check=True, timeout=15)
        with wave.open(str(decoded), "rb") as audio:
            self.assertEqual(audio.getframerate(), 24000)
            self.assertEqual(audio.getnchannels(), 1)
            self.assertEqual(audio.getnframes(), 11520)
            for hz in [440, 880]:
                samples = array("h", audio.readframes(5760))
                crossings = sum(a < 0 <= b for a, b in zip(samples, samples[1:]))
                self.assertAlmostEqual(crossings, hz * 0.24, delta=3)

    def test_cancelled_turns_leave_no_audio_and_cannot_be_reopened(self):
        self.launch()
        for turn, command in [(2, "interrupt"), (3, "stop")]:
            self.phrase(turn, streamed=True)
            self.send(command)
            self.event("interrupted", turn)
            if command == "stop":
                self.event("idle")
            self.send("speak", turn=turn, text="stale")
            self.assertIn("closed", self.event("error", turn)["message"])

        self.phrase(4)
        completed = self.event("playback_finished", 4)
        self.send("quit")
        self.event("shutdown")
        self.assertEqual(list(self.clips.iterdir()), [Path(completed["audio_path"])])

    def test_only_a_matching_turn_can_finish_a_streamed_reply(self):
        self.launch(save=False)
        self.phrase(7, streamed=True)
        self.send("finish")
        self.assertIn("turn", self.event("error")["message"])
        self.send("finish", turn=6)
        self.event("error", 6)

        self.send("speak", turn=7, text="high")
        self.send("finish", turn=7)
        self.event("generating", 7)
        self.event("generation_finished", 7)
        self.assertEqual(self.event("playback_finished", 7)["audio_ms"], 480)

    def test_save_failure_keeps_session_usable(self):
        self.launch()
        self.clips.rmdir()
        self.phrase(1)
        self.assertIn("save MP3", self.event("error", 1)["message"])
        self.assertNotIn("audio_path", self.event("playback_finished", 1))

        self.clips.mkdir()
        self.phrase(2)
        path = self.event("playback_finished", 2)["audio_path"]
        self.assertTrue(Path(path).is_file())

    def test_quit_with_a_full_playback_queue_discards_the_reply(self):
        self.launch(stall=True)
        # Two buffers per phrase. Fill all 32 slots before requesting another.
        self.phrase(1, streamed=True)
        for _ in range(15):
            self.send("speak", turn=1, text="low")
            self.event("generating", 1)
            self.event("generation_finished", 1)
        self.send("speak", turn=1, text="high")
        self.event("generating", 1)
        self.send("quit")

        self.event("shutdown")
        self.assertEqual(list(self.clips.iterdir()), [])

    def test_bad_json_and_invalid_turns_do_not_end_the_session(self):
        self.launch()
        self.proc.stdin.write(b"{\n" + b"x" * 65537 + b"\n")
        self.event("error")
        self.assertIn("65536", self.event("error")["message"])
        for turn in [True, 0, -1, 1.5, "2", None, 2**53]:
            self.send("speak", text="invalid", turn=turn)
            self.assertIn("positive integer", self.event("error")["message"])
        self.send("speak", text="text", output="test.mp3")
        self.assertIn("Unexpected field", self.event("error")["message"])
        self.send("stop")
        self.event("idle")
        self.assertEqual(list(self.clips.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
