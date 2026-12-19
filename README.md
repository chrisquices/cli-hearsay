<br />
<div align="center">
    <img src="./src/img/logo.svg" alt="HearSay" height="100">
</div>

<h1 align="center">HearSay</h1>

<p align="center">
    A standalone command-line tool that transcribes speech and reads text aloud locally on your Mac.
    <br />
    <br />
    <br />
    <a href="https://isocpp.org/">
        <img height="32" src="https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++" />
    </a>
    <a href="https://onnxruntime.ai/">
        <img height="32" src="https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" />
    </a>
    <a href="https://ml-explore.github.io/mlx/">
        <img height="32" src="https://img.shields.io/badge/MLX-111111?style=for-the-badge&logo=apple&logoColor=white" alt="MLX" />
    </a>
    <a href="https://developer.apple.com/metal/">
        <img height="32" src="https://img.shields.io/badge/Metal-111111?style=for-the-badge&logo=apple&logoColor=white" alt="Metal" />
    </a>
</p>

---

## Overview

HearSay runs offline as a single executable. Start it once and send JSON commands from a terminal or another application. The models stay loaded between turns.

Silero detects speech and interruptions. Whisper Large V3 Turbo (8-bit) transcribes your voice. Your application supplies the reply text, and Qwen3-TTS 0.6B (FP16 talker) reads it aloud. HearSay makes no network requests.

### Supported formats

| Input or output | Format |
| --- | --- |
| Commands and events | UTF-8 JSON Lines, one object per line |
| Live audio | Default macOS microphone and speakers |
| Optional reference voice | Local MP3 or WAV |
| Optional saved replies | MP3, 24 kHz mono, 96 kbps |

---

## Requirements

### Running HearSay

- A Mac with Apple silicon (`arm64`) running macOS 14 or later
- About 3.58 GB of disk space for the executable and 200 MB of temporary space during startup
- Microphone permission if you want to transcribe speech

### Building from source

To [build the binary](#building-the-binary), you also need Xcode Command Line Tools, Python 3.11 or later with `pip` and `venv`, internet access for the initial downloads and about 12 GB free for a clean build.

---

## Download

Download both parts of the [latest release](https://github.com/chrisquices/cli-hearsay/releases/latest) to the same folder.

[Download part 1](https://github.com/chrisquices/cli-hearsay/releases/latest/download/hearsay.zip.001) · [Download part 2](https://github.com/chrisquices/cli-hearsay/releases/latest/download/hearsay.zip.002)

Open Terminal in that folder and run the following command to extract `hearsay` on macOS.

```bash
cat hearsay.zip.001 hearsay.zip.002 | /usr/bin/tar -xf - && chmod +x hearsay
```

You can now move or symlink `hearsay` and delete both ZIP parts. The executable includes the models, speech runtimes and MP3 encoder. It is ad hoc signed and has no Apple notarization.

At startup, HearSay maps the model weights directly from the executable. It extracts native libraries and Metal shaders into a private temporary directory and removes them after warm-up. The first launch can take longer while macOS checks the executable.

---

## Usage

Open a terminal in `dist/` or wherever you copied `hearsay`. Pick one startup command.

```bash
./hearsay
./hearsay --reference-voice "/path/to/voice.wav"
./hearsay --save-audio "$HOME/Downloads/HearSay"
```

Wait for the `ready` event. To try speech with the microphone off, paste this line and press Return.

```json
{"op":"speak","text":"You've got mail."}
```

### Saving replies

Add `--save-audio DIR` at startup to save each completed reply in the specified folder. HearSay creates the folder if needed. The same `speak` command plays the reply and saves one uniquely named MP3. All phrases in a streamed turn share one file.

Encoding and file writes run in the background. Once the file is ready, `playback_finished` includes its absolute `audio_path`. If saving fails, HearSay reports an `error` and still sends `playback_finished` without a path.

HearSay discards interrupted replies and never saves microphone input. Omit the flag to skip MP3 encoding and saving entirely.

### Conversation

For conversation, send `{"op":"start"}`. Approve the microphone prompt if it appears. Wait for `listening`, speak, then pause. Use the `turn` from `transcript_final` in your response. For example, if the turn is 2, send

```jsonl
{"op":"speak","turn":2,"text":"I heard you."}
{"op":"speak","turn":2,"text":"What would you like to do next?"}
{"op":"finish","turn":2}
```

Send complete, speakable phrases as they arrive. Each phrase starts a new synthesis pass. Keep stdin open until playback finishes. Typing `{"op":"interrupt"}` discards the current reply. Use `{"op":"stop"}` to close the microphone and stop playback while keeping the models warm. Use `{"op":"quit"}`, Ctrl-C or EOF to exit.

### Parameters

| Flag | Default | Accepted values |
| --- | --- | --- |
| `--reference-voice` | Unconditioned voice | Local MP3 or WAV. The first 60 seconds at most are transcribed and encoded once. A clear, short recording of one speaker works best. |
| `--language` | `en` | `auto`, `en`, `es`, `fr`, `de`, `it`, `pt`, `ru`, `zh`, `ja`, `ko`. Applies to transcription and speech. The reference language is detected independently. |
| `--temperature` | `0.75` | A number from 0 through 1.5. Zero selects the most likely token. |
| `--silence-ms` | `400` | Positive integer. Time below the speech threshold before ending a turn, evaluated every 32 ms. |
| `--interrupt` | `true` | `true` or `false`. Allows your speech to cut off a reply. The explicit interrupt command always works. |
| `--save-audio DIR` | Off | A writable folder for completed MP3 replies. Quote paths containing spaces. |
| `--help`, `-h` | | Show usage and exit. |

Restart the process to change an option. Without a reference, the generated voice may differ from phrase to phrase. The reference file stays local. No personal voice is built into the executable.

### Commands

Launch one long-lived child process with stdin and stdout pipes. Both directions use UTF-8 JSON Lines. Read stdout continuously. Startup and command-line failures can also be reported on stderr. Unknown flags exit with status 2. Other startup failures exit with status 1. Malformed commands emit an `error` event and leave the session running.

| Operation | Behavior |
| --- | --- |
| `start` | Open the default microphone and speakers. Repeated calls keep listening. |
| `speak` with `text` | Speak one complete reply. No microphone required. |
| `speak` with `turn` and `text` | Queue a phrase for an open reply. Use one positive integer ID across all phrases. |
| `finish` with `turn` | Close that reply to new phrases. Playback continues until the last buffer drains. |
| `interrupt` | Cancel in-flight synthesis and queued playback. Keep listening if enabled. |
| `stop` | Cancel current work, close audio devices and return to idle. |
| `quit` | Stop work, release the models and exit. |

A turn number increases when new speech starts. When streaming from another application, cancel any upstream request on interruption or a newer turn. HearSay rejects stale and closed turns. Without mic input you may assign increasing turn IDs yourself. To start a new reply while one is playing, interrupt the previous one first. Each JSON line is limited to 65,536 bytes and each phrase to 8,192 UTF-8 bytes. Up to 64 outstanding phrases can be queued.

### Output

| Event | Meaning |
| --- | --- |
| `loading`, `ready` | The engine initializes, then reports `startup_ms` and the active settings. The microphone is off. |
| `requesting_microphone`, `listening` | Permission is pending or capture is active. `echo_cancellation` indicates whether macOS voice processing is enabled. |
| `speech_started`, `speech_ended` | The detector opened or closed the indicated user turn. |
| `transcript_partial`, `transcript_final` | Replace the previous text for this turn with `text`. Use the final text for the agent. Includes `audio_ms`, `transcription_ms` and `elapsed_ms` since the job was queued. |
| `generating`, `generation_finished` | Qwen started or finished a phrase. `generation_ms` excludes time waiting on playback capacity. |
| `speaking` | First buffer scheduled. `first_audio_ms` measures from the first speak request to scheduling, before device latency. |
| `playback_finished` | The last scheduled buffer played. Includes `audio_ms`, total `generation_ms`, wall-clock `elapsed_ms` through playback and `audio_path` when an MP3 was saved. |
| `interrupted`, `idle`, `shutdown`, `error` | Cancellation, stopped audio, process exit or an error with a `message`. |

Whisper periodically revises the active window. For speech longer than 30 seconds, it commits earlier text near a quiet point and continues within the same turn. The 400 ms silence setting is independent of interruption detection. During output, a potential interruption briefly pauses playback while Silero checks for continued speech. Headphones help in reflective rooms. If the audio device changes and capture stops, send `start` again.

---

## Updating

GitHub Actions updates the [latest release](https://github.com/chrisquices/cli-hearsay/releases/latest) after a successful build on `main`. Quit HearSay and [download both parts](#download) from the same release to replace the executable. The models and runtimes update with it.

---

## Building the Binary

Run these commands from the project root. Python and NumPy are only needed for the build.

```bash
python3 -m venv .build/venv
.build/venv/bin/python -m pip install numpy
.build/venv/bin/python tools/build.py
```

The build downloads pinned inputs into `.build` and verifies their SHA-256 hashes. [src/models/models.sha256](src/models/models.sha256) lists the Whisper and Qwen files. The build prepares page-aligned weights, compiles the native code, links LAME and ONNX Runtime, and embeds the models, MLX runtime and [logo](src/img/logo.svg). It verifies the ad hoc signature before replacing `dist/hearsay`.

See [NOTICE.txt](NOTICE.txt) for model and library credits. The signed `notices` resource includes the LAME, MLX, Silero and ONNX Runtime licenses.

### Tests

After building, run `python3 tests/test_cli.py` to check the packaged executable, startup options, reference files and output directory handling.

Run `python3 tests/test_session.py` to check the JSON session, interruptions and MP3 exports. The test replaces the audio devices and speech generator with a pair of tones. Core Audio decodes the saved MP3 to check its length and the order of the phrases.

Run `python3 tests/test_models.py -v` on a Mac with Metal to check the embedded models together. It sends Qwen's generated audio through Silero and Whisper in memory and compares the transcript to the original sentence. It skips inference on runners without a Metal device.

Run `python3 tests/test_release.py` with `jq` installed to check that both ZIP parts stay in sync during an update or failed upload. The test uses local files and requires no GitHub credentials.
