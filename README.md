<h1 align="center">HearSay</h1>

<br />

<div align="center">
    <img src="./src/img/logo.svg" alt="HearSay" height="100">
</div>

<br />

<p align="center">
    Local English dictation, Mac commands and optional speech synthesis.
    <br />
    <br />
    <br />
    <img height="32" src="https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge&amp;logo=cplusplus&amp;logoColor=white" alt="C++" />
    <img height="32" src="https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&amp;logo=onnx&amp;logoColor=white" alt="ONNX Runtime" />
    <img height="32" src="https://img.shields.io/badge/MLX-111111?style=for-the-badge&amp;logo=apple&amp;logoColor=white" alt="MLX" />
    <img height="32" src="https://img.shields.io/badge/Metal-111111?style=for-the-badge&amp;logo=apple&amp;logoColor=white" alt="Metal" />
</p>

<br />

<p align="center">
    <a href="#1-what-is-hearsay">What is HearSay?</a> ·
    <a href="#2-requirements">Requirements</a> ·
    <a href="#3-installation">Installation</a> ·
    <a href="#4-usage">Usage</a> ·
    <a href="#5-building-the-binary">Building the Binary</a>
</p>

<br />

## 1. What is HearSay?

Silero detects speech. Zipformer streams previews and handles commands and dictation. With speech enabled, Whisper Turbo INT8 produces final conversational transcripts. These transcripts cannot trigger actions. Whole phrases match the active app’s bindings first. For other wording, a classifier checks the BGE embedding for command intent before matching against the examples in [definitions.mm](./src/core/commands/definitions.mm). Only final speech results can start actions.

---

## 2. Requirements

### 2.1 Running HearSay

- Apple silicon Mac running macOS 14 or later
- Microphone access for listening and Accessibility for keyboard control

### 2.2 Building from source

- Xcode Command Line Tools, Python 3.11 or later and internet access for first-time dependencies

---

## 3. Installation

Run ./build.sh in the project directory.

```bash
chmod +x ./dist/hearsay
./dist/hearsay --help
```

---

## 4. Usage

### 4.1 Commands

Build HearSay.

```bash
./build.sh
```

Supply all common flags in order, then the settings for enabled features. Wait for ready, then send one JSON object per line. Keep stdin open while waiting for results.

- `{"op":"mic-input-vocabulary","words":["Alcides","Lumi","HearSay","Chromium","Superlint"]}` replaces session hints for commands and dictation starting with the next utterance. Use English words or phrases. Send an empty list to clear. Unsupported entries reject the whole update. `mic_input_vocabulary_updated` confirms acceptance. Hints influence recognition without forcing spelling or capitalization.
- `{"op":"mic-input-start"}` loads the microphone models on first use and listens. `{"op":"mic-input-stop"}` stops listening and keeps them warm.
- Say “Enter Dictation” or send `{"op":"dictation-start"}` to begin typing. JSON start opens the microphone if needed. Say “Exit Dictation” or send `{"op":"dictation-stop"}` to stop and discard pending words. During dictation, say “Submit Dictation” alone or send `{"op":"dictation-submit"}` to finish, exit and press Return if the same field still has focus. `dictation_submitted` reports dispatch.
- `dictation_started` and `dictation_stopped` report `dictating` and `commands-active`. Each `dictation_updated` reports newly dispatched text and whether the turn is final. English number normalization formats amounts, times, dates and percentages before FullStop MLX Q8 restores punctuation and capitalization. Dictation holds a possible number and the following words until the utterance ends. Transcripts remain raw. Stable words stay typed through revisions. Delivery is `confirmed` when Accessibility reports the expected text and caret, `dispatched` when delivery cannot be verified, or `failed` with a reason and message when typing fails. No text is retried. An empty final update reports `none`.
- `{"op":"commands-list"}` lists phrases and bindings. `{"op":"commands-test-without-execution","text":"new tab"}` matches without acting. `{"op":"commands-execute","text":"new tab"}` runs the match in the focused application.
- `command_succeeded` confirms an observed outcome. `command_dispatched` means the action was sent but its outcome is unknown. `command_failed` includes a machine-readable `reason` and a displayable `message`. Unmatched input emits `command_unrecognized`. Interrupted operations emit `command_cancelled`.
- `{"op":"commands-cancel"}` cancels active actions. Say “again”, “undo that” or “stop” for supported commands.
- `{"op":"configure","enable-commands":false}` disables commands. Use launch names without dashes. Include the corresponding timing setting when enabling a feature.
- With verification disabled, send `{"op":"speaker-verification-enroll-start"}`. Read the optional passage or speak naturally. Progress counts detected speech toward 20 seconds. No recording is saved.
- Send `{"op":"speaker-verification-enroll-stop","speaker-verification-reference":"/absolute/path/speaker.bin"}` to save the embedding to a new file, or `{"op":"speaker-verification-enroll-cancel"}` to discard it.
- Enable with `{"op":"configure","enable-speaker-verification":true,"speaker-verification-reference":"/absolute/path/speaker.bin","speaker-verification-similarity-threshold":0.6}`. The threshold is an example. Verified microphone input waits for the final transcript before typing or executing. Rejected turns emit `speaker_rejected`. JSON commands are independent of voice verification.
- `{"op":"speech-speak","text":"Hello"}` speaks a reply of 1–8192 UTF-8 bytes. To stream phrases supply the same positive `turn` with each phrase and close it with `{"op":"speech-finish","turn":1}`. Wait for `playback_finished` for the optional saved `audio_path`.
- `{"op":"speech-interrupt"}` stops generation and playback. Speaking into the microphone, dictation and enrollment also interrupt replies.
- `{"op":"status"}` returns state. `{"op":"quit"}` ends the session.

```bash
./dist/hearsay
```

Show usage and exit.

```bash
./dist/hearsay --help
```

Print the CLI contract as JSON.

```bash
./dist/hearsay --describe
```

### 4.2 Parameters

<details>
<summary><strong>Shared parameters</strong></summary>

- `--enable-commands` (boolean) — Match and execute commands. Dictation temporarily suspends execution.
- `--enable-dictation` (boolean) — Allow spoken and JSON dictation controls.
- `--enable-speaker-verification` (boolean) — Verify microphone speech before command execution or dictation.
- `--enable-speech` (boolean) — Load Qwen3-TTS for spoken replies.
- `--enable-diagnostics` (boolean) — Include timing, memory and matching details in events.
- `--mic-input-silence-ms` (integer) — Milliseconds of silence that end a turn in dictation or transcription-only mode.

</details>

<details>
<summary><strong>--enable-commands true</strong></summary>

- `--commands-silence-ms` (integer) — Milliseconds of silence that end a turn while commands are enabled and dictation is inactive.

</details>

<details>
<summary><strong>--enable-dictation true</strong></summary>

- `--dictation-timeout-seconds` (integer) — Exit dictation after this many silent seconds.

</details>

<details>
<summary><strong>--enable-speaker-verification true</strong></summary>

- `--speaker-verification-reference` (file-path) — Path to the enrolled speaker embedding.
- `--speaker-verification-similarity-threshold` (number) — Minimum cosine similarity for accepting an utterance.

</details>

<details>
<summary><strong>--enable-speech true</strong></summary>

- `--speech-temperature` (number) — Synthesis sampling temperature from 0 to 1.5.
- `--speech-voice-reference` (file-path) — Supply an MP3 or WAV file for voice cloning (first 60 seconds) or none for unconditioned speech. Whisper Turbo INT8 transcribes the reference locally for Qwen3-TTS.
- `--speech-save-audio` (directory-path) — Supply a directory for completed MP3 replies or none to disable saving.

</details>

### 4.3 Examples

<details>
<summary><strong>Listen for commands after microphone activation</strong></summary>

```bash
./dist/hearsay \
    --enable-commands true \
    --enable-dictation true \
    --enable-speaker-verification false \
    --enable-speech false \
    --enable-diagnostics true \
    --mic-input-silence-ms 400 \
    --commands-silence-ms 192 \
    --dictation-timeout-seconds 60
```

</details>

---

## 5. Building the Binary

Build HearSay.

```bash
./build.sh
```

---

[Back to top ↑](#1-what-is-hearsay)
