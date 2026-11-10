#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "models.h"
#include "vad.h"
#include <algorithm>
#include <utility>

using namespace hearsay;

static bool checkLongTurn(const Model& model, Bytes silero, const Audio& phrase) {
    // Place speech on both sides of Whisper's 30-second window. Keep this
    // one turn open so Whisper can commit the first phrase during a preview.
    Detector detector(silero, 45000);
    Audio input = phrase;
    input.resize(30 * 16000);
    input.insert(input.end(), phrase.begin(), phrase.end());
    Detector::Frame frame;
    for (size_t i = 0; i + frame.size() <= input.size(); i += frame.size()) {
        std::copy_n(input.data() + i, frame.size(), frame.begin());
        detector.process(frame, true);
    }
    const size_t total = detector.sampleCount();
    Cancel cancel;
    Transcript progress;
    auto before = model.transcribe(detector.preview(0), cancel, progress);
    size_t consumed = std::exchange(progress.samples, 0);
    auto remaining = detector.preview(consumed);
    if (consumed < 24 * 16000 || consumed + remaining.size() != total ||
        detector.sampleCount() != total || progress.committed.empty() ||
        before.size() <= progress.committed.size()) return false;
    return model.transcribe(detector.takeAudio(), cancel, progress) == before;
}

// Link against the engine from the signed executable. Feed the generated PCM
// straight to the detector and Whisper. No audio device is opened.
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 8) return 1;
        if (!MTLCreateSystemDefaultDevice()) return 77;
        __attribute__((objc_precise_lifetime)) NSData *file =
            [NSData dataWithContentsOfFile:@(argv[1]) options:NSDataReadingMappedAlways error:nil];
        if (!file) return 1;
        Bytes image{static_cast<const std::byte*>(file.bytes), file.length};
        auto note = [&](int i) { return image.subspan(std::stoull(argv[i]), std::stoull(argv[i+1])); };
        Assets assets{note(2), note(4), note(6)};
        Options options;
        options.temperature = 0;
        // Qwen's pause after "Hello" can exceed the conversational default.
        // Keep both clauses in one test turn on different Metal devices.
        options.silenceMs = 1000;
        Cancel cancel;
        Model model(assets, options);
        model.warmup(cancel);
        Audio pcm;
        double start = now(), first = 0;
        model.speak("Hello, can you hear me?", cancel, [&](Audio&& part) {
            if (pcm.empty()) {
                first = now() - start;
                if (part.size() != 1920) {
                    fprintf(stderr, "Expected 80 ms of audio in the first chunk, got %zu samples\n", part.size());
                    exit(1);
                }
            }
            pcm.insert(pcm.end(), part.begin(), part.end());
        });
        fprintf(stderr, "First chunk %.0f ms, generated %.2f seconds in %.2f seconds\n",
                first * 1000, pcm.size() / 24000., now() - start);

        // Resample from 24 to 16 kHz and append enough silence to close the turn.
        Audio input;
        for (size_t i = 0; i + 2 < pcm.size(); i += 3) {
            input.push_back(pcm[i]);
            input.push_back((pcm[i + 1] + pcm[i + 2]) * 0.5f);
        }
        input.resize(input.size() + 2 * 16000);
        Detector detector(assets.silero, options.silenceMs);
        Detector::Frame frame;
        int starts = 0, ends = 0;
        for (size_t i = 0; i + frame.size() <= input.size(); i += frame.size()) {
            std::copy_n(input.data() + i, frame.size(), frame.begin());
            auto action = detector.process(frame, true);
            if (action == Detector::Action::started) ++starts;
            if (action == Detector::Action::ended) {
                ++ends;
                Transcript progress;
                auto text = model.transcribe(detector.takeAudio(), cancel, progress);
                puts(text.c_str());
            }
        }
        if (starts != 1 || ends != 1) {
            fprintf(stderr, "Expected one spoken turn, got %d starts and %d ends\n", starts, ends);
            return 1;
        }
        if (!checkLongTurn(model, assets.silero, input)) {
            fprintf(stderr, "Retiring transcribed samples changed the text or duration\n");
            return 1;
        }

        // This seed previously produced over ten seconds of trailing audio
        // after a two-word notification at the default temperature.
        Options defaults;
        Model voice(assets, defaults);
        mx::random::seed(19369);
        size_t samples = 0;
        voice.speak("Welcome back.", cancel, [&](Audio&& block) {
            samples += block.size();
            if (samples > 6 * 24000) {
                fprintf(stderr, "Two-word reply exceeded six seconds\n");
                exit(1);
            }
        });
        return 0;
    }
}
