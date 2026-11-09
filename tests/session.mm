#include "audio.h"
#include "models.h"
#include <cmath>
#include <cstdlib>
#include <stdexcept>

// Keep the production session, Silero and MP3 encoder. Replace only the
// GPU inference and device functions so CI can drive turns without hardware.
namespace hearsay {

Model::Model(const Assets&, const Options& config) : options(config) {}
void Model::warmup(const Cancel&) {}
string Model::transcribe(std::span<const float>, const Cancel&, Transcript&) const {
    throw std::runtime_error("Unexpected microphone input");
}

void Model::speak(const string& text, const Cancel& token, const AudioSink& emit) const {
    double hz = text == "high" ? 880 : 440;
    for (int block = 0; block < 2; ++block) {
        token.check();
        Audio samples(2880);
        for (size_t i = 0; i < samples.size(); ++i) {
            samples[i] = 0.4 * std::sin(2 * M_PI * hz * (i + block * samples.size()) / 24000);
        }
        emit(std::move(samples));
    }
}

void AudioIO::open(bool microphone) {
    if (microphone) throw std::runtime_error("Microphone not available in tests");
    held = std::getenv("HEARSAY_TEST_STALL_PLAYER") != nullptr;
}
void AudioIO::play(std::span<const float>) {
    auto current = generation;
    ++pending;
    if (held) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (current != generation) return;
        --pending;
        played();
    });
}
void AudioIO::hold(bool) {}
void AudioIO::interrupt() { ++generation; pending = 0; }
void AudioIO::close() { interrupt(); }

}  // namespace hearsay

extern "C" int hearsay_run(const hearsay::Options&, const hearsay::Assets&, double, void (*)());

int main(int argc, char **argv) {
    @autoreleasepool {
        hearsay::Options options;
        if (argc == 2) options.saveAudio = argv[1];
        NSData *silero = [NSData dataWithContentsOfFile:@".build/inputs/silero.onnx"];
        if (!silero) return 1;
        hearsay::Assets assets{{}, {}, {static_cast<const std::byte*>(silero.bytes), silero.length}};
        return hearsay_run(options, assets, hearsay::now(), [] {});
    }
}
