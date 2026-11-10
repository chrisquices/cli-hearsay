#include "vad.h"
#include <Accelerate/Accelerate.h>
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hearsay {

class Detector::Silero {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "hearsay"};
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<float, 576> window{};
    std::array<float, 256> state{};
    int64_t rate = 16000;

public:
    explicit Silero(Bytes model) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, model.data(), model.size(), opts);
        score(Frame{});
        reset();
    }

    void reset() {
        state.fill(0);
        window.fill(0);
    }

    float score(const Frame& frame) {
        std::copy_n(window.end() - 64, 64, window.begin());
        std::copy(frame.begin(), frame.end(), window.begin() + 64);
        static constexpr int64_t shape[]{1, 576}, stateShape[]{2, 1, 128};
        Ort::Value inputs[]{
            Ort::Value::CreateTensor(memory, window.data(), window.size(), shape, 2),
            Ort::Value::CreateTensor(memory, state.data(), state.size(), stateShape, 3),
            Ort::Value::CreateTensor(memory, &rate, 1, nullptr, 0)
        };
        static const char *names[]{"input", "state", "sr"};
        static const char *outputs[]{"output", "stateN"};
        auto result = session.Run(Ort::RunOptions{nullptr}, names, inputs, 3, outputs, 2);
        std::copy_n(result[1].GetTensorData<float>(), state.size(), state.begin());
        return result[0].GetTensorData<float>()[0];
    }
};

Detector::Detector(Bytes model, int silenceMs)
    : vad(std::make_unique<Silero>(model)), silenceSamples(int64_t(silenceMs) * 16) {}
Detector::~Detector() = default;

void Detector::reset() {
    vad->reset();
    upcoming.clear();
    recent.clear();
    history.clear();
    audio.clear();
    discarded = 0;
    previous.fill(0);
    quiet = voiced = held = tail = 0;
    active = false;
    noise = 0.0005f;
}

void Detector::queued(std::span<const float> samples) {
    // The speaker clock runs at 24 kHz. The comparison copy is at 16 kHz.
    auto& part = upcoming.emplace_back();
    part.reserve(samples.size() * 2 / 3);
    for (size_t i = 0; i + 2 < samples.size(); i += 3) {
        part.push_back(samples[i]);
        part.push_back((samples[i + 1] + samples[i + 2]) * 0.5f);
    }
}

void Detector::played() {
    if (upcoming.empty()) return;
    recent.push_back(std::move(upcoming.front()));
    upcoming.pop_front();
    if (recent.size() > 2) recent.pop_front();
    tail = 8;
}

void Detector::interrupted() {
    if (!upcoming.empty()) played();
    upcoming.clear();
    held = voiced = 0;
}

// Look for speaker leakage at different delays, both as recorded and
// with consonants emphasized. Only compare buffers near the playback head.
bool Detector::matches(const Frame& frame) const {
    std::vector<float> ref;
    auto append = [&](const auto& part) { ref.insert(ref.end(), part.begin(), part.end()); };
    for (auto& part : recent) append(part);
    for (size_t i = 0; i < std::min<size_t>(2, upcoming.size()); ++i) append(upcoming[i]);
    if (ref.size() < 1024) return false;
    std::array<float, 1024> mic;
    std::copy(previous.begin(), previous.end(), mic.begin());
    std::copy(frame.begin(), frame.end(), mic.begin() + previous.size());
    constexpr int width = 1023;
    int n = int(ref.size()) - width;
    std::vector<float> x(ref.size() + 8), dots(n);
    std::array<float, width> y;
    for (float emphasis : {0.9f, 0.f}) {
        for (size_t i = 1; i < ref.size(); ++i) x[i - 1] = ref[i] - emphasis * ref[i - 1];
        for (int i = 0; i < width; ++i) y[i] = mic[i + 1] - emphasis * mic[i];
        vDSP_conv(x.data(), 1, y.data(), 1, dots.data(), 1, n, width);
        float level;
        vDSP_svesq(y.data(), 1, &level, width);
        double energy = 0;
        for (int i = 0; i < width; ++i) energy += x[i] * x[i];
        float threshold = emphasis ? 0.33f : 0.55f;
        for (int i = 0; i < n; ++i) {
            if (dots[i] * dots[i] > threshold * threshold * (energy * level + 1e-12)) return true;
            energy += double(x[i + width] * x[i + width]) - double(x[i] * x[i]);
        }
    }
    return false;
}

Detector::Action Detector::process(Frame frame, bool allowSpeech) {
    bool playback = !upcoming.empty() || tail > 0;
    if (upcoming.empty() && tail > 0 && --tail == 0) recent.clear();
    if (!active && (!allowSpeech || (playback && matches(frame)))) {
        previous = frame;
        frame.fill(0);
    } else previous = frame;
    float p = vad->score(frame);
    if (active) {
        audio.insert(audio.end(), frame.begin(), frame.end());
        quiet = p >= 0.36f ? 0 : quiet + int64_t(frame.size());
        if (quiet < silenceSamples) return Action::none;
        active = false;
        quiet = 0;
        vad->reset();
        return Action::ended;
    }

    history.push_back(frame);
    if (history.size() > 10) history.pop_front();
    float mean, square;
    vDSP_meanv(frame.data(), 1, &mean, frame.size());
    vDSP_measqv(frame.data(), 1, &square, frame.size());
    float level = std::sqrt(std::max(0.f, square - mean * mean));
    if (!playback && p < 0.2f) noise += 0.04f * (std::min(level, 0.004f) - noise);
    bool guarding = playback && !held;
    bool loud = level >= std::max(guarding ? 0.0035f : 0.001f, noise * 2.5f);
    voiced = loud && p >= (guarding ? 0.85f : 0.62f) ? voiced + 1 : 0;

    // A reversible pause keeps taps and bumps from deleting a whole reply.
    // Confirm continued speech in the quiet after pausing the speakers.
    if (held) {
        ++held;
        if (held < 4 || voiced < 2) {
            if (held < 8) return Action::none;
            held = voiced = 0;
            return Action::resume;
        }
    } else if (voiced < 2) {
        return Action::none;
    } else if (guarding) {
        voiced = 0;
        held = 1;
        return Action::hold;
    }
    active = true;
    quiet = voiced = held = 0;
    audio.clear();
    for (auto& part : history) audio.insert(audio.end(), part.begin(), part.end());
    history.clear();
    return Action::started;
}

std::vector<float> Detector::preview(size_t committed) {
    // Whisper no longer revises this prefix. Preserve its duration, then copy
    // only the remaining window for the asynchronous transcription pass.
    if (committed) {
        if (committed > audio.size()) throw std::logic_error("Invalid transcription window");
        audio.erase(audio.begin(), audio.begin() + committed);
        discarded += committed;
    }
    return audio;
}

std::vector<float> Detector::takeAudio() {
    discarded = 0;
    return std::move(audio);
}

}  // namespace hearsay
