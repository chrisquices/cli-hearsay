#pragma once
#include "shared.hpp"

namespace hearsay {
class Speaker {
    using Embedding = std::array<float,512>;
    std::unique_ptr<const SherpaOnnxSpeakerEmbeddingExtractor,decltype(&SherpaOnnxDestroySpeakerEmbeddingExtractor)>
        model{nullptr,SherpaOnnxDestroySpeakerEmbeddingExtractor};
    Embedding reference;
    Embedding extract(std::span<const float> samples) const;
public:
    explicit Speaker(Bytes network);
    void load(const string& path);
    void enroll(const string& path,std::span<const float> samples) const;
    double similarity(std::span<const float> samples) const;
};

struct Enrollment {
    static constexpr int target=20, rate=16000;
    bool openedMic;
    vector<float> samples;
    Json started() const;
    bool append(const Detector::Frame& frame);
    double seconds() const { return double(samples.size())/rate; }
};
}
