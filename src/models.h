#pragma once

#include "hearsay.h"
#include <mlx/mlx.h>
#include <array>
#include <atomic>
#include <functional>
#include <optional>
#include <unordered_map>

namespace hearsay {

namespace mx = mlx::core;
using Tensor = mx::array;
using std::string;
using std::vector;
using Audio = vector<float>;
using AudioSink = std::function<void(Audio&&)>;

// Shared by successive previews and the final pass for one spoken turn.
// Between completed previews the main queue can retire the committed samples.
struct Transcript {
    string committed;
    size_t samples = 0;
    bool detectLanguage = false;
};

// Only the inference thread touches MLX. Audio I/O and the speech detector
// keep running independently, including while a decoder is being cancelled.
struct Cancel {
    std::atomic_bool requested{false};
    struct Cancelled {};
    void check() const { if (requested.load(std::memory_order_relaxed)) throw Cancelled{}; }
};

struct KV {
    std::optional<Tensor> keys, values;
    int offset = 0;
    void append(Tensor k, Tensor v, int window = 0);
};
using Cache = vector<KV>;

class Model {
public:
    Model(const Assets& assets, const Options& options);
    void warmup(const Cancel& cancel);
    string transcribe(std::span<const float> audio, const Cancel& cancel, Transcript& progress) const;
    void speak(const string& text, const Cancel& cancel, const AudioSink& emit) const;

private:
    const Options& options;
    std::unordered_map<string, Tensor> tensors;
    vector<string> whisperWords;
    vector<int> suppress;
    int whisperLanguage = -1;
    int codecLanguage = -1;
    struct Merge { int rank, token; };
    std::unordered_map<uint64_t, Merge> merges;
    std::array<int, 256> bytes;
    vector<int> referenceText;
    std::optional<Tensor> speaker, referenceEmbeddings;

    const Tensor& weight(const string& name) const;
    Tensor linear(const Tensor& x, const string& path) const;
    Tensor bias(Tensor x, const string& path) const;
    Tensor norm(const Tensor& x, const string& path, float eps = 1e-5f) const;
    Tensor mels(std::span<const float> audio, bool whisper) const;
    string recognize(std::span<const float> audio, const Cancel& cancel, bool detect) const;
    Tensor whisperBlock(Tensor x, const string& path, KV* self = nullptr,
                        KV* cross = nullptr, const Tensor* context = nullptr) const;

    vector<int> tokenize(const string& text) const;
    Tensor transformer(Tensor x, const string& path, Cache& cache) const;
    Tensor embedCodes(const Tensor& codes) const;
    Tensor prompt(const vector<int>& text, Tensor& textPad) const;
    void synthesize(const vector<int>& text, const Cancel& cancel,
                    const AudioSink& emit, int maxFrames, bool warmup) const;
    Tensor speakerVector(std::span<const float> audio) const;
    Tensor encodeVoice(std::span<const float> audio) const;
    struct Decoder {
        Cache cache{8};
        std::unordered_map<string, Tensor> history;
    };
    Decoder primer;
    Tensor decode(const Tensor& codes, Decoder& state) const;
};

Tensor range(const Tensor& x, int axis, int start, int end);
Tensor heads(const Tensor& x, int dim);
Tensor attend(const Tensor& q, const KV& kv, bool causal, int window = -1);
Tensor gelu(const Tensor& x);
Tensor indices(std::span<const int> ids);
string trim(const string& text);

}  // namespace hearsay
