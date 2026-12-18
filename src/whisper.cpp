#include "models.h"
#include <cmath>

namespace hearsay {

Tensor Model::whisperBlock(Tensor x, const string& path, KV* self, KV* cross,
                           const Tensor* context) const {
    auto attention = [&](const string& name, KV& cache, const Tensor* audio, bool causal) {
        auto key = path + name;
        auto h = norm(x, key + "_ln");
        auto q = heads(linear(h, key + ".query"), 64);
        if (!audio || !cache.keys) {
            auto& source = audio ? *audio : h;
            cache.append(heads(linear(source, key + ".key"), 64),
                         heads(linear(source, key + ".value"), 64));
        }
        x = x + linear(attend(q, cache, causal), key + ".out");
    };
    KV encoder;
    attention(".attn", self ? *self : encoder, nullptr, self != nullptr);
    if (cross) attention(".cross_attn", *cross, context, false);
    return x + linear(gelu(linear(norm(x, path + ".mlp_ln"), path + ".mlp1")), path + ".mlp2");
}

string Model::recognize(std::span<const float> audio, const Cancel& cancel, bool detect) const {
    cancel.check();
    auto x = mels(audio, true);
    for (int i : {1, 2}) {
        string path = "whisper.encoder.conv" + std::to_string(i);
        x = gelu(bias(mx::conv1d(x, weight(path + ".weight"), i, 1), path));
    }
    auto frequencies = mx::exp(mx::arange(640.0, mx::float32) * (-std::log(10000.f) / 639.f));
    auto angles = mx::expand_dims(mx::arange(1500.0, mx::float32), 1) * frequencies;
    x = x + mx::astype(mx::concatenate({mx::sin(angles), mx::cos(angles)}, 1), x.dtype());
    for (int i = 0; i < 32; ++i) {
        x = whisperBlock(x, "whisper.encoder.blocks." + std::to_string(i));
        if (i % 8 == 7) {
            mx::eval(x);
            cancel.check();
        }
    }
    auto encoder = norm(x, "whisper.encoder.ln_post");
    Cache self(4), cross(4);
    const string embedding = "whisper.decoder.token_embedding";
    auto decode = [&](const vector<int>& tokens) {
        int pos = self[0].offset;
        auto ids = indices(tokens);
        auto rows = [&](const string& suffix) { return mx::take(weight(embedding + suffix), ids, 0); };
        auto input = mx::dequantize(rows(".weight"), rows(".scales"), rows(".biases"), 64, 8);
        auto positions = range(weight("whisper.decoder.positional_embedding"), 0, pos, pos + int(tokens.size()));
        auto h = mx::expand_dims(input + positions, 0);
        for (int i = 0; i < 4; ++i) {
            auto path = "whisper.decoder.blocks." + std::to_string(i);
            h = whisperBlock(h, path, &self[i], &cross[i], &encoder);
        }
        auto last = norm(range(h, 1, h.shape(1) - 1, h.shape(1)), "whisper.decoder.ln");
        return mx::reshape(linear(last, embedding), {-1});
    };
    // Predict language from the start token only. The cached prefix can
    // then be reused for the transcription task without re-encoding audio.
    vector<int> prefix{50258};
    int language = whisperLanguage;
    if (language < 0 || detect) {
        auto logits = decode(prefix);
        language = 50259 + int(mx::argmax(range(logits, 0, 50259, 50359)).item<uint32_t>());
        prefix.clear();
    }
    prefix.insert(prefix.end(), {language, 50360, 50364});
    constexpr int eos = 50257;
    vector<float> mask(eos + 1);
    for (int token : suppress) if (token < eos) mask[token] = -INFINITY;
    auto subsequent = mx::astype(Tensor(mask.data(), {eos + 1}), mx::float16);
    mask[220] = mask[eos] = -INFINITY;
    auto initial = mx::astype(Tensor(mask.data(), {eos + 1}), mx::float16);
    string result;
    int limit = std::min(444, 24 + int(audio.size() / 1000));
    vector<int> history;
    for (int i = 0; i < limit; ++i) {
        cancel.check();
        auto scores = range(decode(prefix), 0, 0, eos + 1);
        auto token = int(mx::argmax(scores + (i ? subsequent : initial)).item<uint32_t>());
        if (token == eos) break;
        // Stop repetitive decoding on a mostly silent tail.
        history.push_back(token);
        bool loop = false;
        for (int width = 1; width <= 10 && size_t(width * 5) <= history.size(); ++width) {
            auto end = history.end();
            if (std::equal(end - 5 * width, end - width, end - 4 * width)) {
                loop = true;
                break;
            }
        }
        if (loop) break;
        result += whisperWords.at(token);
        prefix.assign(1, token);
    }
    return trim(result);
}

string Model::transcribe(std::span<const float> audio, const Cancel& cancel, Transcript& progress) const {
    // Commit complete windows at a quiet interval. Only the most recent
    // window needs to be revised as the speaker continues or ends a turn.
    audio = audio.subspan(progress.samples);
    while (audio.size() > 480000) {
        size_t boundary = 29 * 16000;
        double minimum = INFINITY;
        for (size_t i = 24 * 16000; i <= 29 * 16000; i += 320) {
            double energy = 0;
            for (float sample : audio.subspan(i, 1280)) energy += sample * sample;
            if (energy <= minimum) {
                boundary = i + 640;
                minimum = energy;
            }
        }
        auto segment = recognize(audio.first(boundary), cancel, progress.detectLanguage);
        if (!segment.empty()) progress.committed += segment + " ";
        progress.samples += boundary;
        audio = audio.subspan(boundary);
    }
    return trim(progress.committed + recognize(audio, cancel, progress.detectLanguage));
}

}  // namespace hearsay
