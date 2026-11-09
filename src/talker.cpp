#include "models.h"
#include <algorithm>
#include <cmath>

namespace hearsay {

static Tensor silu(const Tensor& x) {
    return x * mx::sigmoid(x);
}

static Tensor last(const Tensor& x) {
    return range(x, 1, x.shape(1) - 1, x.shape(1));
}

// The talker, residual code predictor, and speech decoder use the same
// rotary transformer. The decoder adds learned residual scales and a
// bounded attention window. The two talker stacks normalize Q and K.
Tensor Model::transformer(Tensor x, const string& path, Cache& cache) const {
    bool decoder = path == "decoder.pre_transformer";
    int dim = decoder ? 64 : 128;
    float eps = decoder ? 1e-5f : 1e-6f;
    float base = decoder ? 10000.f : 1000000.f;
    for (size_t i = 0; i < cache.size(); ++i) {
        auto p = path + ".layers." + std::to_string(i);
        auto a = p + ".self_attn.";
        auto h = mx::fast::rms_norm(x, weight(p + ".input_layernorm.weight"), eps);
        auto& kv = cache[i];
        auto project = [&](const string& name) {
            auto z = linear(h, a + name + "_proj");
            if (!decoder) {
                z = mx::reshape(z, {1, z.shape(1), -1, dim});
                z = mx::fast::rms_norm(z, weight(a + name + "_norm.weight"), eps);
                z = mx::transpose(z, {0, 2, 1, 3});
            } else z = heads(z, dim);
            return mx::fast::rope(z, dim, false, base, 1.f, kv.offset);
        };
        auto q = project("q");
        auto k = project("k");
        auto v = heads(linear(h, a + "v_proj"), dim);
        kv.append(k, v, decoder ? 72 : 0);
        auto update = linear(attend(q, kv, true, decoder ? 72 : -1), a + "o_proj");
        if (decoder) update = update * weight(p + ".self_attn_layer_scale.scale");
        x = x + update;
        h = mx::fast::rms_norm(x, weight(p + ".post_attention_layernorm.weight"), eps);
        auto gate = silu(linear(h, p + ".mlp.gate_proj"));
        update = linear(gate * linear(h, p + ".mlp.up_proj"), p + ".mlp.down_proj");
        if (decoder) update = update * weight(p + ".mlp_layer_scale.scale");
        x = x + update;
    }
    return mx::fast::rms_norm(x, weight(path + ".norm.weight"), eps);
}

static string codeTable(int group) {
    if (!group) return "talker.model.codec_embedding.weight";
    return "talker.code_predictor.model.codec_embedding." + std::to_string(group - 1) + ".weight";
}

Tensor Model::embedCodes(const Tensor& codes) const {
    auto result = mx::take(weight(codeTable(0)), mx::take(codes, 0, 2), 0);
    for (int i = 1; i < 16; ++i)
        result = result + mx::take(weight(codeTable(i)), mx::take(codes, i, 2), 0);
    return result;
}

Tensor Model::prompt(const vector<int>& text, Tensor& textPad) const {
    // Embed the special tokens and both transcripts in one projection.
    vector<int> ids{151644, 77091, 198, 151672, 151671};
    ids.insert(ids.end(), referenceText.begin(), referenceText.end());
    ids.insert(ids.end(), text.begin(), text.end());
    ids.push_back(151673);
    auto t = mx::take(weight("talker.model.text_embedding.weight"), indices(ids), 0);
    t = linear(silu(linear(t, "talker.text_projection.linear_fc1")), "talker.text_projection.linear_fc2");
    t = mx::expand_dims(t, 0);
    textPad = range(t, 1, 4, 5);
    vector<int> prefix = codecLanguage == -1 ? vector<int>{2155, 2156, 2157}
                                              : vector<int>{2154, 2156, codecLanguage, 2157};
    prefix.insert(prefix.end(), {2148, 2149});
    auto c = mx::expand_dims(mx::take(weight(codeTable(0)), indices(prefix), 0), 0);
    int prefixSize = c.shape(1) - 2;
    auto codecPad = range(c, 1, prefixSize, prefixSize + 1);
    vector<Tensor> sequence{range(t, 1, 0, 3), range(c, 1, 0, prefixSize) + textPad};
    if (speaker) sequence.push_back(*speaker + textPad);
    sequence.push_back(codecPad + range(t, 1, 3, 4));
    sequence.push_back(codecPad + range(t, 1, 5, t.shape(1)));
    sequence.push_back(last(c) + textPad);
    if (referenceEmbeddings) sequence.push_back(*referenceEmbeddings + textPad);
    return mx::concatenate(sequence, 1);
}

static Tensor sample(Tensor logits, float temperature) {
    if (temperature == 0) return mx::argmax(logits);
    int size = logits.shape(0);
    auto top = range(mx::argpartition(logits, size - 50), 0, size - 50, size);
    auto scores = mx::astype(mx::take(logits, top, 0), mx::float32);
    scores = (scores - mx::max(scores)) / std::max(temperature, 1e-6f);
    return mx::take(top, mx::random::categorical(scores), 0);
}

void Model::synthesize(const vector<int>& text, const Cancel& cancel, const AudioSink& emit,
                       int maxFrames, bool warmup) const {
    Cache talker(28);
    Decoder decoder = primer;
    Tensor pad(0);
    auto x = prompt(text, pad);
    vector<int> recent;
    vector<Tensor> pending;
    auto flush = [&] {
        if (pending.empty()) return;
        cancel.check();
        auto audio = mx::contiguous(mx::reshape(decode(mx::concatenate(pending, 1), decoder), {-1}));
        mx::eval(audio);
        cancel.check();
        const float* samples = audio.data<float>();
        if (!std::all_of(samples, samples + audio.size(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("Non-finite speech samples");
        emit(Audio(samples, samples + audio.size()));
        pending.clear();
    };
    for (int frame = 0; frame < maxFrames; ++frame) {
        cancel.check();
        auto hidden = last(transformer(x, "talker.model", talker));
        auto logits = mx::reshape(linear(hidden, "talker.codec_head"), {-1});
        if (!recent.empty()) {
            auto unique = recent;
            std::sort(unique.begin(), unique.end());
            unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
            auto ids = indices(unique);
            auto chosen = mx::take(logits, ids, 0);
            // Greedy decoding without a reference is prone to getting
            // stuck in a repeated acoustic code. Use the same stronger
            // penalty as reference-conditioned speech for that case.
            float penalty = speaker || options.temperature == 0 ? 1.5f : 1.05f;
            auto adjusted = mx::where(chosen < 0, chosen * penalty, chosen / penalty);
            logits = mx::put_along_axis(logits, ids, adjusted, 0);
        }
        // Only the ordinary acoustic tokens and EOS (2150) are valid.
        auto allowed = range(logits, 0, 0, 2048);
        if (!warmup && frame > 0) allowed = mx::concatenate({allowed, range(logits, 0, 2150, 2151)}, 0);
        auto first = sample(allowed, options.temperature);
        // Keep EOS in bounds for the speculative predictor step. Waiting
        // until all groups are computed avoids sixteen GPU syncs per frame.
        auto id = mx::minimum(first, Tensor(uint32_t(2047)));
        vector<Tensor> codes{id};
        auto embedding = mx::reshape(mx::take(weight(codeTable(0)), id, 0), {1, 1, -1});
        auto input = mx::concatenate({hidden, embedding}, 1);
        Cache predictor(5);
        for (int j = 0; j < 15; ++j) {
            auto h = last(transformer(input, "talker.code_predictor.model", predictor));
            auto scores = linear(h, "talker.code_predictor.lm_head." + std::to_string(j));
            auto token = sample(mx::reshape(scores, {-1}), options.temperature);
            codes.push_back(token);
            input = mx::reshape(mx::take(weight(codeTable(j + 1)), token, 0), {1, 1, -1});
            embedding = embedding + input;
        }
        x = embedding + pad;
        auto block = mx::reshape(mx::stack(codes), {1, 1, 16});
        mx::eval(x, first, block);
        int next = int(first.item<uint32_t>());
        if (next == 2048) {
            flush();
            return;
        }
        recent.push_back(next);
        if (recent.size() > 64) recent.erase(recent.begin());
        pending.push_back(block);
        // Start playback after one 80 ms frame. Send the next three promptly
        // to build a cushion before switching to more efficient frame pairs.
        if (frame < 4 || pending.size() == 2) flush();
    }
    flush();
    if (!warmup) throw std::runtime_error("Speech exceeded its duration limit. Send shorter phrases.");
}

void Model::speak(const string& text, const Cancel& cancel, const AudioSink& emit) const {
    auto tokens = tokenize(text);
    if (tokens.empty()) throw std::invalid_argument("speak requires text");
    // Break up long messages before prefill to bound KV memory and give
    // each sentence a natural ending. Prefer punctuation over word breaks.
    while (tokens.size() > 120) {
        int end = 120;
        for (int i = end - 1; i >= 50; --i) {
            if (tokens[i] == bytes['.'] || tokens[i] == bytes['?'] ||
                tokens[i] == bytes['!'] || tokens[i] == bytes['\n']) {
                end = i + 1;
                break;
            }
        }
        synthesize({tokens.begin(), tokens.begin() + end}, cancel, emit, 1200, false);
        tokens.erase(tokens.begin(), tokens.begin() + end);
    }
    synthesize(tokens, cancel, emit, std::clamp(100 + 14 * int(tokens.size()), 160, 1200), false);
}

}  // namespace hearsay
