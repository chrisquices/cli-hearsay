#include "models.h"
#include <algorithm>
#include <cmath>

namespace hearsay {

// Qwen's ECAPA-TDNN speaker vector carries the timbre of the reference.
// All 1D convolutions below use [batch, time, channels].
Tensor Model::speakerVector(std::span<const float> audio) const {
    auto conv = [&](Tensor x, const string& name, int dilation = 1) {
        auto key = "speaker_encoder." + name;
        auto& w = weight(key + ".weight");
        int pad = (w.shape(1) - 1) * dilation / 2;
        if (pad) {
            int n = x.shape(1);
            auto left = mx::flip(range(x, 1, 1, pad + 1), 1);
            auto right = mx::flip(range(x, 1, n - 1 - pad, n - 1), 1);
            x = mx::concatenate({left, x, right}, 1);
        }
        return bias(mx::conv1d(x, w, 1, 0, dilation), key);
    };
    auto tdnn = [&](const Tensor& x, const string& path, int dilation = 1) {
        return mx::maximum(conv(x, path + ".conv", dilation), Tensor(0.f));
    };
    auto x = tdnn(mels(audio, false), "blocks.0");
    vector<Tensor> features;
    for (int i = 1; i <= 3; ++i) {
        auto p = "blocks." + std::to_string(i);
        auto parts = mx::split(tdnn(x, p + ".tdnn1"), 8, 2);
        for (int j = 1; j < 8; ++j) {
            auto name = p + ".res2net_block.blocks." + std::to_string(j - 1);
            auto input = j == 1 ? parts[j] : parts[j] + parts[j - 1];
            parts[j] = tdnn(input, name, i + 1);
        }
        auto h = tdnn(mx::concatenate(parts, 2), p + ".tdnn2");
        auto scale = conv(mx::mean(h, 1, true), p + ".se_block.conv1");
        scale = conv(mx::maximum(scale, Tensor(0.f)), p + ".se_block.conv2");
        x = x + h * mx::sigmoid(scale);
        features.push_back(x);
    }
    x = tdnn(mx::concatenate(features, 2), "mfa");
    auto mean = mx::mean(x, 1, true);
    auto stdev = mx::sqrt(mx::var(x, 1, true) + 1e-12f);
    auto joined = mx::concatenate({x, mx::broadcast_to(mean, x.shape()),
                                  mx::broadcast_to(stdev, x.shape())}, 2);
    auto scores = conv(mx::tanh(tdnn(joined, "asp.tdnn")), "asp.conv");
    auto attention = mx::softmax(scores, 1);
    mean = mx::sum(attention * x, 1, true);
    auto variance = mx::sum(attention * mx::square(x - mean), 1, true);
    stdev = mx::sqrt(mx::maximum(variance, Tensor(1e-12f)));
    return mx::astype(conv(mx::concatenate({mean, stdev}, 2), "fc"), mx::float16);
}

// The speech tokenizer encodes a reference once. Its acoustic tokens
// provide pronunciation and rhythm in addition to the speaker vector.
Tensor Model::encodeVoice(std::span<const float> audio) const {
    auto conv = [&](Tensor x, const string& path, int stride = 1, bool edge = false) {
        auto& w = weight(path + ".weight");
        int left = w.shape(1) - stride;
        int right = (stride - x.shape(1) % stride) % stride;
        if (left || right) {
            x = mx::pad(x, {{0,0}, {left,right}, {0,0}}, Tensor(0.f), edge ? "edge" : "constant");
        }
        return bias(mx::conv1d(x, w, stride), path);
    };
    auto elu = [](const Tensor& x) { return mx::where(x > 0, x, mx::expm1(x)); };
    auto layer = [](int i) { return "encoder.encoder.layers." + std::to_string(i); };
    auto x = conv(Tensor(audio.data(), {1, int(audio.size()), 1}), layer(0) + ".conv");
    int block = 1;
    for (int stride : {4, 5, 6, 8}) {
        auto path = layer(block) + ".block.";
        auto h = conv(elu(x), path + "1.conv");
        x = x + conv(elu(h), path + "3.conv");
        x = conv(elu(x), layer(block + 2) + ".conv", stride);
        block += 3;
    }
    x = conv(elu(x), layer(14) + ".conv");
    for (int i = 0; i < 8; ++i) {
        auto p = "encoder.encoder_transformer.layers." + std::to_string(i);
        auto h = norm(x, p + ".input_layernorm");
        auto project = [&](const string& name) {
            return heads(linear(h, p + ".self_attn." + name + "_proj"), 64);
        };
        auto q = mx::fast::rope(project("q"), 64, false, 10000.f, 1.f, 0);
        auto k = mx::fast::rope(project("k"), 64, false, 10000.f, 1.f, 0);
        KV kv;
        kv.append(k, project("v"));
        auto out = linear(attend(q, kv, true), p + ".self_attn.o_proj");
        x = x + out * weight(p + ".self_attn_layer_scale.scale");
        auto a = linear(norm(x, p + ".post_attention_layernorm"), p + ".mlp.fc1");
        auto activated = 0.5f * a * (1.f + mx::tanh(0.79788456f * a * (1.f + 0.044715f * a * a)));
        x = x + linear(activated, p + ".mlp.fc2") * weight(p + ".mlp_layer_scale.scale");
    }
    x = conv(x, "encoder.downsample.conv", 2, true);
    vector<Tensor> codes;
    for (int group : {1, 15}) {
        string p = group == 1 ? "encoder.quantizer.rvq_first" : "encoder.quantizer.rvq_rest";
        auto residual = linear(x, p + ".input_proj");
        for (int i = 0; i < group; ++i) {
            auto& table = weight(p + ".layers." + std::to_string(i) + ".codebook");
            auto distance = 0.5f * mx::sum(mx::square(table), 1) - mx::matmul(residual, mx::transpose(table));
            auto selection = mx::argmin(distance, -1);
            codes.push_back(selection);
            residual = residual - mx::take(table, selection, 0);
        }
    }
    return mx::stack(codes, 2);
}

void Model::warmup(const Cancel& cancel) {
    if (options.reference.empty()) {
        recognize(Audio(16000), cancel, false);
    } else {
        Transcript progress{.detectLanguage = true};
        auto transcript = transcribe(options.reference16, cancel, progress);
        if (transcript.empty()) throw std::runtime_error("No words detected in the reference voice");
        referenceText = tokenize(transcript);
        speaker = speakerVector(options.reference);
        auto codes = encodeVoice(options.reference);
        referenceEmbeddings = embedCodes(codes);
        mx::eval(*speaker, *referenceEmbeddings, codes);
        cancel.check();
        // Discard the primer audio. Start each phrase from this same
        // decoder state, avoiding another pass over the reference.
        auto tail = range(codes, 1, std::max(0, codes.shape(1) - 25), codes.shape(1));
        mx::eval(decode(tail, primer));
        vector<Tensor> retained;
        for (auto& [_, t] : primer.history) retained.push_back(t);
        mx::eval(retained);
    }
    cancel.check();
    synthesize(tokenize("Hello."), cancel, [](Audio&&) {}, 2, true);
    mx::clear_cache();
}

}  // namespace hearsay
