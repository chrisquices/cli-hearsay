#import <Foundation/Foundation.h>
#include "models.h"
#include <cmath>

namespace hearsay {

static uint64_t tokenPair(int a, int b) {
    return (uint64_t(a) << 32) | uint32_t(b);
}

Model::Model(const Assets& assets, const Options& options) : options(options) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(192 * 1024 * 1024);
    @autoreleasepool {
        NSData *json = [NSData dataWithBytesNoCopy:(void*)assets.index.data()
                                            length:assets.index.size() freeWhenDone:NO];
        NSDictionary *info = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
        if (!info) throw std::runtime_error("Cannot read model index");
        NSDictionary *weights = info[@"weights"];
        const std::unordered_map<string, mx::Dtype> types{
            {"<u4", mx::uint32}, {"<f2", mx::float16}, {"<f4", mx::float32}
        };
        for (NSString *key in weights) {
            NSArray *entry = weights[key];
            auto type = types.at([entry[0] UTF8String]);
            size_t offset = [entry[1] unsignedLongLongValue];
            size_t size = mx::size_of(type);
            mx::Shape shape;
            for (NSNumber *d in entry[2]) {
                if (d.intValue <= 0 || size > assets.weights.size() / d.intValue)
                    throw std::runtime_error("Invalid tensor dimensions");
                shape.push_back(d.intValue);
                size *= d.intValue;
            }
            if (offset > assets.weights.size() - size || offset % 16384)
                throw std::runtime_error("Invalid tensor offset");
            // The mapping belongs to the process and outlives all inference.
            tensors.try_emplace(key.UTF8String, (void*)(assets.weights.data() + offset),
                                shape, type, [](void*) {});
        }
        for (NSString *token in info[@"tokens"]) {
            NSData *data = [[NSData alloc] initWithBase64EncodedString:token options:0];
            whisperWords.emplace_back((const char*)data.bytes, data.length);
        }
        for (NSNumber *n in info[@"suppress"]) suppress.push_back(n.intValue);
        if (options.language != "auto") {
            codecLanguage = languageID(options.language);
            whisperLanguage = [info[@"languages"][@(options.language.c_str())] intValue];
        }
        for (int i = 0; i < 256; ++i) bytes[i] = [info[@"bytes"][i] intValue];
        const auto& table = weight("bpe");
        auto data = table.data<uint32_t>();
        merges.reserve(table.shape(0));
        for (int i = 0; i < table.shape(0); ++i, data += 3)
            merges.emplace(tokenPair(data[0], data[1]), Merge{i, int(data[2])});
    }
}

vector<int> Model::tokenize(const string& text) const {
    @autoreleasepool {
        static NSRegularExpression *pieces = [NSRegularExpression
            regularExpressionWithPattern:@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"
            options:0 error:nil];
        NSString *s = [[[NSString alloc] initWithBytes:text.data() length:text.size()
                              encoding:NSUTF8StringEncoding] precomposedStringWithCanonicalMapping];
        if (!s || !pieces) throw std::runtime_error("Invalid text for speech");
        vector<int> ids;
        for (NSTextCheckingResult *m in [pieces matchesInString:s options:0 range:NSMakeRange(0, s.length)]) {
            auto raw = [[s substringWithRange:m.range] dataUsingEncoding:NSUTF8StringEncoding];
            vector<int> word;
            for (uint8_t c : std::span<const uint8_t>((const uint8_t*)raw.bytes, size_t(raw.length)))
                word.push_back(bytes[c]);
            while (word.size() > 1) {
                int best = INT_MAX;
                uint64_t pair = 0;
                int replacement = 0;
                for (size_t i = 1; i < word.size(); ++i) {
                    auto it = merges.find(tokenPair(word[i - 1], word[i]));
                    if (it != merges.end() && it->second.rank < best) {
                        best = it->second.rank;
                        pair = it->first;
                        replacement = it->second.token;
                    }
                }
                if (best == INT_MAX) break;
                size_t out = 0;
                for (size_t j = 0; j < word.size();) {
                    if (j+1 < word.size() && tokenPair(word[j], word[j+1]) == pair) {
                        word[out++] = replacement;
                        j += 2;
                    } else word[out++] = word[j++];
                }
                word.resize(out);
            }
            ids.insert(ids.end(), word.begin(), word.end());
        }
        return ids;
    }
}

string trim(const string& text) {
    @autoreleasepool {
        // A truncated preview may end halfway through a multibyte token.
        NSString *s = nil;
        for (size_t tail = 0; !s && tail <= std::min<size_t>(3, text.size()); ++tail)
            s = [[NSString alloc] initWithBytes:text.data() length:text.size() - tail
                                      encoding:NSUTF8StringEncoding];
        if (!s) return {};
        return [s stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet].UTF8String;
    }
}

const Tensor& Model::weight(const string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("Missing weight " + name);
    return it->second;
}

Tensor Model::bias(Tensor x, const string& path) const {
    auto it = tensors.find(path + ".bias");
    return it == tensors.end() ? x : x + it->second;
}

Tensor Model::linear(const Tensor& x, const string& path) const {
    auto& w = weight(path + ".weight");
    auto y = w.dtype() == mx::uint32
        ? mx::quantized_matmul(x, w, weight(path + ".scales"), weight(path + ".biases"), true, 64, 8)
        : mx::matmul(x, mx::transpose(w));
    return bias(std::move(y), path);
}

Tensor Model::norm(const Tensor& x, const string& path, float eps) const {
    return mx::fast::layer_norm(x, weight(path + ".weight"), weight(path + ".bias"), eps);
}

Tensor indices(std::span<const int> ids) {
    return Tensor(ids.data(), {int(ids.size())});
}

Tensor gelu(const Tensor& x) {
    return (x * 0.5f) * (1.0f + mx::erf(x * 0.70710678118f));
}

Tensor range(const Tensor& x, int axis, int start, int end) {
    auto stop = x.shape();
    mx::Shape begin(stop.size(), 0);
    begin[axis] = start;
    stop[axis] = end;
    return mx::slice(x, begin, stop);
}

Tensor heads(const Tensor& x, int dim) {
    return mx::transpose(mx::reshape(x, {1, x.shape(1), -1, dim}), {0, 2, 1, 3});
}

void KV::append(Tensor k, Tensor v, int window) {
    offset += k.shape(2);
    if (keys) {
        int start = window ? std::max(0, keys->shape(2) - window + 1) : 0;
        k = mx::concatenate({start ? range(*keys, 2, start, keys->shape(2)) : *keys, k}, 2);
        v = mx::concatenate({start ? range(*values, 2, start, values->shape(2)) : *values, v}, 2);
    }
    keys = std::move(k);
    values = std::move(v);
}

Tensor attend(const Tensor& q, const KV& kv, bool causal, int window) {
    auto out = mx::fast::scaled_dot_product_attention(
        q, *kv.keys, *kv.values, 1.0f / std::sqrt(float(q.shape(3))), window,
        causal && q.shape(2) > 1 ? "causal" : "");
    return mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {1, q.shape(2), -1});
}

Tensor Model::mels(std::span<const float> audio, bool whisper) const {
    int fft = whisper ? 400 : 1024;
    int hop = whisper ? 160 : 256;
    int pad = whisper ? 200 : 384;
    int samples = whisper ? 480000 : int(audio.size());
    vector<float> padded(samples + 2 * pad);
    std::copy_n(audio.data(), std::min<int>(samples, audio.size()), padded.data() + pad);
    for (int i = 1; i <= pad; ++i) {
        padded[pad - i] = padded[pad + i];
        padded[pad + samples - 1 + i] = padded[pad + samples - 1 - i];
    }
    auto signal = Tensor(padded.data(), {int(padded.size())});
    auto windows = mx::as_strided(signal, {samples / hop, fft}, {hop, 1}, 0);
    auto spectrum = mx::fft::rfft(windows * weight("hann." + std::to_string(fft)));
    auto power = mx::square(mx::abs(spectrum));
    auto mel = mx::matmul(whisper ? power : mx::sqrt(power + 1e-9f),
                          weight("mel." + std::to_string(fft)));
    if (!whisper) return mx::expand_dims(mx::log(mx::maximum(mel, Tensor(1e-5f))), 0);
    auto logMel = mx::log10(mx::maximum(mel, Tensor(1e-10f)));
    auto scaled = (mx::maximum(logMel, mx::max(logMel) - 8.0f) + 4.0f) * 0.25f;
    return mx::astype(mx::expand_dims(scaled, 0), mx::float16);
}

}  // namespace hearsay
