#include "shared.hpp"
#include <mlx/mlx.h>

namespace hearsay {

// The streaming codec consumes [batch, frames, 16] and retains only the
// left context of each convolution, not all earlier audio in the turn.
Tensor SpeechModel::decode(const Tensor& codes, Decoder& state) const {
    auto quantized = [&](const string& name, int start, int count) {
        auto root = "decoder.quantizer." + name;
        auto lookup = [&](int layer) {
            auto& table = weight(root + ".layers." + std::to_string(layer) + ".codebook");
            return mx::take(table, mx::take(codes, start + layer, 2), 0);
        };
        auto sum = lookup(0);
        for (int i = 1; i < count; ++i) sum = sum + lookup(i);
        return linear(sum, root + ".output_proj");
    };
    auto conv = [&](Tensor x, const string& path, int dilation = 1, int groups = 1) {
        auto& w = weight(path + ".weight");
        int pad = (w.shape(1) - 1) * dilation;
        if (pad) {
            auto it = state.history.find(path);
            auto prev = it == state.history.end() ?
                mx::zeros({1, pad, x.shape(2)}, x.dtype()) : it->second;
            x = mx::concatenate({prev, x}, 1);
            state.history.insert_or_assign(path, mx::copy(range(x, 1, x.shape(1) - pad, x.shape(1))));
        }
        return bias(mx::conv1d(x, w, 1, 0, dilation, groups), path);
    };
    auto upsample = [&](const Tensor& x, const string& path, int stride) {
        auto& w = weight(path + ".weight");
        auto y = mx::conv_transpose1d(x, w, stride);
        auto length = stride * x.shape(1);
        auto overlap = w.shape(1) - stride;
        if (overlap) {
            auto tail = mx::copy(range(y, 1, length, length + overlap));
            y = range(y, 1, 0, length);
            auto it = state.history.find(path);
            if (it != state.history.end()) {
                auto head = range(y, 1, 0, overlap) + it->second;
                y = mx::concatenate({head, range(y, 1, overlap, length)}, 1);
            }
            // Add the bias only once, after overlap-add.
            state.history.insert_or_assign(path, tail);
        }
        return bias(y, path);
    };
    auto snake = [&](const Tensor& x, const string& path) {
        auto a = mx::exp(weight(path + ".alpha"));
        auto b = mx::exp(weight(path + ".beta"));
        return x + mx::square(mx::sin(x * a)) / (b + 1e-9f);
    };
    auto x = quantized("rvq_first", 0, 1) + quantized("rvq_rest", 1, 15);
    x = conv(x, "decoder.pre_conv.conv");
    x = linear(x, "decoder.pre_transformer.input_proj");
    x = transformer(x, "decoder.pre_transformer", state.cache);
    x = linear(x, "decoder.pre_transformer.output_proj");
    for (int i = 0; i < 2; ++i) {
        auto p = "decoder.upsample." + std::to_string(i);
        x = upsample(x, p + ".0.conv", 2);
        auto h = conv(x, p + ".1.dwconv.conv", 1, x.shape(2));
        h = norm(h, p + ".1.norm", 1e-6f);
        h = linear(gelu(linear(h, p + ".1.pwconv1")), p + ".1.pwconv2");
        x = x + h * weight(p + ".1.gamma");
    }
    x = conv(x, "decoder.decoder.0.conv");
    constexpr int strides[]{8, 5, 4, 3};
    for (int i = 0; i < 4; ++i) {
        string p = "decoder.decoder." + std::to_string(i + 1) + ".block.";
        x = upsample(snake(x, p + "0"), p + "1.conv", strides[i]);
        int dilation = 1;
        for (int j = 2; j <= 4; ++j, dilation *= 3) {
            auto r = p + std::to_string(j);
            auto h = conv(snake(x, r + ".act1"), r + ".conv1.conv", dilation);
            x = x + conv(snake(h, r + ".act2"), r + ".conv2.conv");
        }
    }
    auto wave = conv(snake(x, "decoder.decoder.5"), "decoder.decoder.6.conv");
    return mx::clip(wave, Tensor(-1.f), Tensor(1.f));
}

}  // namespace hearsay
