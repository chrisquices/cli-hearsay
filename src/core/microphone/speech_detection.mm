#include "shared.hpp"
#include <Accelerate/Accelerate.h>
#include <mlx/mlx.h>
#include <cmath>
#include <cstring>

namespace hearsay {
namespace mx = mlx::core;

// MLX Audio Silero v6, 16 kHz branch. Each step consumes 512 new samples
// and the preceding 64, then produces one probability and one recurrent state.
class Detector::Silero {
    using Weights = std::map<string,mx::array>;
    struct Convolution {
        mx::array kernel, bias;
        int stride;
        Convolution(const Weights& w, const string& name, int step)
            : kernel(w.at(name+".weight")), bias(w.at(name+".bias")), stride(step) {}
    };
    mx::array stft, inputWeights, recurrentWeights, bias;
    std::array<Convolution,4> layers;
    Convolution output;
    std::array<float,64> context{};
    mx::array hidden = mx::zeros({1,128});
    mx::array cell = mx::zeros({1,128});

    static Weights load(Bytes data) {
        Weights weights;
        uint64_t length;
        if (data.size()<sizeof(length)) throw std::runtime_error("Missing Silero header");
        std::memcpy(&length,data.data(),sizeof(length));
        data=data.subspan(sizeof(length));
        if (length>data.size()) throw std::runtime_error("Truncated Silero header");
        auto header=reinterpret_cast<const char*>(data.data());
        auto manifest=Json::parse(header,header+length);
        data=data.subspan(length);
        for (const auto& [name,tensor]:manifest.items()) {
            if (name=="__metadata__") continue;
            auto offsets=tensor.at("data_offsets").get<std::array<size_t,2>>();
            auto shape=tensor.at("shape").get<vector<int>>();
            size_t bytes=sizeof(float);
            for (int n:shape) {
                if (n<=0 || bytes>data.size()/n) throw std::runtime_error("Invalid Silero shape");
                bytes*=n;
            }
            if (tensor.at("dtype")!="F32" || offsets[1]>data.size() || offsets[0]>offsets[1] ||
                offsets[1]-offsets[0]!=bytes) throw std::runtime_error("Invalid Silero weights");
            weights.try_emplace(name,reinterpret_cast<const float*>(data.data()+offsets[0]),
                                mx::Shape(shape.begin(),shape.end()),mx::float32);
        }
        return weights;
    }

    explicit Silero(const Weights& w)
        : stft(w.at("vad_16k.stft_conv.weight")),
          inputWeights(mx::transpose(w.at("vad_16k.lstm.Wx"))),
          recurrentWeights(mx::transpose(w.at("vad_16k.lstm.Wh"))),
          bias(w.at("vad_16k.lstm.bias")),
          layers{{{w,"vad_16k.conv1",1}, {w,"vad_16k.conv2",2},
                  {w,"vad_16k.conv3",2}, {w,"vad_16k.conv4",1}}},
          output(w,"vad_16k.final_conv",1) {}

public:
    explicit Silero(Bytes data) : Silero(load(data)) {
        @autoreleasepool { score(Frame{}); }
        reset();
    }
    void reset() {
        context.fill(0);
        hidden=mx::zeros({1,128});
        cell=mx::zeros({1,128});
    }
    float score(const Frame& frame) {
        std::array<float,640> window;
        std::copy(context.begin(),context.end(),window.begin());
        std::copy(frame.begin(),frame.end(),window.begin()+64);
        std::copy_n(frame.rbegin()+1,64,window.begin()+576);
        std::copy_n(frame.end()-64,64,context.begin());
        auto input=mx::array(window.data(),{1,640,1},mx::float32);
        auto parts=mx::split(mx::conv1d(input,stft,128),2,2);
        auto x=mx::sqrt(mx::square(parts[0])+mx::square(parts[1]));
        const mx::array zero(0.f);
        for (const auto& layer:layers)
            x=mx::maximum(mx::conv1d(x,layer.kernel,layer.stride,1)+layer.bias,zero);
        auto gates=mx::matmul(mx::reshape(x,{1,128}),inputWeights)
                  +mx::matmul(hidden,recurrentWeights)+bias;
        auto g=mx::split(gates,4,1);
        cell=mx::sigmoid(g[1])*cell+mx::sigmoid(g[0])*mx::tanh(g[2]);
        hidden=mx::sigmoid(g[3])*mx::tanh(cell);
        auto logits=mx::conv1d(mx::reshape(mx::maximum(hidden,zero),{1,1,128}),
                               output.kernel)+output.bias;
        auto probability=mx::sigmoid(logits);
        mx::eval(probability,hidden,cell);
        return probability.item<float>();
    }
};

// These small 32 ms frames are faster on CPU. Restore BGE's GPU stream
// before leaving each detector call on the shared inference thread.
Detector::Detector(Bytes model) {
    mx::StreamContext cpu(mx::Device::cpu);
    vad=std::make_unique<Silero>(model);
}
Detector::~Detector()=default;
void Detector::reset() {
    mx::StreamContext cpu(mx::Device::cpu);
    vad->reset();
    history.clear();
    audio.clear();
    quiet=voiced=0;
    active=false;
    noise=.0005f;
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
        float threshold = emphasis ? 0.60f : 0.75f;
        for (int i = 0; i < n; ++i) {
            if (dots[i] * dots[i] > threshold * threshold * (energy * level + 1e-12)) return true;
            energy += double(x[i + width] * x[i + width]) - double(x[i] * x[i]);
        }
    }
    return false;
}

void Detector::clearPlayback() {
    upcoming.clear();
    recent.clear();
    previous.fill(0);
    tail=0;
}

Detector::Action Detector::process(Frame frame,int silenceMs) {
    // Match before Silero and pre-roll so leaked words never enter Zipformer.
    bool playback=!upcoming.empty() || tail>0;
    if (playback) {
        bool echo=!active && matches(frame);
        previous=frame;
        if (echo) frame.fill(0);
        if (upcoming.empty() && --tail==0) clearPlayback();
    }
    mx::StreamContext cpu(mx::Device::cpu);
    float p=vad->score(frame);
    if (active) {
        audio.insert(audio.end(),frame.begin(),frame.end());
        quiet=p>=.36f ? 0 : quiet+int64_t(frame.size());
        if (quiet<int64_t(silenceMs)*16) return Action::none;
        active=false;
        quiet=0;
        vad->reset();
        return Action::ended;
    }
    constexpr int onset=4;
    history.push_back(frame);
    if (history.size()>8+onset) history.pop_front();
    float level=frameLevel(frame);
    if (!playback && p<.2f) noise+=.04f*(std::min(level,.004f)-noise);
    voiced=level>=std::max(.001f,noise*2.5f) && p>=.62f ? voiced+1 : 0;
    if (voiced<onset) return Action::none;
    active=true;
    voiced=0;
    for (const auto& part:history) audio.insert(audio.end(),part.begin(),part.end());
    history.clear();
    return Action::started;
}

float Detector::frameLevel(const Frame& frame) {
    float mean, square;
    vDSP_meanv(frame.data(), 1, &mean, frame.size());
    vDSP_measqv(frame.data(), 1, &square, frame.size());
    return std::sqrt(std::max(0.f, square - mean * mean));
}

}  // namespace hearsay
