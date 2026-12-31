#include "speaker_verification.hpp"
#include "networks.hpp"
#include <cmath>
#include <fstream>
#include <numeric>
#include <fcntl.h>

namespace hearsay {
using std::runtime_error;
Speaker::Speaker(Bytes network) {
    Networks files;
    auto path=files.write("speaker.onnx",network);
    SherpaOnnxSpeakerEmbeddingExtractorConfig config{path.c_str(),1,0,"cpu"};
    model.reset(SherpaOnnxCreateSpeakerEmbeddingExtractor(&config));
    if (!model || SherpaOnnxSpeakerEmbeddingExtractorDim(model.get())!=int(reference.size()))
        throw runtime_error("Cannot load speaker verification model");
}

static void normalizeEmbedding(std::span<float> values) {
    double norm=std::sqrt(std::inner_product(values.begin(),values.end(),values.begin(),0.0));
    if (!std::isfinite(norm) || norm<=0) throw runtime_error("Invalid speaker embedding");
    for (float& v:values) v/=norm;
}

Speaker::Embedding Speaker::extract(std::span<const float> samples) const {
    auto p=model.get();
    std::unique_ptr<const SherpaOnnxOnlineStream,decltype(&SherpaOnnxDestroyOnlineStream)>
        stream(SherpaOnnxSpeakerEmbeddingExtractorCreateStream(p),SherpaOnnxDestroyOnlineStream);
    if (!stream || samples.empty() || samples.size()>INT_MAX) throw runtime_error("Invalid speaker audio");
    SherpaOnnxOnlineStreamAcceptWaveform(stream.get(),16000,samples.data(),int(samples.size()));
    SherpaOnnxOnlineStreamInputFinished(stream.get());
    if (!SherpaOnnxSpeakerEmbeddingExtractorIsReady(p,stream.get()))
        throw runtime_error("Insufficient speech for speaker verification");
    auto data=SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(p,stream.get());
    if (!data) throw runtime_error("Speaker embedding extraction failed");
    Embedding result;
    std::copy_n(data,result.size(),result.begin());
    SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(data);
    normalizeEmbedding(result);
    return result;
}

void Speaker::load(const string& path) {
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    if (!file || file.tellg()!=sizeof(reference) ||
        !file.seekg(0).read(reinterpret_cast<char*>(reference.data()),sizeof(reference)))
        throw runtime_error("Cannot read a 512-float speaker reference from "+path);
    normalizeEmbedding(reference);
}

void Speaker::enroll(const string& path,std::span<const float> samples) const {
    auto embedding=extract(samples);
    int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if (fd<0) throw runtime_error("Cannot create speaker reference: "+string(strerror(errno)));
    auto written=write(fd,embedding.data(),sizeof(embedding));
    if (close(fd)!=0 || written!=sizeof(embedding)) {
        unlink(path.c_str());
        throw runtime_error("Cannot save speaker reference");
    }
}

double Speaker::similarity(std::span<const float> samples) const {
    auto input=extract(samples);
    return std::clamp(std::inner_product(input.begin(),input.end(),reference.begin(),0.0),-1.,1.);
}

Json Enrollment::started() const {
    return {{"event","speaker_verification_enrollment_started"},{"target_seconds",target},
            {"text","This morning, I walked through the quiet streets before stopping at a small coffee shop. "
                    "The weather was surprisingly warm, and a gentle breeze moved through the trees. "
                    "I checked my messages, opened a few browser tabs, and started planning what I wanted to accomplish today."}};
}

bool Enrollment::append(const Detector::Frame& frame) {
    auto before=samples.size();
    auto count=std::min(frame.size(),target*rate-before);
    samples.insert(samples.end(),frame.begin(),frame.begin()+count);
    return before/(rate/2)!=samples.size()/(rate/2);
}
}
