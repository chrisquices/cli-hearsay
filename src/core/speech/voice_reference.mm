#import <Foundation/Foundation.h>
#import <AudioToolbox/AudioToolbox.h>
#include "shared.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <sys/stat.h>
#include <stdexcept>

namespace hearsay {
using std::runtime_error;

static void checkAudio(OSStatus code) {
    if (code != noErr) throw runtime_error("Cannot decode the reference voice (Core Audio " +
                                           std::to_string(code) + ")");
}

static std::vector<float> decodeReference(NSURL *url, bool mp3, int rate) {
    ExtAudioFileRef file = nullptr;
    checkAudio(ExtAudioFileOpenURL((__bridge CFURLRef)url, &file));
    struct Close { ExtAudioFileRef f; ~Close() { ExtAudioFileDispose(f); } } close{file};
    AudioFileID id = nullptr;
    UInt32 size = sizeof(id);
    checkAudio(ExtAudioFileGetProperty(file, kExtAudioFileProperty_AudioFile, &size, &id));
    AudioFileTypeID format = 0;
    size = sizeof(format);
    checkAudio(AudioFileGetProperty(id, kAudioFilePropertyFileFormat, &size, &format));
    if (format != (mp3 ? kAudioFileMP3Type : kAudioFileWAVEType))
        throw runtime_error("Reference file contents must match the MP3 or WAV extension");
    AudioStreamBasicDescription pcm{};
    pcm.mSampleRate = rate;
    pcm.mFormatID = kAudioFormatLinearPCM;
    pcm.mFormatFlags = kAudioFormatFlagsNativeFloatPacked;
    pcm.mBytesPerPacket = pcm.mBytesPerFrame = sizeof(float);
    pcm.mFramesPerPacket = pcm.mChannelsPerFrame = 1;
    pcm.mBitsPerChannel = 32;
    checkAudio(ExtAudioFileSetProperty(file, kExtAudioFileProperty_ClientDataFormat, sizeof(pcm), &pcm));
    // Bound decoder work even for an hour-long file passed as a voice sample.
    std::vector<float> audio(60 * rate);
    size_t offset = 0;
    while (offset < audio.size()) {
        UInt32 count = UInt32(std::min<size_t>(8192, audio.size() - offset));
        AudioBufferList buffers{1, {{1, UInt32(count * sizeof(float)), audio.data() + offset}}};
        checkAudio(ExtAudioFileRead(file, &count, &buffers));
        if (!count) break;
        offset += count;
    }
    audio.resize(offset);
    if (offset < size_t(rate / 4)) throw runtime_error("Reference voice is too short to encode");
    float peak = 0;
    for (float sample : audio) {
        if (!std::isfinite(sample)) throw runtime_error("Invalid reference audio samples");
        peak = std::max(peak, std::abs(sample));
    }
    if (peak < 1e-5f) throw runtime_error("Reference voice contains silence only");
    return audio;
}

void SpeechModel::prepareVoice(const Assets& assets, const Cancel& cancel) {
    if (options.voice.empty()) return;
    const auto& path = options.voice;
    NSString *name = [NSString stringWithUTF8String:path.c_str()];
    NSString *ext = name.pathExtension.lowercaseString;
    bool mp3 = [ext isEqualToString:@"mp3"];
    if (!mp3 && ![ext isEqualToString:@"wav"])
        throw runtime_error("--speech-voice-reference accepts only .mp3 and .wav");
    NSURL *url = [NSURL fileURLWithPath:name.stringByExpandingTildeInPath];
    struct stat st{};
    if (stat(url.fileSystemRepresentation, &st) || !S_ISREG(st.st_mode))
        throw runtime_error("Reference voice must be a readable file");
    auto input = decodeReference(url, mp3, 16000);
    {
        Detector detector(assets.silero);
        Detector::Frame frame;
        for (size_t i=0; i+frame.size()<=input.size(); i+=frame.size()) {
            cancel.check();
            std::copy_n(input.data()+i,frame.size(),frame.begin());
            if (detector.process(frame,options.micSilenceMs)==Detector::Action::started) break;
        }
        if (!detector.recording()) throw runtime_error("No speech detected in the reference voice");
        auto text = Whisper(assets).transcribe(input,cancel);
        if (text.empty()) throw runtime_error("No words detected in the reference voice");
        referenceText = tokenize(text);
    }
    cancel.check();
    prepareSpeaker(decodeReference(url, mp3, 24000), cancel);
}

} // namespace hearsay
