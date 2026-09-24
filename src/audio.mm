#include "audio.h"
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace hearsay {

using std::runtime_error;

struct AudioIO::Ring {
    static constexpr size_t capacity = 65536;
    std::array<float, capacity> data;
    std::atomic<size_t> produced{0}, consumed{0};
    std::atomic_bool overflow{false};

    void push(const float *in, size_t count) {
        auto start = produced.load(std::memory_order_relaxed);
        if (start + count - consumed.load(std::memory_order_acquire) > capacity) {
            overflow.store(true);
            return;
        }
        size_t pos = start % capacity, n = std::min(count, capacity - pos);
        std::copy_n(in, n, data.data() + pos);
        std::copy_n(in + n, count - n, data.data());
        produced.store(start + count, std::memory_order_release);
    }
};

void AudioIO::capture(Ring& ring) {
    if (ring.overflow.exchange(false)) throw runtime_error("Microphone overflow. Restart listening.");
    size_t start = ring.consumed.load(std::memory_order_relaxed);
    size_t end = ring.produced.load(std::memory_order_acquire);
    if (end == start) return;
    auto input = converter.inputFormat;
    auto count = AVAudioFrameCount(end - start);
    auto pcm = [[AVAudioPCMBuffer alloc] initWithPCMFormat:input frameCapacity:count];
    if (!pcm) throw runtime_error("Cannot allocate microphone buffer");
    pcm.frameLength = count;
    float *out = pcm.floatChannelData[0];
    size_t pos = start % Ring::capacity, n = std::min<size_t>(count, Ring::capacity - pos);
    std::copy_n(ring.data.data() + pos, n, out);
    std::copy_n(ring.data.data(), count - n, out + n);
    ring.consumed.store(end, std::memory_order_release);

    auto size = AVAudioFrameCount(std::ceil(count * 16000. / input.sampleRate)) + 64;
    auto buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:converter.outputFormat frameCapacity:size];
    if (!buffer) throw runtime_error("Cannot allocate converted audio buffer");
    __block bool used = false;
    NSError *error = nil;
    auto status = [converter convertToBuffer:buffer error:&error
        withInputFromBlock:^AVAudioBuffer *(AVAudioPacketCount, AVAudioConverterInputStatus *state) {
            *state = used ? AVAudioConverterInputStatus_NoDataNow : AVAudioConverterInputStatus_HaveData;
            if (used) return nil;
            used = true;
            return pcm;
        }];
    if (status == AVAudioConverterOutputStatus_Error)
        throw runtime_error(error ? error.localizedDescription.UTF8String : "Microphone conversion failed");
    for (AVAudioFrameCount i = 0; i < buffer.frameLength; ++i) {
        samples[filled++] = buffer.floatChannelData[0][i];
        if (filled == samples.size()) {
            filled = 0;
            frame(samples);
        }
    }
}

void AudioIO::configure(bool microphone, bool enableProcessing) {
    engine = [[AVAudioEngine alloc] init];
    player = [[AVAudioPlayerNode alloc] init];
    output = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:24000 channels:1];
    uint64_t current = graph;
    AVAudioFormat *mono = nil;
    NSError *error = nil;
    if (microphone) {
        auto input = engine.inputNode;
        auto device = [input inputFormatForBus:0];
        if (!device.channelCount || !device.sampleRate) throw runtime_error("No microphone available");
        if (enableProcessing) {
            if (![input setVoiceProcessingEnabled:YES error:&error])
                throw runtime_error("Voice processing unavailable");
            input.voiceProcessingOtherAudioDuckingConfiguration =
                {NO, AVAudioVoiceProcessingOtherAudioDuckingLevelMin};
            processing = true;
        }
        auto hardware = [input outputFormatForBus:0];
        if (hardware.sampleRate <= 0 || !hardware.channelCount || hardware.interleaved ||
            hardware.commonFormat != AVAudioPCMFormatFloat32)
            throw runtime_error("Unsupported microphone format. Check Sound settings.");
        mono = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:hardware.sampleRate channels:1];
        auto target = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:16000 channels:1];
        converter = [[AVAudioConverter alloc] initFromFormat:mono toFormat:target];
        if (!converter) throw runtime_error("Cannot convert the microphone sample rate");

        auto ring = std::make_shared<Ring>();
        auto signal = dispatch_source_create(DISPATCH_SOURCE_TYPE_DATA_ADD, 0, 0, dispatch_get_main_queue());
        source = signal;
        dispatch_source_set_event_handler(signal, ^{
            if (graph != current) return;
            @autoreleasepool {
                try { capture(*ring); }
                catch (const std::exception& e) { failed(e.what()); }
            }
        });
        dispatch_resume(signal);
        auto sink = [[AVAudioSinkNode alloc] initWithReceiverBlock:
            ^OSStatus(const AudioTimeStamp*, AVAudioFrameCount n, const AudioBufferList *buffers) {
                if (n && buffers->mNumberBuffers && buffers->mBuffers[0].mData) {
                    ring->push((const float*)buffers->mBuffers[0].mData, n);
                    dispatch_source_merge_data(signal, 1);
                }
                return noErr;
            }];
        [engine attachNode:sink];
        [engine connect:input to:sink format:enableProcessing ? mono : hardware];
    }
    auto speakers = [engine.outputNode outputFormatForBus:0];
    if (speakers.sampleRate <= 0 || !speakers.channelCount)
        throw runtime_error("No playback device available");
    [engine attachNode:player];
    auto mixer = engine.mainMixerNode;
    [engine connect:player to:mixer format:output];
    // VoiceProcessingIO requires identical client formats in both directions.
    if (enableProcessing) [engine connect:mixer to:engine.outputNode format:mono];
    if (![engine startAndReturnError:&error])
        throw runtime_error(error ? error.localizedDescription.UTF8String : "Cannot start the audio engine");

    observer = [NSNotificationCenter.defaultCenter
        addObserverForName:AVAudioEngineConfigurationChangeNotification object:engine queue:nil
        usingBlock:^(NSNotification *) {
            dispatch_async(dispatch_get_main_queue(), ^{
                if (graph == current && !engine.running)
                    failed("Audio device changed. Send start to reopen the microphone.");
            });
        }];
}

void AudioIO::open(bool microphone) {
    if (!microphone && engine.running) return;
    close();
    for (bool processingEnabled : {true, false}) {
        if (processingEnabled && !microphone) continue;
        try {
            @try {
                configure(microphone, processingEnabled);
                return;
            } @catch (NSException *exception) {
                throw runtime_error(exception.reason.UTF8String ?: "Cannot configure audio");
            }
        } catch (const std::exception&) {
            // A failed voice-processing initialization leaves a broken
            // audio graph on some devices. Retry with fresh nodes.
            close();
            if (!processingEnabled) throw;
        }
    }
}

void AudioIO::play(std::span<const float> data) {
    if (!engine.running) throw runtime_error("Audio device is unavailable");
    auto pcm = [[AVAudioPCMBuffer alloc] initWithPCMFormat:output frameCapacity:AVAudioFrameCount(data.size())];
    if (!pcm) throw runtime_error("Cannot allocate a playback buffer");
    pcm.frameLength = AVAudioFrameCount(data.size());
    std::copy(data.begin(), data.end(), pcm.floatChannelData[0]);
    uint64_t current = generation;
    ++pending;
    @try {
        [player scheduleBuffer:pcm completionCallbackType:AVAudioPlayerNodeCompletionDataPlayedBack
             completionHandler:^(AVAudioPlayerNodeCompletionCallbackType) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (generation == current) {
                        --pending;
                        played();
                    }
                });
            }];
        if (!held && !player.playing) [player play];
    } @catch (NSException *exception) {
        throw runtime_error(exception.reason.UTF8String ?: "Cannot start playback");
    }
}

void AudioIO::hold(bool paused) {
    if (held == paused) return;
    held = paused;
    if (held) [player pause];
    else if (pending && engine.running) [player play];
}

void AudioIO::interrupt() {
    ++generation;
    pending = 0;
    held = false;
    [player stop];
}

void AudioIO::close() {
    ++graph;
    if (observer) [NSNotificationCenter.defaultCenter removeObserver:observer];
    observer = nil;
    interrupt();
    [engine stop];
    if (source) dispatch_source_cancel(source);
    source = nullptr;
    player = nil;
    engine = nil;
    converter = nil;
    processing = false;
    filled = 0;
}

}  // namespace hearsay
