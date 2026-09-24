#pragma once
#import <AVFoundation/AVFoundation.h>
#include "vad.h"
#include <functional>

namespace hearsay {

// All methods run on the main queue. The hardware callback only writes a
// bounded ring and wakes that queue, never waiting on MLX or allocating.
class AudioIO {
public:
    std::function<void(Detector::Frame)> frame;
    std::function<void()> played;
    std::function<void(std::string)> failed;

    void open(bool microphone);
    void play(std::span<const float> samples);
    void hold(bool paused);
    void interrupt();
    void close();
    bool drained() const { return pending == 0; }
    bool echoCancellation() const { return processing; }

private:
    struct Ring;
    AVAudioEngine *engine = nil;
    AVAudioPlayerNode *player = nil;
    AVAudioFormat *output = nil;
    AVAudioConverter *converter = nil;
    id observer = nil;
    dispatch_source_t source = nullptr;
    bool held = false, processing = false;
    size_t pending = 0, filled = 0;
    uint64_t generation = 0, graph = 0;
    Detector::Frame samples{};

    void configure(bool microphone, bool enableProcessing);
    void capture(Ring& ring);
};

}  // namespace hearsay
