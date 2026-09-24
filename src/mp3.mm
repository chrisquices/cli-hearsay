#import <Foundation/Foundation.h>
#include "mp3.h"
#include <stdexcept>

namespace hearsay {

void MP3::append(std::span<const float> samples) {
    if (failed) return;
    if (!encoder) {
        encoder.reset(lame_init());
        auto handle = encoder.get();
        if (!handle || lame_set_num_channels(handle, 1) < 0 ||
            lame_set_in_samplerate(handle, 24000) < 0 ||
            lame_set_out_samplerate(handle, 24000) < 0 ||
            lame_set_mode(handle, MONO) < 0 || lame_set_brate(handle, 96) < 0 ||
            lame_init_params(handle) < 0) {
            failed = true;
            return;
        }
    }
    // LAME's documented maximum for an input block is 1.25 * N + 7200.
    int capacity = int((samples.size() * 5 + 3) / 4 + 7200);
    size_t offset = bytes.size();
    bytes.resize(offset + capacity);
    int count = lame_encode_buffer_ieee_float(encoder.get(), samples.data(), nullptr,
                                             int(samples.size()), bytes.data() + offset, capacity);
    if (count < 0) failed = true;
    else bytes.resize(offset + count);
}

std::string MP3::save(const std::string& directory) {
    if (failed || !encoder) throw std::runtime_error("MP3 encoding failed");
    size_t offset = bytes.size();
    bytes.resize(offset + 7200);
    int count = lame_encode_flush(encoder.get(), bytes.data() + offset, 7200);
    if (count < 0) throw std::runtime_error("Could not finish encoding MP3");
    bytes.resize(offset + count);
    // Record the encoder delay and end padding for gapless playback.
    size_t header = lame_get_lametag_frame(encoder.get(), bytes.data(), bytes.size());
    if (!header || header > bytes.size()) throw std::runtime_error("Invalid MP3 header");

    NSString *name = [NSString stringWithFormat:@"hearsay-%@.mp3", NSUUID.UUID.UUIDString];
    NSString *path = [@(directory.c_str()) stringByAppendingPathComponent:name];
    auto data = [NSData dataWithBytesNoCopy:bytes.data() length:bytes.size() freeWhenDone:NO];
    NSError *error = nil;
    if (![data writeToFile:path options:NSDataWritingAtomic error:&error]) {
        std::string message = error ? error.localizedDescription.UTF8String : path.UTF8String;
        throw std::runtime_error("Could not save MP3: " + message);
    }
    return path.UTF8String;
}

}  // namespace hearsay
