#pragma once

#include <lame.h>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hearsay {

// One encoder per reply, accessed only by the background save queue.
// Hold compressed bytes until playback completes so interrupted replies
// never create files.
class MP3 {
public:
    void append(std::span<const float> samples);
    std::string save(const std::string& directory);

private:
    std::unique_ptr<lame_global_flags, decltype(&lame_close)> encoder{nullptr, lame_close};
    std::vector<unsigned char> bytes;
    bool failed = false;
};

}  // namespace hearsay
