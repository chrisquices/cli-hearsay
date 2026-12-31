#pragma once
#include "shared.hpp"

namespace hearsay {
// The macOS C API opens ONNX networks by path. Keep them in a private
// directory only during construction, including on a failed configuration.
struct Networks {
    std::string directory;
    Networks();
    ~Networks();
    std::string write(const char* file, Bytes bytes) const;
};
} // namespace hearsay
