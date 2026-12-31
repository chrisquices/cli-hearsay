#import <Foundation/Foundation.h>
#include "networks.hpp"

namespace hearsay {
Networks::Networks() : directory(std::string(NSTemporaryDirectory().fileSystemRepresentation) + "/hearsay.asr.XXXXXXXX") {
    if (!mkdtemp(directory.data())) throw std::runtime_error("Cannot stage audio models");
}
Networks::~Networks() {
    [NSFileManager.defaultManager removeItemAtPath:@(directory.c_str()) error:nil];
}
std::string Networks::write(const char* file, Bytes bytes) const {
    auto path = directory + "/" + file;
    NSData *data = [NSData dataWithBytesNoCopy:const_cast<std::byte*>(bytes.data())
                                       length:bytes.size() freeWhenDone:NO];
    if (bytes.empty() || ![data writeToFile:@(path.c_str()) options:NSDataWritingWithoutOverwriting error:nil])
        throw std::runtime_error("Cannot write audio model " + std::string(file));
    return path;
}
} // namespace hearsay
