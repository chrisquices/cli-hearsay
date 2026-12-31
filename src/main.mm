#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "shared.hpp"
#include <algorithm>
#include "contract.hpp"
#include <dlfcn.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace hearsay;
using std::string;
using std::runtime_error;

static Bytes mapImage() {
    uint32_t length = 0;
    _NSGetExecutablePath(nullptr, &length);
    std::vector<char> path(length);
    if (_NSGetExecutablePath(path.data(), &length)) throw runtime_error("Cannot locate hearsay");
    int fd = open(path.data(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw runtime_error("Cannot open executable");
    struct stat st{};
    void *data = MAP_FAILED;
    if (!fstat(fd, &st)) data = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) throw runtime_error("Cannot map embedded models");
    return {(const std::byte*)data, size_t(st.st_size)};
}

static Bytes asset(std::string_view name) {
    static Bytes image = mapImage();
    auto header = (const mach_header_64*)_dyld_get_image_header(0);
    auto p = (const char*)(header + 1);
    for (uint32_t i = 0; i < header->ncmds; ++i) {
        auto command = (const load_command*)p;
        if (command->cmd == LC_NOTE && command->cmdsize >= sizeof(note_command)) {
            auto note = (const note_command*)p;
            if (name == std::string_view(note->data_owner, strnlen(note->data_owner, 16)) &&
                note->offset <= image.size() && note->size <= image.size() - note->offset)
                return image.subspan(note->offset, note->size);
        }
        p += command->cmdsize;
    }
    throw runtime_error("Missing embedded resource " + string(name));
}

// dyld and Metal require filesystem paths. The engine stages the command
// models separately, only while opening a Zipformer recognizer.
static string directory;
static void releaseFiles() {
    if (directory.empty()) return;
    for (auto file : {"/engine.dylib", "/libmlx.dylib", "/mlx.metallib"})
        unlink((directory + file).c_str());
    rmdir(directory.c_str());
    directory.clear();
}

static Run loadRuntime() {
    string pattern = string(NSTemporaryDirectory().fileSystemRepresentation) + "/hearsay.XXXXXXXX";
    if (!mkdtemp(pattern.data())) throw runtime_error("Cannot create temporary runtime directory");
    directory = pattern;
    atexit(releaseFiles);
    for (auto file : {"libmlx.dylib", "mlx.metallib", "engine.dylib"}) {
        auto data = asset(file);
        int fd = open((directory + "/" + file).c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) throw runtime_error("Cannot create temporary runtime file");
        while (!data.empty()) {
            auto n = write(fd, data.data(), data.size());
            if (n == -1 && errno == EINTR) continue;
            if (n <= 0) {
                close(fd);
                throw runtime_error("Cannot write temporary runtime file");
            }
            data = data.subspan(n);
        }
        if (close(fd)) throw runtime_error("Cannot close temporary runtime file");
    }
    auto handle = dlopen((directory + "/engine.dylib").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw runtime_error(dlerror());
    auto run = (Run)dlsym(handle, "hearsay_run");
    if (!run) throw runtime_error(dlerror());
    return run;
}

static int startSession(const cli_contract::Input& input) {
    double started = now();

    if (!MTLCreateSystemDefaultDevice())
        throw runtime_error("HearSay requires access to a Metal device.");
    writeResponse({{"event", "loading"}});
    auto run = loadRuntime();
    Assets assets{asset("silero"), asset("bge"),
                  asset("vocab"), asset("phrases"), asset("classifier"),
                  asset("zip.encoder"), asset("zip.decoder"),
                  asset("zip.joiner"), asset("zip.tokens"), asset("zip.hints"), asset("speaker"),
                  asset("fullstop"), asset("fullstop.vocab"),
                  asset("itn.tag"), asset("itn.write"), asset("speech.index"), asset("speech.weights"), asset("zip.vocab"),
                  asset("whisper.index"), asset("whisper.weights")};
    return run(input.values.dump(), assets, started, releaseFiles);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        signal(SIGPIPE, SIG_IGN);
        try {
            return cli_contract::run(argc, argv, startSession);
        } catch (const std::exception& e) {
            writeResponse(nullptr, {{"id", "startup-error"}, {"message", e.what()}});
            return 1;
        }
    }
}
