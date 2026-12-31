#pragma once
#include <utility>
#include <dispatch/dispatch.h>
#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <mlx/array.h>
#include <deque>
#include <functional>
#include <memory>
#include <map>
#include <sherpa-onnx/c-api.h>

#include <nlohmann/json.hpp>
#include <cerrno>
#include <cstdlib>
#include <unistd.h>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <optional>
#include <span>
#include <string>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace hearsay {

inline void writeResponse(nlohmann::json result, nlohmann::json error = nullptr) {
    nlohmann::json response{{"result", std::move(result)}, {"error", std::move(error)}};
    auto data = response.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    data.push_back('\n');
    const int destination = STDOUT_FILENO;
    size_t offset = 0;
    while (offset < data.size()) {
        auto n = write(destination, data.data() + offset, data.size() - offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) exit(1);
        offset += n;
    }
}

inline double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

using Json = nlohmann::json;

struct Options {
    bool commands, dictation, diagnostics, verifySpeaker, speech;
    std::optional<float> temperature;
    std::string voice, saveAudio;
    std::string speakerReference;
    std::optional<double> similarityThreshold;
    int micSilenceMs;
    std::optional<int> commandSilenceMs, dictationTimeout;
    explicit Options(const Json& fields, const Options* current = nullptr);
    Json describe() const;
};

using Bytes = std::span<const std::byte>;

struct Assets {
    Bytes silero, bge, vocab, phrases, classifier;
    Bytes zipEncoder, zipDecoder, zipJoiner, zipTokens, zipHints, speaker;
    Bytes fullstop, fullstopVocab, itnTagger, itnVerbalizer, index, weights, zipVocab;
    Bytes whisperIndex, whisperWeights;
};

using Run = int (*)(const std::string&, const Assets&, double startedAt, void (*releaseFiles)());


using std::string;
using std::vector;

// A plan contains data only. Matching it never posts events or opens applications.
enum class Kind {
    Shortcut, Menu, OpenApp, QuitApp, OpenSite, Search, Type, Click, Scroll, Stop,
    Pause, Resume, Speed, Reverse, Extend, Repeat, Undo, Restore, Media, Window
};
struct Action {
    Kind kind;
    string id, group, value, target;
    int count = 1;
    double speed = 1, seconds = 0;
    bool continuous = false;
    Json describe() const;
};

struct Definition {
    Action action;
    vector<string> phrases;
    bool semantic=true;
    vector<string> exactOnly;
};
struct CommandFailure : std::runtime_error {
    string reason;
    CommandFailure(string code,const string& message) : std::runtime_error(message),reason(std::move(code)) {}
};
inline Json failureDetails(const std::exception& e) {
    auto failure=dynamic_cast<const CommandFailure*>(&e);
    return {{"reason",failure?failure->reason:"execution-error"},{"message",e.what()}};
}
struct Match {
    std::optional<Action> action;
    string normalized, example;
    bool exact=false;
    Json failure;
    Json diagnostics;
};

const vector<Definition>& definitions();
string normalize(string text);
string appGroup(const string& bundle);
string appBundle(const string& name);
string browserName(const string& bundle);
struct App { string group, bundle, name; vector<string> aliases; };
extern const vector<App> apps;
extern const std::map<string,string> sites;
const vector<string>& appFamilies(const string& group);
bool browser(const string& group);
const App* namedApp(const string& name);
extern const std::map<string,vector<string>> zipformerHints;
Json commandCatalog();
std::optional<Action> commandBinding(const string& id, const string& bundle);

class Semantic {
    class Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Semantic(const Assets& assets);
    ~Semantic();
    void select(Match& match, const string& query, const vector<size_t>& candidates);
    static void buildIndex(Bytes bge, Bytes vocab, const string& destination);
};
Match matchCommand(const string& text, const string& bundle, Semantic& semantic,
                   bool (*installed)(const string&), bool diagnostics);

struct Focus {
    int pid = 0;
    string bundle;
    bool operator==(const Focus&) const = default;
};
Focus frontmost();

bool appInstalled(const string& name);
void requireAccessibility();

using Verification = std::function<bool()>;
class NumberFormatter {
    class Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit NumberFormatter(const Assets&);
    ~NumberFormatter();
    string normalize(const string& text) const;
    static bool startsNumber(const string& word);
};

class UnigramTokenizer {
    struct Token { int id; float score; };
    std::unordered_map<string,Token> vocab;
    size_t longest=0;
public:
    struct Piece { int id; size_t begin,end; };
    UnigramTokenizer(Bytes data,int first);
    vector<Piece> tokenize(const string& input) const;
};

class FullStop {
    class Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit FullStop(const Assets&);
    ~FullStop();
    string format(const string& text) const;
};

#ifdef __OBJC__
struct TextTarget {
    Focus focus;
    id field=nullptr;
    static TextTarget current(const Focus&);
    bool sameField(const TextTarget&) const;
    void insert(const string&) const;
    Verification type(const string&) const;
    void pressReturn() const;
};

// Main queue only. The input stream and decoder stay alive across mode switches.
class Dictation {
    dispatch_source_t timer;
    TextTarget target;
    TextTarget destination;
    vector<string> previous;
    size_t written=0;
    bool separate=false;
    double quietSince=0;
public:
    Dictation(int seconds,std::function<void()> expire);
    ~Dictation();
    const string& application() const { return target.focus.bundle; }
    bool submitPending=false;
    bool speaking() const { return !quietSince; }
    const TextTarget& submissionTarget() const { return destination; }
    void begin();
    void silence(int seconds);
    void retime(int seconds);
    string update(const string& text,bool final,Verification& check);
    enum class Control { None, Enter, Exit, Submit };
    static string normalizedPhrase(const string& text);
    static Control control(const string& text);
};
#endif

// One controller per session, confined to the main dispatch queue.
class Desktop {
    struct State;
    std::unique_ptr<State> state;
public:
    Desktop(const Options& options, std::function<void(Json)> report);
    ~Desktop();
    void execute(Action action, Focus focus, int64_t turn);
    void cancel();
    Json status() const;
};

// Only the inference queue touches the decoder. Each utterance has its
// own beam, even if the next one begins while a final result is pending.
class Zipformer {
public:
    static constexpr auto method = "modified_beam_search";
    static constexpr int paths = 4;
    // This checkpoint reads 39 feature frames, advancing 32 at a time.
    static constexpr size_t firstChunk = 40 * 160;
    static constexpr size_t stride = 32 * 160;

    struct Stream {
        std::unique_ptr<const SherpaOnnxOnlineStream, decltype(&SherpaOnnxDestroyOnlineStream)>
            handle{nullptr, SherpaOnnxDestroyOnlineStream};
        size_t samples = 0;
        double seconds = 0;
    };

    explicit Zipformer(const Assets& assets);
    static string vocabulary(Bytes vocab,const Json& words);
    Stream start(const string& group,const string& custom={}) const;
    std::string decode(Stream& stream, std::span<const float> samples, bool final, int silenceMs) const;

private:
    std::map<string,string> hints;
    std::unique_ptr<const SherpaOnnxOnlineRecognizer, decltype(&SherpaOnnxDestroyOnlineRecognizer)>
        recognizer{nullptr, SherpaOnnxDestroyOnlineRecognizer};
};

class Detector {
public:
    using Frame = std::array<float, 512>;
    enum class Action { none, started, ended };
    explicit Detector(Bytes model);
    ~Detector();
    void reset();
    Action process(Frame frame, int silenceMs);
    void queued(std::span<const float> samples);
    void played();
    void interrupted();
    void clearPlayback();
    bool speechFrame() const { return active && quiet==0; }
    bool recording() const { return active; }
    std::span<const float> samples() const { return audio; }
    void clearAudio() { audio.clear(); }

private:
    class Silero;
    std::unique_ptr<Silero> vad;
    std::deque<vector<float>> upcoming, recent;
    Frame previous{};
    int tail=0;
    bool matches(const Frame& frame) const;
    std::deque<Frame> history;
    vector<float> audio;
    int64_t quiet = 0;
    int voiced = 0;
    float noise = 0.0005f;
    bool active = false;
    static float frameLevel(const Frame& frame);
};

class AudioIO {
    struct Capture;
    std::unique_ptr<Capture> capture;
public:
    AudioIO();
    ~AudioIO();
    std::function<void(Detector::Frame)> frame;
    std::function<void(const string&)> failed;
    std::function<void()> played;
    void open(bool microphone=true);
    void play(std::span<const float> data);
    void interrupt();
    bool drained() const;
    void close();
    bool echoCancellation() const;
};

// MLX streams belong to the thread that created them. A serial dispatch
// queue orders jobs but may run successive audio frames on different threads.
class InferenceWorker {
    std::mutex mutex;
    std::condition_variable available;
    std::deque<dispatch_block_t> pending;
    std::thread worker;

public:
    InferenceWorker();
    ~InferenceWorker();
    void submit(dispatch_block_t job);
};

namespace mx = mlx::core;
using Tensor = mx::array;
using Audio = vector<float>;
using AudioSink = std::function<void(Audio&&)>;

// The main queue signals cancellation. Only the synthesis worker touches the speech model.
struct Cancel {
    std::atomic_bool requested{false};
    struct Cancelled {};
    void check() const { if (requested.load(std::memory_order_relaxed)) throw Cancelled{}; }
};

struct KV {
    std::optional<Tensor> keys, values;
    int offset = 0;
    void append(Tensor k, Tensor v, int window = 0);
};
using Cache = vector<KV>;

class AudioWeights {
    std::unordered_map<string, Tensor> tensors;
protected:
    void loadWeights(Bytes data,const Json& entries);
    const Tensor& weight(const string& name) const;
    Tensor linear(const Tensor& x, const string& path) const;
    Tensor bias(Tensor x, const string& path) const;
    Tensor norm(const Tensor& x, const string& path, float eps = 1e-5f) const;
    Tensor mels(std::span<const float> audio, bool whisper=false) const;
};

class Whisper : private AudioWeights {
    vector<string> whisperWords;
    vector<int> suppress;
    string recognize(std::span<const float> audio,const Cancel& cancel) const;
    Tensor whisperBlock(Tensor x,const string& path,KV* self=nullptr,KV* cross=nullptr,
                        const Tensor* context=nullptr) const;
public:
    explicit Whisper(const Assets& assets);
    string transcribe(std::span<const float> audio,const Cancel& cancel) const;
};

class SpeechModel : private AudioWeights {
public:
    SpeechModel(const Assets& assets, const Options& options);
    void warmup(const Assets& assets, const Cancel& cancel);
    void setTemperature(float value) { options.temperature = value; }
    void speak(const string& text, const Cancel& cancel, const AudioSink& emit) const;

private:
    Options options;

    struct Merge { int rank, token; };
    std::unordered_map<uint64_t, Merge> merges;
    std::array<int, 256> bytes;
    vector<int> referenceText;
    std::optional<Tensor> speaker, referenceEmbeddings;

    vector<int> tokenize(const string& text) const;
    Tensor transformer(Tensor x, const string& path, Cache& cache) const;
    Tensor embedCodes(const Tensor& codes) const;
    Tensor prompt(const vector<int>& text, Tensor& textPad) const;
    void synthesize(const vector<int>& text, const Cancel& cancel,
                    const AudioSink& emit, int maxFrames, bool warmup) const;
    void prepareVoice(const Assets& assets, const Cancel& cancel);
    void prepareSpeaker(const Audio& samples, const Cancel& cancel);
    Tensor speakerVector(std::span<const float> audio) const;
    Tensor encodeVoice(std::span<const float> audio) const;
    struct Decoder {
        Cache cache{8};
        std::unordered_map<string, Tensor> history;
    };
    Decoder primer;
    Tensor decode(const Tensor& codes, Decoder& state) const;
};

Tensor range(const Tensor& x, int axis, int start, int end);
Tensor heads(const Tensor& x, int dim);
Tensor attend(const Tensor& q, const KV& kv, bool causal, int window = -1);
Tensor gelu(const Tensor& x);
Tensor indices(std::span<const int> ids);
string trim(const string& text);

class Playback {
    struct Reply;
    AudioIO& audio;
    std::function<void(Json)> emit;
    std::function<void(string,int64_t)> error;
    std::unique_ptr<Reply> reply;
    std::unique_ptr<InferenceWorker> worker;
    std::unique_ptr<SpeechModel> model;
    std::shared_ptr<Cancel> loading;
    int64_t lastTurn=0;
    void checkPlayback();
    void receiveAudio(std::shared_ptr<Cancel> token, std::shared_ptr<Audio> part);

public:
    enum class Output { queued, played, interrupted };
    std::function<void(Output,std::shared_ptr<Audio>)> track;
    Playback(AudioIO&,std::function<void(Json)>,std::function<void(string,int64_t)>);
    ~Playback();
    bool active() const { return bool(reply); }
    bool configuring() const { return bool(loading); }
    void configure(Assets assets,Options next,std::function<void(string)> done);
    void interrupt();
    void shutdown(dispatch_block_t done);
    void request(const string& op,Json fields,const Options& options,bool listening);
};

} // namespace hearsay
