#import <Foundation/Foundation.h>
#include "shared.hpp"
#include <lame.h>
#include <semaphore>

namespace hearsay {
using std::runtime_error;
using Turn = int64_t;
using Token = std::shared_ptr<Cancel>;

namespace {
// One encoder per reply, accessed only by the synthesis worker.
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
} // namespace

struct Playback::Reply {
    Turn turn;
    bool outputOnly, diagnostics;
    Token token = std::make_shared<Cancel>();
    // Limit how far Qwen can run ahead of the speakers for long messages.
    using Slots = std::counting_semaphore<>;
    std::shared_ptr<Slots> slots = std::make_shared<Slots>(32);
    std::shared_ptr<MP3> mp3;
    string saveDirectory;
    double requested, generationSeconds = 0;
    size_t frames = 0, jobs = 0;
    bool finished = false, speaking = false;
    Reply(Turn value, double began) : turn(value), requested(began) {}
};

Playback::Playback(AudioIO& io,std::function<void(Json)> report,std::function<void(string,Turn)> fail)
    : audio(io),emit(std::move(report)),error(std::move(fail)) {
    audio.played=[this] {
        if (!reply) return;
        if (!reply->outputOnly) track(Output::played,{});
        reply->slots->release();
        checkPlayback();
    };
}
Playback::~Playback() = default;

void Playback::configure(Assets assets,Options next,std::function<void(string)> done) {
    interrupt();
    if (!worker) worker=std::make_unique<InferenceWorker>();
    auto token=loading=std::make_shared<Cancel>();
    worker->submit(^{
        string problem;
        try {
            std::unique_ptr<SpeechModel> candidate;
            if (next.speech) {
                candidate=std::make_unique<SpeechModel>(assets,next);
                candidate->warmup(assets,*token);
            }
            model=std::move(candidate);
        } catch (const Cancel::Cancelled&) { return; }
        catch (const std::exception& e) { problem=e.what(); }
        dispatch_async(dispatch_get_main_queue(),^{
            if (token->requested) return;
            loading.reset();
            done(problem);
        });
    });
}

void Playback::shutdown(dispatch_block_t done) {
    interrupt();
    if (loading) loading->requested=true;
    if (!worker) return done();
    worker->submit(^{
        model.reset();
        dispatch_async(dispatch_get_main_queue(),done);
    });
}

void Playback::interrupt() {
    if (!reply) return;
    reply->token->requested=true;
    reply->slots->release();
    audio.interrupt();
    if (!reply->outputOnly) track(Output::interrupted,{});
    if (reply->outputOnly) audio.close();
    emit({{"event","interrupted"},{"turn",reply->turn}});
    reply.reset();
}

void Playback::checkPlayback() {
    if (!reply || !reply->finished || reply->jobs || !audio.drained()) return;
    auto current=reply->turn;
    Json event{{"event","playback_finished"},{"turn",current}};
    if (reply->diagnostics) {
        event["audio_ms"]=reply->frames/24;
        event["generation_ms"]=reply->generationSeconds*1000;
        event["elapsed_ms"]=(now()-reply->requested)*1000;
    }
    if (reply->outputOnly) audio.close();
    auto completed=std::shared_ptr<Reply>(std::move(reply));
    if (!completed->mp3) return emit(event);
    worker->submit(^{
        auto result=event;
        string problem;
        try { result["audio_path"]=completed->mp3->save(completed->saveDirectory); }
        catch (const std::exception& e) { problem=e.what(); }
        dispatch_async(dispatch_get_main_queue(),^{
            if (!problem.empty()) error(problem,current);
            emit(result);
        });
    });
}

void Playback::receiveAudio(Token token,std::shared_ptr<Audio> part) {
    if (token->requested) return;
    try {
        audio.play(*part);
        if (!reply->outputOnly) track(Output::queued,part);
        reply->frames+=part->size();
        if (!reply->speaking) {
            reply->speaking=true;
            Json event{{"event","speaking"},{"turn",reply->turn}};
            if (reply->diagnostics) event["first_audio_ms"]=(now()-reply->requested)*1000;
            emit(event);
        }
    } catch (const std::exception& e) {
        error(e.what(),reply->turn);
        interrupt();
    }
}

void Playback::request(const string& op,Json fields,const Options& options,bool listening) {
    if (!options.speech || loading) throw runtime_error("Wait for speech to be enabled");
    Turn id=0;
    if (fields.contains("turn")) {
        auto value=fields.at("turn");
        if (!value.is_number_integer() || value<1 || value>9007199254740991LL)
            throw runtime_error("turn must be a positive integer");
        id=value.get<Turn>();
        fields.erase("turn");
    }
    if (op=="speech-finish") {
        if (!fields.empty() || !id || !reply || reply->turn!=id || reply->finished)
            throw runtime_error("Expected the turn of an open reply");
        reply->finished=true;
        return checkPlayback();
    }
    if (fields.size()!=1 || !fields.contains("text") || !fields.at("text").is_string())
        throw runtime_error("speech-speak expects text and an optional turn");
    auto text=fields.at("text").get<string>();
    if (text.find(char(0))!=string::npos || text.size()>8192 || (text=trim(text)).empty())
        throw runtime_error("Expected 1 to 8192 bytes of speech text without NUL");
    if (reply && (!id || id!=reply->turn || reply->finished))
        throw runtime_error("Finish or interrupt the current reply first");
    if (!reply) {
        if (id && id<=lastTurn) throw runtime_error("Stale or closed turn");
        double began=now();
        if (!listening) audio.open(false);
        lastTurn=id ? id : lastTurn+1;
        reply=std::make_unique<Reply>(lastTurn,began);
        reply->outputOnly=!listening;
        reply->diagnostics=options.diagnostics;
        reply->finished=!id;
        if (!options.saveAudio.empty()) {
            reply->saveDirectory=options.saveAudio;
            reply->mp3=std::make_shared<MP3>();
        }
    }
    auto mp3=reply->mp3;
    auto temperature=*options.temperature;
    if (reply->jobs >= 64) throw runtime_error("Too many queued phrases");
    ++reply->jobs;
    auto token = reply->token;
    auto slots = reply->slots;
    auto current = reply->turn;
    worker->submit(^{
        @autoreleasepool {
            if (token->requested) return;
            dispatch_async(dispatch_get_main_queue(), ^{
                if (!token->requested) emit({{"event","generating"},{"turn",current}});
            });
            double begin = now();
            double waiting = 0;
            try {
                model->setTemperature(temperature);
                model->speak(text, *token, [this, token, slots, mp3, &waiting](Audio&& data) {
                    auto waitStart = now();
                    slots->acquire();
                    waiting += now() - waitStart;
                    token->check();
                    if (mp3) mp3->append(data);
                    auto part = std::make_shared<Audio>(std::move(data));
                    dispatch_async(dispatch_get_main_queue(), ^{ receiveAudio(token, part); });
                });
                auto elapsed = now() - begin - waiting;
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (token->requested) return;
                    --reply->jobs;
                    reply->generationSeconds += elapsed;
                    Json event{{"event","generation_finished"},{"turn",current}};
                    if (reply->diagnostics) event["generation_ms"]=elapsed*1000;
                    emit(event);
                    checkPlayback();
                });
            } catch (const Cancel::Cancelled&) {
                // The main queue already stopped the player.
            } catch (const std::exception& e) {
                string reason = e.what();
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (token->requested) return;
                    error(reason, current);
                    interrupt();
                });
            }
        }
    });
}

} // namespace hearsay
