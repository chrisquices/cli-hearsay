#include "audio.h"
#include "models.h"
#include "mp3.h"
#include <csignal>
#include <semaphore>
#include <stdexcept>
#include <utility>
#include <unistd.h>

namespace hearsay {

using Token = std::shared_ptr<Cancel>;
using std::runtime_error;
using Turn = int64_t;

static NSNumber *millis(double started) { return @(llround((now() - started) * 1000)); }

static void sendEvent(NSString *event, Turn turn = 0, NSDictionary *fields = nil) {
    NSMutableDictionary *json = [@{@"event":event} mutableCopy];
    if (turn) json[@"turn"] = @(turn);
    if (fields) [json addEntriesFromDictionary:fields];
    auto line = [NSJSONSerialization dataWithJSONObject:json options:NSJSONWritingWithoutEscapingSlashes error:nil];
    if (!line || fwrite(line.bytes, 1, line.length, stdout) != line.length ||
        fputc('\n', stdout) == EOF || fflush(stdout) == EOF) exit(1);
}

static void errorEvent(const string& reason, Turn turn = 0) {
    NSString *message = [NSString stringWithUTF8String:reason.c_str()] ?: @"Unknown error";
    sendEvent(@"error", turn, @{@"message":message});
}

struct Reply {
    Turn turn;
    Token token = std::make_shared<Cancel>();
    // Limit how far Qwen can run ahead of the speakers for long messages.
    using Slots = std::counting_semaphore<>;
    std::shared_ptr<Slots> slots = std::make_shared<Slots>(32);
    std::shared_ptr<MP3> mp3;
    double requested, generationSeconds = 0;
    size_t frames = 0, jobs = 0;
    bool finished = false, speaking = false;
    Reply(Turn value, double began) : turn(value), requested(began) {}
};

// Session state, commands, voice detection and playback callbacks all run
// on the main queue. Only the serial model queue calls Whisper and Qwen.
class Session {
    Options options;
    Assets assets;
    double started;
    void (*releaseFiles)();
    dispatch_queue_t inference = dispatch_queue_create("hearsay.inference",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    dispatch_queue_t saves = nullptr;
    dispatch_source_t input = nullptr, interruptSignal = nullptr, terminateSignal = nullptr;
    std::unique_ptr<Model> model;
    std::unique_ptr<Detector> detector;
    AudioIO audio;
    std::unique_ptr<Reply> reply;
    Token session = std::make_shared<Cancel>(), preview;
    std::shared_ptr<Transcript> transcription;
    bool listening = false, closed = true, quitting = false, requesting = false;
    bool skippingLine = false;
    string line, lastPreview;
    size_t nextPreview = 0;
    Turn turn = 0;

    void shutdown(int code) {
        if (quitting) return;
        quitting = true;
        if (input) dispatch_source_cancel(input);
        stop(false);
        dispatch_async(inference, ^{
            model.reset();
            // Let already completed turns publish their paths before shutdown.
            if (saves) dispatch_sync(saves, ^{});
            dispatch_async(dispatch_get_main_queue(), ^{
                sendEvent(@"shutdown");
                exit(code);
            });
        });
    }

    void readInput() {
        char buffer[8192];
        ssize_t n = read(STDIN_FILENO, buffer, sizeof(buffer));
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) return;
        if (n < 0) {
            errorEvent("Unable to read stdin");
            shutdown(1);
            return;
        }
        if (!n) {
            if (!line.empty() && !skippingLine) command();
            shutdown(0);
            return;
        }
        for (ssize_t i = 0; i < n && !quitting; ++i) {
            if (buffer[i] == '\n') {
                if (!line.empty() && !skippingLine) command();
                line.clear();
                skippingLine = false;
            } else if (!skippingLine) {
                if (line.size() == 65536) {
                    errorEvent("JSON line exceeds 65536 bytes");
                    skippingLine = true;
                } else line.push_back(buffer[i]);
            }
        }
    }

    void command() {
        @autoreleasepool {
            auto data = [NSData dataWithBytes:line.data() length:line.size()];
            NSDictionary *obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if (![obj isKindOfClass:NSDictionary.class] || ![obj[@"op"] isKindOfClass:NSString.class]) {
                errorEvent("Expected a JSON object with a string op");
                return;
            }
            NSString *op = obj[@"op"];
            bool speech = [op isEqualToString:@"speak"];
            bool finish = [op isEqualToString:@"finish"];
            Turn id = 0;
            try {
                for (NSString *key in obj) {
                    if ([key isEqualToString:@"op"] || ((speech || finish) && [key isEqualToString:@"turn"]) ||
                        (speech && [key isEqualToString:@"text"])) continue;
                    throw runtime_error("Unexpected field for this operation");
                }
                if (NSNumber *number = obj[@"turn"]) {
                    if (![number isKindOfClass:NSNumber.class] ||
                        CFGetTypeID((__bridge CFTypeRef)number) == CFBooleanGetTypeID() ||
                        number.doubleValue < 1 || number.doubleValue > 9007199254740991.0 ||
                        number.longLongValue != number.doubleValue)
                        throw runtime_error("turn must be a positive integer");
                    id = number.longLongValue;
                }
                if ([op isEqualToString:@"start"]) start();
                else if ([op isEqualToString:@"stop"]) stop(true);
                else if ([op isEqualToString:@"quit"]) shutdown(0);
                else if ([op isEqualToString:@"interrupt"]) {
                    if (reply) {
                        cancelReply(true);
                        if (!listening) audio.close();
                    }
                    else {
                        if (!detector->recording()) closed = true;
                        sendEvent(@"interrupted", turn);
                    }
                } else if (speech) {
                    if (![obj[@"text"] isKindOfClass:NSString.class])
                        throw runtime_error("speak requires nonempty text");
                    NSString *value = [obj[@"text"] stringByTrimmingCharactersInSet:
                                       NSCharacterSet.whitespaceAndNewlineCharacterSet];
                    size_t bytes = [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
                    if (bytes == 0 || bytes > 8192 || !value.UTF8String || strlen(value.UTF8String) != bytes)
                        throw runtime_error("speak expects 1 to 8192 bytes of UTF-8 text without NUL");
                    speak(id, string(value.UTF8String, bytes));
                } else if (finish) {
                    if (!id) throw runtime_error("finish requires a turn");
                    if (!reply || reply->turn != id || reply->finished)
                        throw runtime_error("No matching open reply to finish");
                    reply->finished = true;
                    checkPlayback();
                } else throw runtime_error("Unknown operation");
            } catch (const std::exception& e) {
                errorEvent(e.what(), id);
            }
        }
    }

    void listen() {
        if (reply) cancelReply(true);
        try {
            audio.open(true);
            detector->reset();
            listening = true;
            sendEvent(@"listening", 0, @{@"echo_cancellation":@(audio.echoCancellation())});
        } catch (const std::exception& e) {
            audioFailure(e.what());
        }
    }

    void start() {
        if (listening) {
            sendEvent(@"listening", 0, @{@"echo_cancellation":@(audio.echoCancellation())});
            return;
        }
        if (requesting) return;
        auto status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        if (status == AVAuthorizationStatusAuthorized) return listen();
        if (status != AVAuthorizationStatusNotDetermined)
            throw runtime_error("Microphone access denied. Check Privacy & Security in System Settings.");
        requesting = true;
        auto token = session;
        sendEvent(@"requesting_microphone");
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL allowed) {
            dispatch_async(dispatch_get_main_queue(), ^{
                if (token->requested) return;
                requesting = false;
                if (allowed) listen();
                else errorEvent("Microphone access denied. Check Privacy & Security in System Settings.");
            });
        }];
    }

    void stop(bool notify) {
        requesting = listening = false;
        session->requested = true;
        if (preview) preview->requested = true;
        preview.reset();
        transcription.reset();
        if (reply) cancelReply(notify);
        audio.close();
        if (detector) detector->reset();
        closed = true;
        if (!quitting) session = std::make_shared<Cancel>();
        if (notify) sendEvent(@"idle");
    }

    void audioFailure(const string& reason) {
        errorEvent(reason, reply ? reply->turn : 0);
        stop(true);
    }

    void cancelReply(bool notify) {
        reply->token->requested = true;
        // Stopping the player discards its callbacks. Wake the sole producer
        // even when every slot belongs to a buffer that will never finish.
        reply->slots->release();
        audio.interrupt();
        detector->interrupted();
        if (notify) sendEvent(@"interrupted", reply->turn);
        reply.reset();
        closed = true;
    }

    void checkPlayback() {
        if (!reply || !reply->finished || reply->jobs || !audio.drained()) return;
        auto current = reply->turn;
        auto metrics = @{
            @"audio_ms":@(reply->frames / 24), @"generation_ms":@(llround(reply->generationSeconds * 1000)),
            @"elapsed_ms":millis(reply->requested)
        };
        if (reply->mp3) saveReply(current, reply->mp3, metrics);
        else sendEvent(@"playback_finished", current, metrics);
        closed = true;
        reply.reset();
        if (!listening) audio.close();
    }

    void saveReply(Turn current, std::shared_ptr<MP3> mp3, NSDictionary *metrics) {
        // Finalize after the last audio block. The next turn needn't wait for disk I/O.
        dispatch_async(saves, ^{
            NSMutableDictionary *fields = [metrics mutableCopy];
            string problem;
            try {
                auto path = mp3->save(options.saveAudio);
                fields[@"audio_path"] = @(path.c_str());
            } catch (const std::exception& e) {
                problem = e.what();
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                if (!problem.empty()) errorEvent(problem, current);
                sendEvent(@"playback_finished", current, fields);
            });
        });
    }

    void receiveAudio(Token token, std::shared_ptr<Audio> part) {
        if (token->requested) return;
        try {
            audio.play(*part);
            if (listening) detector->queued(*part);
            reply->frames += part->size();
            if (!reply->speaking) {
                reply->speaking = true;
                sendEvent(@"speaking", reply->turn, @{@"first_audio_ms":millis(reply->requested)});
            }
            if (auto mp3 = reply->mp3) {
                dispatch_async(saves, ^{
                    if (!token->requested) mp3->append(*part);
                });
            }
        } catch (const std::exception& e) { audioFailure(e.what()); }
    }

    void speak(Turn id, string text) {
        if (requesting || detector->recording()) throw runtime_error("Wait for microphone setup or speech_ended");
        if (id && (id < turn || (id == turn && closed))) throw runtime_error("Stale or closed turn");
        if (reply && (!id || id != reply->turn || reply->finished))
            throw runtime_error("Finish or interrupt the current reply first");
        if (!reply) {
            auto began = now();
            if (!listening) audio.open(false);
            if (id) turn = id;
            else if (closed) ++turn;
            closed = false;
            reply = std::make_unique<Reply>(turn, began);
            if (saves) reply->mp3 = std::make_shared<MP3>();
            reply->finished = !id;
        }
        if (reply->jobs >= 64) throw runtime_error("Too many queued phrases");
        ++reply->jobs;
        auto token = reply->token;
        auto slots = reply->slots;
        auto current = reply->turn;
        dispatch_async(inference, ^{
            @autoreleasepool {
                if (token->requested) return;
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (!token->requested) sendEvent(@"generating", current);
                });
                double begin = now();
                double waiting = 0;
                try {
                    model->speak(text, *token, [this, token, slots, &waiting](Audio&& data) {
                        auto waitStart = now();
                        slots->acquire();
                        waiting += now() - waitStart;
                        token->check();
                        auto part = std::make_shared<Audio>(std::move(data));
                        dispatch_async(dispatch_get_main_queue(), ^{ receiveAudio(token, part); });
                    });
                    auto elapsed = now() - begin - waiting;
                    dispatch_async(dispatch_get_main_queue(), ^{
                        if (token->requested) return;
                        --reply->jobs;
                        reply->generationSeconds += elapsed;
                        sendEvent(@"generation_finished", current, @{@"generation_ms":@(llround(elapsed * 1000))});
                        checkPlayback();
                    });
                } catch (const Cancel::Cancelled&) {
                    // The main queue already stopped the player.
                } catch (const std::exception& e) {
                    string reason = e.what();
                    dispatch_async(dispatch_get_main_queue(), ^{
                        if (token->requested) return;
                        errorEvent(reason, current);
                        cancelReply(false);
                        if (!listening) audio.close();
                    });
                }
            }
        });
    }

    void transcribe(bool final) {
        auto token = final ? session : (preview = std::make_shared<Cancel>());
        auto progress = transcription;
        auto audioMs = detector->sampleCount() / 16;
        // Preview jobs never overlap. A final pass can follow a cancelled
        // preview, so leave its progress untouched until the queue catches up.
        auto samples = std::make_shared<Audio>(final ? detector->takeAudio() :
            detector->preview(std::exchange(progress->samples, 0)));
        if (final) transcription.reset();
        auto current = turn;
        double queued = now();
        dispatch_async(inference, ^{
            @autoreleasepool {
                if (token->requested) return;
                double begin = now();
                string text, problem;
                try { text = model->transcribe(*samples, *token, *progress); }
                catch (const Cancel::Cancelled&) { return; }
                catch (const std::exception& e) { problem = e.what(); }
                double duration = now() - begin;
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (token->requested) return;
                    if (!final) preview.reset();
                    if (!problem.empty()) {
                        errorEvent(problem, current);
                        return;
                    }
                    if (!final && (text.empty() || text == lastPreview)) return;
                    if (!final) lastPreview = text;
                    sendEvent(final ? @"transcript_final" : @"transcript_partial", current, @{
                        @"text":@(text.c_str()), @"transcription_ms":@(llround(duration * 1000)),
                        @"elapsed_ms":millis(queued), @"audio_ms":@(audioMs)
                    });
                });
            }
        });
    }

    void microphone(Detector::Frame data) {
        auto decision = detector->process(data, options.interrupt || !reply);
        switch (decision) {
            case Detector::Action::hold: audio.hold(true); break;
            case Detector::Action::resume: audio.hold(false); break;
            case Detector::Action::started:
                if (reply) cancelReply(true);
                else audio.hold(false);
                ++turn;
                closed = false;
                transcription = std::make_shared<Transcript>();
                lastPreview.clear();
                nextPreview = 16000;
                sendEvent(@"speech_started", turn);
                break;
            case Detector::Action::ended:
                if (preview) preview->requested = true;
                preview.reset();
                sendEvent(@"speech_ended", turn);
                transcribe(true);
                break;
            case Detector::Action::none: break;
        }
        if (detector->recording() && !preview && detector->sampleCount() >= nextPreview) {
            nextPreview = detector->sampleCount() + 19200;
            transcribe(false);
        }
    }

    dispatch_source_t onSignal(int number) {
        signal(number, SIG_IGN);
        auto s = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, number, 0, dispatch_get_main_queue());
        dispatch_source_set_event_handler(s, ^{ shutdown(0); });
        dispatch_resume(s);
        return s;
    }

public:
    Session(const Options& config, Assets data, double time, void (*release)())
        : options(config), assets(data), started(time), releaseFiles(release) {}

    void launch() {
        if (!options.saveAudio.empty()) {
            saves = dispatch_queue_create("hearsay.mp3",
                dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL_WITH_AUTORELEASE_POOL,
                                                        QOS_CLASS_UTILITY, 0));
        }
        interruptSignal = onSignal(SIGINT);
        terminateSignal = onSignal(SIGTERM);
        audio.frame = [this](Detector::Frame frame) { microphone(frame); };
        audio.failed = [this](const string& message) { audioFailure(message); };
        audio.played = [this] {
            if (listening) detector->played();
            if (reply) reply->slots->release();
            checkPlayback();
        };
        detector = std::make_unique<Detector>(assets.silero, options.silenceMs);
        auto token = session;
        dispatch_async(inference, ^{
            @autoreleasepool {
                try {
                    model = std::make_unique<Model>(assets, options);
                    model->warmup(*token);
                    releaseFiles();
                    dispatch_async(dispatch_get_main_queue(), ^{
                        if (quitting) return;
                        sendEvent(@"ready", 0, @{@"startup_ms":millis(started),
                              @"language":@(options.language.c_str()), @"temperature":@(options.temperature),
                              @"silence_ms":@(options.silenceMs), @"interrupt":@(options.interrupt),
                              @"voice":options.reference.empty() ? @"default" : @"reference"});
                        input = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, STDIN_FILENO, 0,
                                                       dispatch_get_main_queue());
                        dispatch_source_set_event_handler(input, ^{ readInput(); });
                        dispatch_resume(input);
                    });
                } catch (const Cancel::Cancelled&) {
                } catch (const std::exception& e) {
                    string reason = e.what();
                    dispatch_async(dispatch_get_main_queue(), ^{
                        errorEvent(reason);
                        shutdown(1);
                    });
                }
            }
        });
    }
};

}  // namespace hearsay

extern "C" int hearsay_run(const hearsay::Options& options, const hearsay::Assets& assets,
                           double started, void (*releaseFiles)()) {
    // dispatch_main owns the process from here. All asynchronous callbacks
    // share the session until the model queue drains and shutdown exits.
    auto session = new hearsay::Session(options, assets, started, releaseFiles);
    session->launch();
    dispatch_main();
}
