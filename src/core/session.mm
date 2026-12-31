#import <AVFoundation/AVFoundation.h>
#include "shared.hpp"
#include "microphone/speaker_verification.hpp"
#include <mach/mach.h>
#include <set>
#include <pthread.h>
#include <filesystem>

namespace hearsay {
using Turn = int64_t;
using std::runtime_error;

InferenceWorker::InferenceWorker() : worker([this] {
    pthread_setname_np("hearsay.inference");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
    for (;;) {
        @autoreleasepool {
            std::unique_lock lock(mutex);
            available.wait(lock,[this]{ return !pending.empty(); });
            dispatch_block_t job=pending.front();
            pending.pop_front();
            lock.unlock();
            if (!job) return;
            job();
        }
    }
}) {}

void InferenceWorker::submit(dispatch_block_t job) {
    {
        std::lock_guard lock(mutex);
        pending.push_back(job);
    }
    available.notify_one();
}
InferenceWorker::~InferenceWorker() {
    submit(nil);
    worker.join();
}

static string referencePath(const Json& value) {
    if (!value.is_string() || value.get_ref<const string&>().empty() ||
        value.get_ref<const string&>().find(char(0))!=string::npos)
        throw runtime_error("Expected a speaker-verification-reference path");
    return value.get<string>();
}

Options::Options(const Json& fields, const Options* current) {
    // A running session may reuse values supplied for an active feature.
    // Startup and newly enabled features have no inherited settings.
    Json supplied = fields;
    const Json active = current ? current->describe() : Json::object();
    auto take = [&](const string& key) -> Json {
        auto it = supplied.find(key);
        if (it == supplied.end()) {
            if (active.contains(key)) return active.at(key);
            throw runtime_error("Missing required setting: " + key);
        }
        auto value = std::move(*it);
        supplied.erase(it);
        return value;
    };
    auto flag = [&](const string& key) {
        auto value = take(key);
        if (!value.is_boolean()) throw runtime_error(key + " expects a boolean");
        return value.get<bool>();
    };
    auto positive = [&](const string& key) {
        auto value = take(key);
        if (!value.is_number_integer() || value < 1 || value > INT_MAX)
            throw runtime_error(key + " expects a positive integer up to 2147483647");
        return value.get<int>();
    };
    auto path = [&](const string& key) -> string {
        auto value = take(key);
        if (value == "none") return {};
        if (value.is_string()) {
            auto name = value.get<string>();
            if (name.find('\0') == string::npos && !trim(name).empty()) return name;
        }
        throw runtime_error(key + " expects a nonempty path or none");
    };

    commands=flag("enable-commands");
    dictation=flag("enable-dictation");
    verifySpeaker=flag("enable-speaker-verification");
    speech=flag("enable-speech");
    diagnostics=flag("enable-diagnostics");
    micSilenceMs=positive("mic-input-silence-ms");
    if (commands) commandSilenceMs=positive("commands-silence-ms");
    if (dictation) dictationTimeout=positive("dictation-timeout-seconds");
    if (verifySpeaker) {
        speakerReference=referencePath(take("speaker-verification-reference"));
        auto threshold=take("speaker-verification-similarity-threshold");
        if (!threshold.is_number() || threshold<0 || threshold>1)
            throw runtime_error("speaker-verification-similarity-threshold expects a number from 0 to 1");
        similarityThreshold=threshold.get<double>();
    }
    if (speech) {
        auto value = take("speech-temperature");
        if (!value.is_number() || value < 0 || value > 1.5)
            throw runtime_error("speech-temperature expects a number from 0 to 1.5");
        temperature = value.get<float>();
        voice = path("speech-voice-reference");
        saveAudio = path("speech-save-audio");
    }
    if (!supplied.empty()) throw runtime_error("Unknown or inactive setting: " + supplied.begin().key());
    if (!saveAudio.empty()) {
        NSString *name = [NSString stringWithUTF8String:saveAudio.c_str()];
        if (!name || ![name stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet].length)
            throw runtime_error("--speech-save-audio expects a directory path");
        std::filesystem::path folder(name.stringByExpandingTildeInPath.fileSystemRepresentation);
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        if (ec || access(folder.c_str(), W_OK | X_OK))
            throw runtime_error("--speech-save-audio requires a writable directory: " + saveAudio);
        saveAudio = std::filesystem::canonical(folder).string();
    }
}

Json Options::describe() const {
    Json data{{"enable-commands",commands},{"enable-dictation",dictation},
              {"enable-diagnostics",diagnostics},{"mic-input-silence-ms",micSilenceMs}};
    data["enable-speaker-verification"]=verifySpeaker;
    if (verifySpeaker) {
        data["speaker-verification-reference"]=speakerReference;
        data["speaker-verification-similarity-threshold"]=*similarityThreshold;
    }
    if (commands) data["commands-silence-ms"]=*commandSilenceMs;
    if (dictation) data["dictation-timeout-seconds"]=*dictationTimeout;
    data["enable-speech"]=speech;
    if (speech) {
        data["speech-temperature"] = temperature.value();
        data["speech-voice-reference"] = voice.empty() ? "none" : voice;
        data["speech-save-audio"] = saveAudio.empty() ? "none" : saveAudio;
    }
    return data;
}

static void errorEvent(const string& reason, Turn turn = 0) {
    nlohmann::json error{{"id", "session-error"}, {"message", reason.empty() ? "Unknown error" : reason}};
    if (turn) error["turn"] = turn;
    writeResponse(nullptr, std::move(error));
}

class Session {
    Options options;
    Assets assets;
    double started;
    double runtimeLoaded;
    double microphoneOpenMs=0;
    void (*releaseFiles)();
    InferenceWorker inference;
    dispatch_source_t input = nullptr, interruptSignal = nullptr, terminateSignal = nullptr;
    AudioIO audio;
    Playback playback{audio,[this](Json data){ emit(std::move(data)); },errorEvent};
    enum class Mic { Idle, Starting, Listening };
    Mic mic=Mic::Idle;
    bool hearing=false, quitting=false, skippingLine=false;
    uint64_t microphoneGeneration=0, commandGeneration=0;
    std::unique_ptr<Dictation> dictation;
    bool pendingDictation=false;
    std::function<void()> pendingDelivery;
    uint64_t deliverySequence=0;
    std::optional<Enrollment> enrollment;
    std::shared_ptr<Speaker> speaker;
    uint64_t modeGeneration=0;
    string line;

    // The inference queue owns the models and all per-utterance buffers.
    std::unique_ptr<Semantic> semantic;
    std::unique_ptr<Detector> detector;
    std::unique_ptr<Zipformer> decoder;
    Zipformer::Stream stream;
    std::optional<Whisper> whisper;
    Turn turn=0;
    string partial,formattedPartial,customHints;
    std::unique_ptr<FullStop> formatter;
    std::unique_ptr<NumberFormatter> numbers;
    uint64_t onsetGeneration=0, onsetMode=0;
    bool retain=false;

    Desktop desktop{options,[this](Json data) { emit(std::move(data)); }};

    void shutdown(int code) {
        if (quitting) return;
        quitting=true;
        if (input) dispatch_source_cancel(input);
        stop(false);
        inference.submit(^{
            numbers.reset();
            formatter.reset();
            whisper.reset();
            decoder.reset();
            detector.reset();
            semantic.reset();
            dispatch_async(dispatch_get_main_queue(),^{
                playback.shutdown(^{
                    emit({{"event","shutdown"}});
                    exit(code);
                });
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

    void emit(Json event) const {
        // Preserve turn completion while keeping standalone acknowledgments out of Lumi.
        if ((event["event"]=="transcript_partial" || event["event"]=="transcript_final") &&
            Dictation::normalizedPhrase(event.at("text").get_ref<const string&>())=="thank you")
            event["text"]="";
        if (options.diagnostics) {
            task_vm_info_data_t info{};
            mach_msg_type_number_t size=TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&info,&size)==KERN_SUCCESS)
                event["physical_bytes"]=info.phys_footprint;
        }
        writeResponse(std::move(event));
    }

    void state(const string& name,const string& reason={}) {
        auto data=options.describe();
        data.update(desktop.status());
        data["event"]=name;
        data["speaking"]=playback.active();
        data["configuring"]=playback.configuring();
        data["listening"]=mic==Mic::Listening;
        data["dictating"]=bool(dictation);
        data["speaker-verification-enrolling"]=bool(enrollment);
        data["commands-active"]=options.commands && !dictation && !enrollment;
        if (!reason.empty()) data["reason"]=reason;
        if (options.diagnostics && options.commands) {
            data["commands-decoder"]=Zipformer::method;
            data["commands-beam-width"]=Zipformer::paths;
        }
        if (name=="ready" && options.diagnostics) {
            auto ready=now();
            data["startup_ms"]=(ready-started)*1000;
            data["runtime_load_ms"]=(runtimeLoaded-started)*1000;
            data["session_init_ms"]=(ready-runtimeLoaded)*1000;
        }
        emit(std::move(data));
    }

    void cancelActions() {
        ++commandGeneration;
        desktop.cancel();
    }


    void enterDictation() {
        if (!options.dictation) throw runtime_error("Dictation is disabled");
        if (dictation) return state("status");
        requireAccessibility();
        playback.interrupt();
        if (mic!=Mic::Listening) {
            start();
            pendingDictation=mic==Mic::Starting;
            return;
        }
        cancelActions();
        ++modeGeneration;
        dictation=std::make_unique<Dictation>(*options.dictationTimeout,[this]{ endDictation("silence"); });
        // Load and prime MLX on its owner thread while the user starts speaking.
        inference.submit(^{
            if (formatter) return;
            try {
                auto model=std::make_unique<FullStop>(assets);
                model->format("hello how are you");
                numbers=std::make_unique<NumberFormatter>(assets);
                formatter=std::move(model);
            } catch (const std::exception& e) {
                string reason=string("FullStop unavailable, using raw dictation: ")+e.what();
                dispatch_async(dispatch_get_main_queue(),^{ errorEvent(reason); });
            }
        });
        state("dictation_started");
    }

    // Finish each observation before another edit or Return can move the caret.
    void finishDelivery() {
        auto pending=std::exchange(pendingDelivery,{});
        if (pending) pending();
    }

    void reportDelivery(Json update,Verification check) {
        if (!check) {
            if (update["delivery"]=="dispatched") update["reason"]="selection-unavailable";
            return emit(std::move(update));
        }
        auto sequence=++deliverySequence;
        pendingDelivery=[this,update=std::move(update),check=std::move(check)]() mutable {
            bool confirmed=false;
            try { confirmed=check(); }
            catch (const std::exception&) { /* The target may have closed after dispatch. */ }
            if (confirmed) update["delivery"]="confirmed";
            else update["reason"]="insertion-unverified";
            emit(std::move(update));
        };
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW,80*NSEC_PER_MSEC),dispatch_get_main_queue(),^{
            if (sequence==deliverySequence) finishDelivery();
        });
    }

    void endDictation(const string& reason) {
        if (!pendingDictation && !dictation) return;
        finishDelivery();
        pendingDictation=false;
        ++modeGeneration;
        dictation.reset();
        state("dictation_stopped",reason);
    }

    void submitDictation() {
        if (!dictation) throw runtime_error("Dictation is not active");
        // A GUI request can arrive while the decoder still has words to flush.
        if (dictation->speaking()) {
            dictation->submitPending=true;
            return;
        }
        auto target=dictation->submissionTarget();
        endDictation("submit");
        target.pressReturn();
        emit({{"event","dictation_submitted"},{"delivery","dispatched"}});
    }

    using Recording = std::shared_ptr<const Audio>;

    Json conversation(Json event,const Audio& recording) {
        double began=now();
        if (!whisper) whisper.emplace(assets);
        event["text"]=whisper->transcribe(recording,Cancel{});
        if (event.contains("transcriber")) {
            event["transcriber"]="whisper";
            event["transcription_ms"]=(now()-began)*1000;
        }
        return event;
    }

    void routeTranscript(const string& text,bool final,Dictation::Control control,Turn current,
                         uint64_t ticket,Json event,Recording recording) {
        try {
            if (final && dictation) dictation->silence(*options.dictationTimeout);
            if (final && control==Dictation::Control::Submit) {
                emit(std::move(event));
                if (dictation) submitDictation();
                return;
            }
            if (final && options.dictation && control!=Dictation::Control::None) {
                emit(std::move(event));
                if (control==Dictation::Control::Enter) enterDictation();
                else endDictation("voice");
                return;
            }
            if (!dictation && final && options.commands && ticket==commandGeneration && !text.empty())
                return recognize(text,true,current,std::move(event),recording);
            if (recording && options.speech && !dictation) {
                auto mode=modeGeneration;
                auto generation=microphoneGeneration;
                inference.submit(^{
                    try {
                        auto result=conversation(event,*recording);
                        dispatch_async(dispatch_get_main_queue(),^{
                            if (!quitting && mode==modeGeneration && generation==microphoneGeneration)
                                emit(result);
                        });
                    } catch (const std::exception& e) {
                        string reason=e.what();
                        dispatch_async(dispatch_get_main_queue(),^{ errorEvent(reason,current); });
                    }
                });
                return;
            }
            emit(std::move(event));
            if (!dictation) return;
            finishDelivery();
            Verification check;
            string delta;
            try {
                delta=dictation->update(text,final,check);
            } catch (const std::exception& e) {
                Json failure{{"event","dictation_updated"},{"turn",current},{"final",final},
                             {"text",""},{"delivery","failed"}};
                failure.update(failureDetails(e));
                emit(std::move(failure));
                return endDictation("error");
            }
            if (!delta.empty() || final) {
                Json update{{"event","dictation_updated"},{"turn",current},{"text",delta},{"final",final},
                            {"delivery",delta.empty()?"none":"dispatched"}};
                if (options.diagnostics) {
                    update["application"]=dictation->application();
                    update["method"]="keyboard";
                }
                reportDelivery(std::move(update),std::move(check));
            }
            if (final && dictation->submitPending) submitDictation();
        } catch (const std::exception& e) {
            endDictation("error");
            errorEvent(e.what(),current);
        }
    }

    void completeMatch(const Match& match,const string& text,Focus focus,bool execute,Turn current,
                       double matchingSeconds,Json transcript) {
        if (!transcript.empty()) {
            transcript["recognized"]=bool(match.action) || !match.failure.is_null();
            emit(std::move(transcript));
        }
        Json event{{"event",match.action?"command_matched":"command_unrecognized"},{"text",text}};
        if (!match.failure.is_null()) {
            event.update(match.failure);
            event["event"]="command_failed";
        }
        if (current) event["turn"]=current;
        if (match.action) {
            event.update(match.action->describe());
            event["method"]=match.exact?"exact":"semantic";
        }
        if (options.diagnostics && !match.diagnostics.is_null()) {
            event["matching_ms"]=matchingSeconds*1000;
            event["normalized"]=match.normalized;
            event["diagnostics"]=match.diagnostics;
            event["application"]=focus.bundle;
        }
        emit(event);
        if (!execute || !match.action) return;
        const Action& action=*match.action;
        if (action.kind==Kind::Stop) ++commandGeneration;
        Json startedEvent{{"event","command_started"},{"command",action.id}};
        if (current) startedEvent["turn"]=current;
        emit(startedEvent);
        try {
            desktop.execute(action,focus,current);
        } catch (const std::exception& e) {
            startedEvent["event"]="command_failed";
            startedEvent.update(failureDetails(e));
            emit(std::move(startedEvent));
        }
    }

    void recognize(string text, bool execute, Turn current=0, Json transcript=Json::object(),Recording recording={}) {
        const auto focus=frontmost();
        bool conversational=recording && options.speech;
        auto ticket=commandGeneration;
        bool diagnostics=options.diagnostics;
        inference.submit(^{
            try {
                double began=diagnostics ? now() : 0;
                auto match=matchCommand(text,focus.bundle,*semantic,appInstalled,diagnostics);
                double seconds=diagnostics ? now()-began : 0;
                auto result=conversational && !match.action && match.failure.is_null()
                    ? conversation(transcript,*recording) : transcript;
                dispatch_async(dispatch_get_main_queue(),^{
                    if (!execute || (!quitting && options.commands && ticket==commandGeneration))
                        completeMatch(match,text,focus,execute,current,seconds,result);
                });
            } catch (const std::exception& e) {
                string reason=e.what();
                dispatch_async(dispatch_get_main_queue(),^{ errorEvent(reason,current); });
            }
        });
    }

    void resetUtterance() {
        hearing=false;
        ++modeGeneration;
        cancelActions();
        inference.submit(^{
            stream={};
            partial.clear();
            if (detector) detector->reset();
        });
    }

    void beginEnrollment() {
        if (options.verifySpeaker) throw runtime_error("Disable speaker verification before enrollment");
        if (enrollment || dictation || pendingDictation) throw runtime_error("Enrollment or dictation is active");
        playback.interrupt();
        enrollment.emplace();
        enrollment->openedMic=mic==Mic::Idle;
        resetUtterance();
        if (mic==Mic::Listening) return emit(enrollment->started());
        try { start(); }
        catch (...) { enrollment.reset(); throw; }
    }

    void finishEnrollment(const string& path={}) {
        if (!enrollment) throw runtime_error("No active speaker enrollment");
        if (!path.empty()) {
            if (enrollment->samples.empty()) throw runtime_error("No speech detected yet");
            Speaker(assets.speaker).enroll(path,enrollment->samples);
        }
        bool closeMic=enrollment->openedMic;
        double seconds=enrollment->seconds();
        enrollment.reset();
        if (closeMic) stop(false);
        else resetUtterance();
        if (path.empty()) emit({{"event","speaker_verification_enrollment_cancelled"}});
        else emit({{"event","speaker_verification_enrollment_completed"},
                   {"speaker-verification-reference",path},{"speech_seconds",seconds}});
    }

    void configure(const Json& fields) {
        if (playback.configuring()) throw runtime_error("Wait for configured");
        Options next(fields,&options);
        if (enrollment && next.verifySpeaker) throw runtime_error("Finish enrollment before enabling verification");
        auto candidate=speaker;
        if (next.verifySpeaker && next.speakerReference!=options.speakerReference) {
            candidate=std::make_shared<Speaker>(assets.speaker);
            candidate->load(next.speakerReference);
        }
        if (!next.verifySpeaker) candidate.reset();
        if (next.speech!=options.speech || next.voice!=options.voice) {
            return playback.configure(assets,next,[this,next,candidate](string problem){
                if (!problem.empty()) return errorEvent(problem);
                apply(next,candidate);
            });
        }
        apply(next,candidate);
    }

    void apply(const Options& next,std::shared_ptr<Speaker> candidate) {
        if (next.speakerReference!=options.speakerReference || next.similarityThreshold!=options.similarityThreshold) {
            speaker=std::move(candidate);
            resetUtterance();
            if (dictation) {
                dictation->submitPending=false;
                dictation->silence(*options.dictationTimeout);
            }
        } else if (next.commands!=options.commands) cancelActions();
        if (options.speech && !next.speech) inference.submit(^{ whisper.reset(); });
        bool retime=next.dictationTimeout!=options.dictationTimeout;
        options=next;
        if (!options.dictation) {
            endDictation("disabled");
            inference.submit(^{ formatter.reset(); numbers.reset(); });
        }
        else if (dictation && retime) dictation->retime(*options.dictationTimeout);
        state("configured");
    }

    void command() {
        @autoreleasepool {
            try {
                std::set<string> seen;
                auto obj=Json::parse(line,[&](int depth,Json::parse_event_t event,Json& item) {
                    if (depth>2 || (depth==2 && (event!=Json::parse_event_t::value || !item.is_string())) ||
                        (depth==1 && event==Json::parse_event_t::object_start) ||
                        (event==Json::parse_event_t::key && !seen.insert(item.get<string>()).second))
                        throw runtime_error("Expected unique fields without nested objects.");
                    return true;
                });
                if (!obj.is_object() || !obj.contains("op") || !obj.at("op").is_string())
                    throw runtime_error("Expected a JSON object with a string op");
                const auto op=obj.at("op").get<string>();
                obj.erase("op");
                if (op=="mic-input-vocabulary") {
                    if (obj.size()!=1 || !obj.contains("words"))
                        throw runtime_error("mic-input-vocabulary expects only words");
                    auto hints=Zipformer::vocabulary(assets.zipVocab,obj.at("words"));
                    inference.submit(^{ customHints=hints; });
                    return emit({{"event","mic_input_vocabulary_updated"},{"words",obj.at("words")}});
                }
                if (op=="configure") return configure(obj);
                if (op=="speech-speak" || op=="speech-finish") {
                    if (dictation || pendingDictation || enrollment) throw runtime_error("Speech is suspended");
                    if (op=="speech-speak" && (mic==Mic::Starting || hearing)) throw runtime_error("Wait for listening or speech_ended");
                    return playback.request(op,std::move(obj),options,mic==Mic::Listening);
                }
                if (op=="speaker-verification-enroll-stop") {
                    if (obj.size()!=1 || !obj.contains("speaker-verification-reference"))
                        throw runtime_error("Expected only speaker-verification-reference");
                    return finishEnrollment(referencePath(obj.at("speaker-verification-reference")));
                }
                if (enrollment && (op=="dictation-start" || op=="commands-execute"))
                    throw runtime_error("Speaker enrollment is active");
                if (op=="commands-test-without-execution" || op=="commands-execute") {
                    if (dictation && op=="commands-execute") throw runtime_error("Commands are suspended during dictation");
                    if (!options.commands) throw runtime_error("Commands are disabled");
                    if (obj.size()!=1 || !obj.contains("text") || !obj["text"].is_string())
                        throw runtime_error(op+" expects only text");
                    auto text=obj["text"].get<string>();
                    if (text.find_first_not_of(" \r\n\t")==string::npos || text.size()>8192 ||
                        text.find(char(0))!=string::npos) throw runtime_error("Invalid command text");
                    return recognize(text,op=="commands-execute");
                }
                if (!obj.empty()) throw runtime_error("Unexpected field: "+obj.begin().key());
                if (op=="speech-interrupt") playback.interrupt();
                else if (op=="speaker-verification-enroll-start") {
                    if (playback.configuring()) throw runtime_error("Wait for configured");
                    beginEnrollment();
                }
                else if (op=="speaker-verification-enroll-cancel") finishEnrollment();
                else if (op=="mic-input-start") start();
                else if (op=="mic-input-stop") stop(true);
                else if (op=="dictation-start") enterDictation();
                else if (op=="dictation-submit") submitDictation();
                else if (op=="dictation-stop") {
                    if (dictation || pendingDictation) endDictation("requested");
                    else state("status");
                }
                else if (op=="commands-list") {
                    auto list=commandCatalog();
                    list["event"]="commands_list";
                    emit(std::move(list));
                } else if (op=="commands-cancel") {
                    cancelActions();
                    emit({{"event","commands_cancelled"}});
                } else if (op=="status") state("status");
                else if (op=="quit") shutdown(0);
                else throw runtime_error("Unknown operation: "+op);
            } catch (const std::exception& e) { errorEvent(e.what()); }
        }
    }

    void listen() {
        auto generation=microphoneGeneration;
        auto began=options.diagnostics ? now() : 0;
        inference.submit(^{
            try {
                double vadStart=began ? now() : 0;
                if (!detector) detector=std::make_unique<Detector>(assets.silero);
                double zipStart=began ? now() : 0;
                if (!decoder) decoder=std::make_unique<Zipformer>(assets);
                double loaded=began ? now() : 0;
                // The main queue finishes opening the input before this block
                // can run. A failed or cancelled open invalidates the generation.
                dispatch_async(dispatch_get_main_queue(),^{
                    if (generation!=microphoneGeneration) return;
                    mic=Mic::Listening;
                    Json event{{"event","listening"},{"echo_cancellation",audio.echoCancellation()}};
                    if (began && options.diagnostics) {
                        event["mic_input_start_ms"]=(now()-began)*1000;
                        event["mic_input_open_ms"]=microphoneOpenMs;
                        event["silero_init_ms"]=(zipStart-vadStart)*1000;
                        event["zipformer_init_ms"]=(loaded-zipStart)*1000;
                    }
                    emit(std::move(event));
                    if (enrollment) emit(enrollment->started());
                    if (pendingDictation) {
                        try { enterDictation(); }
                        catch (const std::exception& e) { endDictation("error"); errorEvent(e.what()); }
                        pendingDictation=false;
                    }
                });
            } catch (const std::exception& e) {
                string reason=e.what();
                dispatch_async(dispatch_get_main_queue(),^{
                    if (generation==microphoneGeneration) audioFailure(reason);
                });
            }
        });
        try {
            audio.open();
            if (began) microphoneOpenMs=(now()-began)*1000;
        } catch (const std::exception& e) { audioFailure(e.what()); }
    }

    void start() {
        if (mic==Mic::Listening) return state("listening");
        if (mic==Mic::Starting) return;
        auto status=[AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        if (status!=AVAuthorizationStatusAuthorized && status!=AVAuthorizationStatusNotDetermined)
            throw runtime_error("Microphone access denied. Check Privacy & Security in System Settings.");
        playback.interrupt();
        mic=Mic::Starting;
        if (status==AVAuthorizationStatusAuthorized) return listen();
        auto generation=microphoneGeneration;
        emit({{"event","requesting_microphone"}});
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL allowed) {
            dispatch_async(dispatch_get_main_queue(),^{
                if (generation!=microphoneGeneration) return;
                if (allowed) listen();
                else audioFailure("Microphone access denied");
            });
        }];
    }

    void stop(bool notify) {
        playback.interrupt();
        mic=Mic::Idle;
        hearing=false;
        ++microphoneGeneration;
        endDictation(quitting?"shutdown":"mic-input-stop");
        if (enrollment) {
            enrollment.reset();
            emit({{"event","speaker_verification_enrollment_cancelled"}});
        }
        audio.close();
        inference.submit(^{ if (detector) detector->clearPlayback(); });
        resetUtterance();
        if (notify) state("idle");
    }

    void audioFailure(const string& reason) {
        errorEvent(reason);
        stop(true);
    }

    void microphone(Detector::Frame frame) {
        if (mic!=Mic::Listening) return;
        auto generation=microphoneGeneration;
        auto ticket=commandGeneration;
        bool diagnostics=options.diagnostics;
        auto mode=modeGeneration;
        bool typing=bool(dictation);
        bool enrolling=bool(enrollment);
        auto verifier=speaker;
        auto thresholdScore=options.similarityThreshold;
        bool commands=options.commands && !typing && !enrolling;
        bool conversationEnabled=options.speech && !typing;
        int threshold=commands ? *options.commandSilenceMs : options.micSilenceMs;
        inference.submit(^{
            try {
                auto signal=detector->process(frame,threshold);
                if (enrolling) {
                    detector->clearAudio();
                    if (detector->speechFrame()) dispatch_async(dispatch_get_main_queue(),^{
                        if (enrollment && mode==modeGeneration && enrollment->append(frame))
                            emit({{"event","speaker_verification_enrollment_progress"},
                                  {"speech_seconds",enrollment->seconds()},{"target_seconds",Enrollment::target}});
                    });
                    return;
                }
                if (signal==Detector::Action::started) {
                    ++turn;
                    onsetGeneration=ticket;
                    onsetMode=mode;
                    retain=conversationEnabled;
                    partial.clear();
                    // Choose vocabulary once per utterance, before the first decode.
                    stream=decoder->start(commands ? appGroup(frontmost().bundle) : string{},customHints);
                }
                bool final=signal==Detector::Action::ended;
                if (!detector->recording() && !final) return;
                auto current=turn;
                auto originalMode=onsetMode;
                if (signal!=Detector::Action::none) {
                    dispatch_async(dispatch_get_main_queue(),^{
                        if (generation!=microphoneGeneration) return;
                        hearing=!final;
                        if (!final && !verifier) playback.interrupt();
                        if (dictation && originalMode==modeGeneration) {
                            try {
                                if (!final) dictation->begin();
                            } catch (const std::exception& e) {
                                endDictation("error");
                                errorEvent(e.what(),current);
                            }
                        }
                        emit({{"event",final?"speech_ended":"speech_started"},{"turn",current}});
                    });
                }
                size_t chunk=stream.samples ? Zipformer::stride : Zipformer::firstChunk;
                // Verification and Whisper need the whole turn. Feed Zipformer only new samples.
                auto audio=detector->samples();
                auto samples=(verifier || retain) ? audio.subspan(stream.samples) : audio;
                if (!final && samples.size()<chunk) return;
                double began=diagnostics ? now() : 0;
                auto text=decoder->decode(stream,samples,final,threshold);
                double seconds=diagnostics ? now()-began : 0;
                stream.seconds+=seconds;
                // Keep unverified partial words out of both the GUI and the focused field.
                if (verifier && !final) return;
                double score=verifier ? verifier->similarity(audio) : 0;
                Recording recording;
                if (retain && final && (!verifier || score>=*thresholdScore))
                    recording=std::make_shared<Audio>(audio.begin(),audio.end());
                if (final || !retain) detector->clearAudio();
                if (!final && (text.empty() || (!typing && text==partial))) return;
                // Keep recognition and spoken controls raw. Only the insertion path sees formatting.
                double formattingStart=diagnostics ? now() : 0;
                string insertion=text;
                auto control=(final || typing) ? Dictation::control(text) : Dictation::Control::None;
                bool format=typing && formatter && !text.empty() && (!verifier || score>=*thresholdScore)
                    && control==Dictation::Control::None;
                if (format) {
                    auto input=final ? numbers->normalize(text) : text;
                    if (input!=partial) formattedPartial=formatter->format(input);
                    insertion=formattedPartial;
                }
                double formattingMs=diagnostics && format ? (now()-formattingStart)*1000 : 0;
                partial=text;
                double total=stream.seconds*1000;
                size_t duration=stream.samples/16;
                auto original=onsetGeneration;
                dispatch_async(dispatch_get_main_queue(),^{
                    if (generation!=microphoneGeneration) return;
                    if (originalMode!=modeGeneration) return;
                    if (verifier) {
                        bool verified=score>=*options.similarityThreshold;
                        Json decision{{"event",verified?"speaker_verified":"speaker_rejected"},{"turn",current}};
                        if (options.diagnostics) decision["similarity"]=score;
                        emit(std::move(decision));
                        if (!verified) {
                            if (dictation) {
                                dictation->submitPending=false;
                                dictation->silence(*options.dictationTimeout);
                            }
                            return;
                        }
                    }
                    if (verifier) playback.interrupt();
                    Json event{{"event",final?"transcript_final":"transcript_partial"},
                               {"turn",current},{"text",text}};
                    if (diagnostics && options.diagnostics) {
                        event["transcriber"]="zipformer";
                        event["transcription_ms"]=seconds*1000;
                        event["zipformer_ms"]=total;
                        event["audio_ms"]=duration;
                        if (format) event["formatting_ms"]=formattingMs;
                    }
                    routeTranscript(insertion,final,control,current,original,std::move(event),recording);
                });
            } catch (const std::exception& e) {
                string reason=e.what();
                dispatch_async(dispatch_get_main_queue(),^{
                    if (generation==microphoneGeneration) audioFailure(reason);
                });
            }
        });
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
        : options(config), assets(data), started(time), runtimeLoaded(config.diagnostics ? now() : 0), releaseFiles(release) {}

    void launch() {
        interruptSignal = onSignal(SIGINT);
        terminateSignal = onSignal(SIGTERM);
        // Keep playback references in the same FIFO as captured mic frames.
        playback.track=[this](Playback::Output event,std::shared_ptr<Audio> part) {
            inference.submit(^{
                switch (event) {
                    case Playback::Output::queued: detector->queued(*part); break;
                    case Playback::Output::played: detector->played(); break;
                    case Playback::Output::interrupted: detector->interrupted(); break;
                }
            });
        };
        audio.frame = [this](Detector::Frame frame) { microphone(frame); };
        audio.failed = [this](const string& message) { audioFailure(message); };
        inference.submit(^{
            try {
                if (options.verifySpeaker) {
                    speaker=std::make_shared<Speaker>(assets.speaker);
                    speaker->load(options.speakerReference);
                }
                semantic=std::make_unique<Semantic>(assets);
            } catch (const std::exception& e) {
                string reason=e.what();
                dispatch_async(dispatch_get_main_queue(),^{
                    errorEvent(reason);
                    shutdown(1);
                });
                return;
            }
            dispatch_async(dispatch_get_main_queue(),^{
                if (quitting) return;
                releaseFiles();
                auto ready=[this](string problem) {
                    if (!problem.empty()) {
                        errorEvent(problem);
                        return shutdown(1);
                    }
                    if (quitting) return;
                    state("ready");
                    input=dispatch_source_create(DISPATCH_SOURCE_TYPE_READ,STDIN_FILENO,0,dispatch_get_main_queue());
                    dispatch_source_set_event_handler(input,^{ readInput(); });
                    dispatch_resume(input);
                };
                if (options.speech) playback.configure(assets,options,ready);
                else ready({});
            });
        });
    }
};

}  // namespace hearsay

extern "C" int hearsay_run(const std::string& fields, const hearsay::Assets& assets,
                           double started, void (*releaseFiles)()) {
    auto session = new hearsay::Session(hearsay::Options(hearsay::Json::parse(fields)), assets, started, releaseFiles);
    session->launch();
    // NSWorkspace refreshes focus on the main run loop. Its default mode
    // also services our dispatch queue until Session::shutdown exits.
    while (true) {
        @autoreleasepool {
            if (![NSRunLoop.mainRunLoop runMode:NSDefaultRunLoopMode beforeDate:NSDate.distantFuture])
                throw std::runtime_error("HearSay main run loop stopped unexpectedly");
        }
    }
}
