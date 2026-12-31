#include "shared.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>

namespace hearsay {
Dictation::Dictation(int seconds,std::function<void()> expire) : destination(TextTarget::current(frontmost())) {
    timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_main_queue());
    dispatch_source_set_event_handler(timer,^{ @autoreleasepool { if (quietSince) expire(); } });
    dispatch_resume(timer);
    silence(seconds);
}

Dictation::~Dictation() {
    dispatch_source_cancel(timer);
}

void Dictation::silence(int seconds) {
    quietSince=now();
    retime(seconds);
}

void Dictation::retime(int seconds) {
    if (!quietSince) return;
    double remaining=std::max(0.0,seconds-(now()-quietSince));
    dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,int64_t(remaining*NSEC_PER_SEC)),
                              DISPATCH_TIME_FOREVER,0);
}

void Dictation::begin() {
    quietSince=0;
    dispatch_source_set_timer(timer,DISPATCH_TIME_FOREVER,DISPATCH_TIME_FOREVER,0);
    auto current=TextTarget::current(frontmost());
    if (!target.sameField(current)) separate=false;
    target=std::move(current);
    previous.clear();
    written=0;
}

// Activation phrases must stand alone. Do not strip filler words from dictated text.
string Dictation::normalizedPhrase(const string& text) {
    string words;
    bool space=false;
    for (unsigned char c:text) {
        if (std::isspace(c) || std::ispunct(c)) { space=true; continue; }
        if (space && !words.empty()) words+=' ';
        words+=char(std::tolower(c));
        space=false;
    }
    return words;
}

Dictation::Control Dictation::control(const string& text) {
    const auto words=normalizedPhrase(text);
    if (words=="enter dictation") return Control::Enter;
    if (words=="exit dictation") return Control::Exit;
    if (words=="submit dictation") return Control::Submit;
    return Control::None;
}

string Dictation::update(const string& text,bool final,Verification& check) {
    std::istringstream in(text);
    vector<string> current;
    for (string word;in>>word;) current.push_back(word);
    size_t stable=current.size();
    if (!final) {
        // A partial may end mid-word. Only commit complete words shared by both updates.
        stable=0;
        while (stable+1<current.size() && stable+1<previous.size() &&
               current[stable]==previous[stable]) {
            // A later unit can rewrite an entire span ("twenty five dollars" -> "$25").
            if (NumberFormatter::startsNumber(current[stable])) break;
            ++stable;
        }
        previous=current;
        if (stable && current.size()<=2) {
            const auto first=normalizedPhrase(current.front());
            if (first=="exit" || first=="enter" || first=="submit") return {};
        }
    }
    string delta;
    for (size_t i=written;i<stable;++i) {
        if (separate && std::string_view(".,?!:;").find(current[i][0])==std::string_view::npos) delta+=' ';
        delta+=current[i];
        separate=true;
    }
    if (!delta.empty()) {
        check=target.type(delta);
        destination=target;
        written=stable;
    }
    return delta;
}
} // namespace hearsay
