#include "shared.hpp"
#include <iterator>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace hearsay {
namespace {
string lower(string input) {
    for (char& c : input) if (c >= 'A' && c <= 'Z') c += 'a'-'A';
    return input;
}
string strip(string s) {
    auto a = s.find_first_not_of(" \t\n\r");
    if (a == string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\n\r")-a+1);
}
vector<string> words(const string& s) {
    std::istringstream in(s);
    return {std::istream_iterator<string>(in), std::istream_iterator<string>()};
}
string join(const vector<string>& parts, size_t from, size_t end) {
    string result;
    for (size_t i=from; i<end; ++i) {
        if (!result.empty()) result += " ";
        result += parts[i];
    }
    return result;
}
bool among(const string& word, std::initializer_list<std::string_view> matches) {
    return std::find(matches.begin(),matches.end(),word)!=matches.end();
}
bool takePrefix(string& text, std::initializer_list<std::string_view> options) {
    for (auto option : options) if (text.starts_with(option)) {
        text.erase(0,option.size());
        return true;
    }
    return false;
}
int number(const string& s) {
    static const vector<string> units{"zero","one","two","three","four","five","six","seven","eight","nine",
        "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"};
    static const vector<string> tens{"","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"};
    if (s=="a" || s=="an") return 1;
    if (s.empty()) return 0;
    if (s.size() <= 8 && s.find_first_not_of("0123456789")==string::npos) return std::stoi(s);
    auto i=std::find(units.begin(),units.end(),s);
    if (i!=units.end()) return int(i-units.begin());
    auto split=s.find(' ');
    auto t=std::find(tens.begin()+2,tens.end(),s.substr(0,split));
    if (t==tens.end()) return 0;
    if (split==string::npos) return int(t-tens.begin())*10;
    i=std::find(units.begin()+1,units.begin()+10,s.substr(split+1));
    return i==units.begin()+10 ? 0 : int(t-tens.begin())*10 + int(i-units.begin());
}
double duration(double value,const string& unit) {
    if (among(unit,{"second","seconds","sec","secs"})) return value;
    if (among(unit,{"minute","minutes","min","mins"})) return value*60;
    if (among(unit,{"hour","hours"})) return value*3600;
    return 0;
}

string chord(const string& request) {
    auto parts=words(request);
    if (parts.empty()) return {};
    if (parts.size()>1 && parts.back()=="key") parts.pop_back();
    string out;
    for (size_t i=0; i<parts.size(); ++i) {
        string key=parts[i];
        if (key=="command") key="cmd";
        if (key=="control") key="ctrl";
        if (key=="option") key="alt";
        if (key=="plus" && i+1<parts.size()) continue;
        if (key=="page" && i+1<parts.size()) key+=parts[++i];
        if (key=="space" && i+1<parts.size() && parts[i+1]=="bar") ++i;
        if (key=="spacebar") key="space";
        if (key=="enter") key="return";
        if (key=="esc") key="escape";
        if (key=="backspace") key="delete";
        if (key=="comma") key=",";
        if (key=="period") key=".";
        if (key=="slash") key="/";
        if (key=="minus") key="-";
        if (key=="plus" || key=="equals") key="=";
        if (key=="arrow" && i+1<parts.size()) key=parts[++i];
        if (i+1<parts.size() && parts[i+1]=="arrow") ++i;
        if (i+1<parts.size()) {
            if (!among(key,{"cmd","ctrl","shift","alt"}) || out.find(key+"+")!=string::npos) return {};
            out+=key+"+";
        } else {
            if (key.size()!=1 && !among(key,{"return","escape","delete","space","tab","pageup","pagedown",
                "home","end","left","right","up","down","grave","backslash","forwarddelete",
                "f1","f2","f3","f4","f5","f6","f7","f8","f9","f10","f11","f12"})) return {};
            out+=key;
        }
    }
    if (out=="cmd+ctrl+q" || out=="ctrl+cmd+q") return {};
    return out;
}

// App bindings are resolved before inference. More specific bindings replace
// a general binding with the same ID, without changing the language model.
vector<size_t> buildBindings(const string& app) {
    static const std::set<string> common{
        "control","applications","windows","desktops","system","files","screenshots","websites",
        "clipboard","keyboard","navigation","mouse","media","editing","search","scrolling"
    };
    const auto& catalog=definitions();
    vector<size_t> result;
    auto include=[&](const string& scope) {
        for (size_t i=0;i<catalog.size();++i) {
            auto& a=catalog[i].action;
            if (scope.empty()) {
                if (!common.contains(a.group)) continue;
            } else {
                if (scope!=a.group) continue;
                std::erase_if(result,[&](size_t j){return catalog[j].action.id==a.id;});
            }
            result.push_back(i);
        }
    };
    include({});
    for (const auto& scope:appFamilies(app)) include(scope);
    if (!app.empty()) include(app);
    std::reverse(result.begin(),result.end());
    return result;
}

const vector<size_t>& bindings(const string& group) {
    static const auto byGroup=[] {
        std::map<string,vector<size_t>> table;
        table.emplace("",buildBindings(""));
        for (const auto& app:apps)
            if (!table.contains(app.group)) table.emplace(app.group,buildBindings(app.group));
        return table;
    }();
    return byGroup.at(group);
}

// These fields supply concrete values only. They never return an Action.
struct Arguments {
    string query, target, url, keys, text, engine;
    const App* named=nullptr;
    const App* destination=nullptr;
    int count=1, position=0;
    bool counted=false, continuous=false, bareChrome=false;
    double seconds=0, speed=1;
};

bool hostName(const string& host) {
    if (host.empty() || host.size()>253 || host.find('.')==string::npos || host.back()=='.') return false;
    size_t start=0;
    while (start<host.size()) {
        auto end=host.find('.',start);
        auto label=host.substr(start,end-start);
        if (label.empty() || label.size()>63 || label.front()=='-' || label.back()=='-' ||
            label.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-")!=string::npos) return false;
        if (end==string::npos) return label.size()>=2 && label.find_first_not_of("abcdefghijklmnopqrstuvwxyz")==string::npos;
        start=end+1;
    }
    return false;
}

// Keep paths, search terms and text-to-type verbatim. An argument may itself
// contain a command, a number, punctuation or a negation.
bool payload(const string& raw, Arguments& args) {
    auto key=lower(raw);
    size_t offset=key.starts_with("please ")?7:0;
    auto capture=[&](const string& prefix,const string& placeholder) {
        if (key.compare(offset,prefix.size(),prefix)!=0) return false;
        args.text=strip(raw.substr(offset+prefix.size()));
        args.query=normalize(prefix+placeholder);
        return true;
    };
    if (capture("type ","text")) return true;
    for (string engine:{"google","youtube","wikipedia","github","duckduckgo","the web",""}) {
        auto prefix=engine.empty() ? "search for " : "search "+engine+" for ";
        if (capture(prefix,"query")) {
            args.engine=engine.empty() || engine=="the web" ? "google" : engine;
            args.query="search for query";
            return true;
        }
    }
    if (!namedApp(args.query) && !sites.contains(args.query) && !args.query.ends_with(" settings") &&
        capture("google ","query")) {
        args.engine="google";
        return true;
    }
    return false;
}

void destination(Arguments& args) {
    auto& q=args.query;
    if (q.ends_with(" there too")) {
        q.resize(q.size()-10);
        args.target="@previous";
    } else if (auto pos=q.rfind(" in ");pos!=string::npos) {
        string name=q.substr(pos+4);
        takePrefix(name,{"the "});
        if (name=="browser" || name=="my browser") args.target="@browser";
        else if (name=="default browser" || name=="my default browser") args.target="@default";
        else {
            args.destination=namedApp(name);
            if (!args.destination) return;
            args.target=args.destination->name;
        }
        q.resize(pos);
    }
}

void entities(const string& raw,Arguments& args) {
    auto& q=args.query;
    auto address=words(raw);
    for (auto part:address) {
        if (!part.empty() && among(part.substr(part.size()-1),{".",",","!","?"})) part.pop_back();
        auto host=lower(part);
        bool scheme=takePrefix(host,{"https://","http://"});
        host=host.substr(0,host.find_first_of("/?#"));
        if (!hostName(host)) continue;
        auto phrase=normalize(part);
        if (phrase.empty() || !q.ends_with(" "+phrase)) continue;
        args.url=scheme ? part : "https://"+part;
        q.replace(q.size()-phrase.size(),phrase.size(),"website");
        return;
    }

    // A named destination can also be inside the phrase ("new Finder
    // window", "open Brave settings"). Keep only the operation in the query.
    if (args.target.empty()) {
        for (string suffix:{" window"," tab"," settings"}) {
            if (!q.ends_with(suffix)) continue;
            auto head=q.substr(0,q.size()-suffix.size());
            for (size_t i=0;i<head.size();) {
                if (auto app=namedApp(head.substr(i))) {
                    args.destination=app;
                    args.target=app->name;
                    q=strip(head.substr(0,i)+suffix.substr(1));
                    return;
                }
                auto space=head.find(' ',i);
                if (space==string::npos) break;
                i=space+1;
            }
        }
    }

    bool siteOnly=!args.target.empty() || q.ends_with(" website") || q.find("website ")!=string::npos;
    bool appSuffix=q.ends_with(" app");
    if (appSuffix) q.resize(q.size()-4);
    if (q.ends_with(" website")) q.resize(q.size()-8);
    for (size_t i=0;i<q.size();) {
        auto name=q.substr(i);
        if (!siteOnly) {
            if (auto app=namedApp(name)) {
                args.named=app;
                args.bareChrome=(q=="chrome" || q=="open chrome" || q=="chrome chrome");
                if (args.bareChrome) q.clear();
                else q.resize(i);
                q+=normalize(app->name);
                if (appSuffix) q+=" app";
                return;
            }
        }
        if (auto site=sites.find(name);site!=sites.end()) {
            args.url="https://"+site->second;
            if (namedApp(name)) q+=" website";
            return;
        }
        auto space=q.find(' ',i);
        if (space==string::npos) break;
        i=space+1;
    }
    if (appSuffix) q+=" app";
}

// A count, an ordinal, and a duration are different data. Keep them out of
// similarity decisions so "five tabs" can never turn into "all tabs".
bool quantities(Arguments& args,bool keyboard) {
    auto tokens=words(args.query);
    vector<string> remaining;
    bool scroll=false;
    int directions=0;
    for (auto& t:tokens) {
        if (among(t,{"scroll","scrolling","autoscroll"})) scroll=true;
        if (among(t,{"up","down","left","right"})) ++directions;
    }
    if (scroll && directions>1) return false;
    scroll=scroll && directions==1;
    for (size_t i=0;i<tokens.size();++i) {
        auto word=tokens[i];
        if ((word=="twice" || word=="thrice") && tokens.front()!="click") {
            if (args.counted) return false;
            args.count=word=="twice"?2:3;
            args.counted=true;
            continue;
        }
        if (scroll) {
            if (word=="autoscroll") { args.continuous=true; word="scroll"; }
            if (among(word,{"automatically","auto","continuously","keep","nonstop","forever","start"})) {
                args.continuous=true;
                continue;
            }
            if (among(word,{"fast","quickly","slow","slowly"})) {
                args.speed=(word=="fast" || word=="quickly") ? 2 : .45;
                continue;
            }
        }
        int n=number(word);
        if (i+1<tokens.size() && n>=20 && n%10==0) {
            if (auto compound=number(word+" "+tokens[i+1])) { n=compound; ++i; }
        }
        if (n && i+1<tokens.size()) {
            auto seconds=duration(n,tokens[i+1]);
            if (seconds>0) {
                if (args.seconds>0) return false;
                args.seconds=seconds;
                if (!remaining.empty() && remaining.back()=="for") remaining.pop_back();
                if (!scroll) remaining.push_back("time");
                ++i;
                continue;
            }
        }
        bool repeat=i+1<tokens.size() && among(tokens[i+1],{"time","times"});
        // "one page" and "move one space" carry no multiplicity. Keep the
        // wording for BGE. A digit in a chord is a key, not a repetition.
        if ((keyboard && !repeat) || (n==1 && !repeat && i+1<tokens.size()) ||
            word=="a" || word=="an" || (!n && word!="zero" && !std::isdigit((unsigned char)word[0]))) {
            remaining.push_back(word);
            continue;
        }
        if (args.counted || args.position || n<1 || n>100) return false;
        if (i+1==tokens.size()) {
            args.position=n;
            remaining.push_back("number");
            continue;
        }
        if (repeat) ++i;
        else {
            if (tokens[i+1]=="more" && i+2<tokens.size()) ++i;
            if (tokens[i+1]=="more") remaining.push_back("number");
        }
        args.counted=true;
        args.count=n;
    }
    if (scroll && std::find(remaining.begin(),remaining.end(),"for")!=remaining.end()) return false;
    // Repetition can appear before or after the object ("five tabs", "tabs five times").
    if (args.counted && !keyboard && !remaining.empty()) {
        auto& noun=remaining.back();
        if (noun.size()>3 && noun.ends_with("s") && !noun.ends_with("ss")) noun.pop_back();
    }
    args.query=join(remaining,0,remaining.size());
    return !args.query.empty();
}

bool extract(const string& raw,Arguments& args) {
    if (payload(raw,args)) return !args.text.empty();
    destination(args);
    // An explicit keystroke takes a key name, even if it is also a site alias (X).
    auto verb=args.query.substr(0,args.query.find(' '));
    bool keyboard=among(verb,{"press","hit","push"});
    if (!keyboard) entities(raw,args);
    if (!args.url.empty()) return true;
    for (size_t i=1;i<raw.size();++i) {
        if (!std::isdigit((unsigned char)raw[i])) continue;
        // Normalization must not turn a negative or fractional count into a positive integer.
        if (raw[i-1]=='-' || raw[i-1]=='.' || raw[i-1]=='/' ||
            (i>=2 && raw[i-1]==',' && std::isdigit((unsigned char)raw[i-2]))) return false;
    }
    if (!args.named && !quantities(args,keyboard)) return false;
    if (keyboard) {
        if (args.query.size()<=verb.size()) return false;
        auto key=args.query.substr(verb.size()+1);
        takePrefix(key,{"the "});
        if (among(key,{"enter","return","escape","esc"})) return true;
        args.keys=chord(key);
        if (args.keys.empty()) return false;
        args.query=verb+" key";
    }
    return !args.query.empty();
}

// Validate the selected plan. A missing argument or an unsupported modifier
// invalidates it rather than silently executing a different command.
bool applyArguments(Action& action,const Arguments& args,bool (*installed)(const string&)) {
    if (action.kind==Kind::OpenApp && action.id=="app.open") {
        if (!args.named || action.value!=args.named->name) return false;
        if (args.bareChrome && !installed(action.value) && installed("Chromium"))
            action.value="Chromium";
    }
    if (action.kind==Kind::QuitApp && (!args.named || action.value!=args.named->name)) return false;
    if (action.id=="app.quit" && args.named) return false;
    if (action.kind==Kind::OpenSite) {
        if (args.url.empty() || (args.destination && !browser(args.destination->group))) return false;
        action.value=args.url;
        action.target=args.target;
    } else if (!args.target.empty()) {
        if (!args.destination || action.kind!=Kind::Shortcut) return false;
        action.target=args.target;
    }
    if (action.kind==Kind::Type || action.kind==Kind::Search) {
        if (args.text.empty() || (action.kind==Kind::Search && args.engine.empty()) ||
            (action.kind==Kind::Type && !args.engine.empty())) return false;
        action.value=args.text;
        if (!args.engine.empty()) {
            action.target=args.engine;
            action.id+="."+args.engine;
        }
    } else if (!args.text.empty()) return false;
    if (action.id=="keyboard.press") {
        if (args.keys.empty()) return false;
        action.value=args.keys;
    } else if (!args.keys.empty()) return false;
    if (action.id=="tab.number") {
        if (!args.position || args.position>8) return false;
        action.value="cmd+"+std::to_string(args.position);
    } else if (args.position) return false;
    if (action.kind==Kind::Scroll) {
        action.speed=args.speed;
        action.continuous=args.continuous || args.seconds>0;
        action.seconds=args.seconds;
    } else if (action.kind==Kind::Extend) {
        if (!args.seconds) return false;
        action.seconds=args.seconds;
    } else if (args.seconds || args.speed!=1 || args.continuous) return false;
    if (args.counted) {
        if (action.kind!=Kind::Shortcut && action.kind!=Kind::Repeat &&
            !(action.kind==Kind::Scroll && !action.continuous)) return false;
        action.count=args.count;
    }
    return true;
}
} // namespace

string normalize(string text) {
    string cleaned;
    bool gap=false;
    for (size_t pos=0; (pos=text.find("’",pos))!=string::npos;) text.erase(pos,3);
    for (unsigned char c:lower(text)) {
        if (c=='\'') continue;
        if (std::isalnum(c)) {
            if (gap && !cleaned.empty()) cleaned+=" ";
            cleaned+=char(c);
            gap=false;
        } else gap=true;
    }
    auto parts=words(cleaned);
    std::erase_if(parts,[](const auto& w) {
        return among(w,{"fucking","fuckin","freaking","goddamn","damn","please","uh","um"});
    });
    auto out=join(parts,0,parts.size());
    takePrefix(out,{"can you ","could you ","would you "});
    return out;
}

std::optional<Action> commandBinding(const string& id,const string& bundle) {
    for (auto i:bindings(appGroup(bundle)))
        if (definitions()[i].action.id==id) return definitions()[i].action;
    return {};
}

Match matchCommand(const string& text,const string& bundle,Semantic& semantic,
                   bool (*installed)(const string&),bool diagnostics) {
    Match match;
    if (diagnostics) match.diagnostics=Json::object();
    const string raw=strip(text);
    match.normalized=normalize(raw);
    if (match.normalized.empty()) return match;
    if (match.normalized=="quit") {
        if (diagnostics) match.diagnostics["rejected"]="say quit current or name an app";
        return match;
    }
    Arguments args;
    args.query=match.normalized;
    auto reject=[&](const char* reason) {
        if (diagnostics) match.diagnostics["rejected"]=reason;
        match.action.reset();
    };
    if (!extract(raw,args)) {
        reject("incompatible command arguments");
        return match;
    }
    // Reject only conditions independent of the selected action here.
    // Literal text and search payloads may legitimately contain these words.
    auto tokens=args.text.empty() ? words(match.normalized) : vector<string>{};
    auto has=[&](std::initializer_list<std::string_view> values) {
        return std::any_of(tokens.begin(),tokens.end(),[&](const auto& word){return among(word,values);});
    };
    if (args.text.empty()) {
        // Keep removed power commands from falling through to a similar action such as Sleep.
        if (has({"lock","restart","restarted","reboot","shutdown"}) ||
            match.normalized.find("shut down")!=string::npos || match.normalized.find("power off")!=string::npos ||
            (match.normalized.find("turn off")!=string::npos && has({"mac","macbook","computer"}))) {
            reject("unsupported system action");
            return match;
        }
        // Relevance alone cannot distinguish questions about an action
        // from requests, or authorize a larger scope than the user named.
        if (among(tokens.front(),{"i","we","they","you","he","she","is","are","was","does","did",
                                  "want","should","would","could","can","what","why","where","when","which","who"}) ||
            match.normalized.starts_with("do i ") || match.normalized.starts_with("next time ") ||
            has({"not","dont","never","no","cannot","cant","wont","wouldnt","shouldnt","how","if","unless",
                 "instead","except","then","already","later","tomorrow","yesterday","but"})) {
            reject("not a direct request");
            return match;
        }
        if (has({"faster","fast","quickly"}) && has({"slower","slow","slowly"})) {
            reject("conflicting speeds");
            return match;
        }
    }
    auto scope=args.destination ? args.destination->group : appGroup(bundle);
    auto candidates=bindings(scope);
    // Only allow the named app or website as a destination. Other intents
    // remain available, including those scoped to the foreground app.
    std::erase_if(candidates,[&](size_t i) {
        const auto& act=definitions()[i].action;
        if (act.id=="app.open" || act.kind==Kind::QuitApp)
            return !args.named || act.value!=args.named->name;
        if (act.kind==Kind::OpenSite && !act.value.empty()) return act.value!=args.url;
        return false;
    });
    semantic.select(match,args.query.empty()?match.normalized:args.query,candidates);
    if (!match.action) return match;
    auto& action=*match.action;
    if (args.text.empty()) {
        auto example=words(normalize(match.example));
        for (string modifier:{"and","or","without"}) {
            if (std::count(tokens.begin(),tokens.end(),modifier)>std::count(example.begin(),example.end(),modifier)) {
                reject("multiple or qualified actions");
                return match;
            }
        }
        if (args.query.find(" in ")!=string::npos && match.example.find(" in ")==string::npos &&
            !args.query.ends_with(" in this window") && !args.query.ends_with(" in the current window")) {
            reject("unknown destination");
            return match;
        }
        bool all=has({"all","every"});
        if ((action.id=="tab.closeAll" && (!all || has({"other","windows","selected","pinned","except"}))) ||
            ((all || has({"other","selected","last","pinned"})) &&
             (action.id=="tab.close" || action.id=="terminal.close" || action.id=="window.close"))) {
            reject("incompatible tab scope");
            return match;
        }
    }
    if (action.id=="tab.number" && args.position>8) {
        match.failure={{"command",action.id},{"reason","unsupported-tab-number"},
            {"message","Only tabs 1–8 can be selected by number. Say 'last tab' to select the final tab."}};
        match.action.reset();
        return match;
    }
    if (!applyArguments(action,args,installed)) reject("incompatible command arguments");
    return match;
}
} // namespace hearsay
