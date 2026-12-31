#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <Carbon/Carbon.h>
#import <CoreAudio/CoreAudio.h>
#import <IOKit/hidsystem/ev_keymap.h>
#include "verification.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace hearsay {
using std::runtime_error;
namespace {
NSString* ns(const string& value) { return [NSString stringWithUTF8String:value.c_str()]; }
string utf8(NSString *value) { return value.UTF8String ?: ""; }
void press(id item) {
    if (!item || [attribute(item,kAXEnabledAttribute) isEqual:@NO] ||
        AXUIElementPerformAction((__bridge AXUIElementRef)item,kAXPressAction)!=kAXErrorSuccess)
        throw CommandFailure("control-unavailable","The selected control is unavailable or disabled");
}
void menuAction(int pid,const string& path) {
    id bar=attribute(application(pid),kAXMenuBarAttribute);
    NSArray *parts=[ns(path) componentsSeparatedByString:@"/"];
    id parent=bar;
    for (NSUInteger i=0;i<parts.count;++i) {
        NSString *label=parts[i];
        NSArray *children=attribute(parent,kAXChildrenAttribute);
        id match=nil;
        for (id child in children) {
            NSString *title=attribute(child,kAXTitleAttribute);
            if ((i==0 && [label isEqual:@"Apple"] && child==children.firstObject) ||
                [title isEqualToString:label] ||
                [[title stringByReplacingOccurrencesOfString:@"..." withString:@"…"] isEqualToString:label]) {
                match=child;
                break;
            }
        }
        if (!match) throw CommandFailure("menu-unavailable","Menu item unavailable: "+path);
        if (i+1==parts.count) { press(match); return; }
        NSArray *menus=attribute(match,kAXChildrenAttribute);
        parent=menus.firstObject;
    }
}

void shortcut(const string& chord) {
    static const std::map<string,CGKeyCode> codes{
        {"a",0},{"s",1},{"d",2},{"f",3},{"h",4},{"g",5},{"z",6},{"x",7},{"c",8},{"v",9},
        {"b",11},{"q",12},{"w",13},{"e",14},{"r",15},{"y",16},{"t",17},{"1",18},{"2",19},
        {"3",20},{"4",21},{"6",22},{"5",23},{"=",24},{"9",25},{"7",26},{"-",27},{"8",28},
        {"0",29},{"]",30},{"o",31},{"u",32},{"[",33},{"i",34},{"p",35},{"return",36},
        {"l",37},{"j",38},{"'",39},{"k",40},{";",41},{"backslash",42},{",",43},{"/",44},
        {"n",45},{"m",46},{".",47},{"tab",48},{"space",49},{"grave",50},{"delete",51},{"escape",53},
        {"f1",122},{"f2",120},{"f3",99},{"f4",118},{"f5",96},{"f6",97},{"f7",98},{"f8",100},
        {"f9",101},{"f10",109},{"f11",103},{"f12",111},{"forwarddelete",117},
        {"home",115},{"end",119},{"pageup",116},{"pagedown",121},{"left",123},{"right",124},{"down",125},{"up",126}
    };
    CGEventFlags flags=0;
    size_t start=0,plus=0;
    while ((plus=chord.find('+',start))!=string::npos) {
        string key=chord.substr(start,plus-start);
        if (key=="cmd") flags|=kCGEventFlagMaskCommand;
        else if (key=="alt") flags|=kCGEventFlagMaskAlternate;
        else if (key=="ctrl") flags|=kCGEventFlagMaskControl;
        else if (key=="shift") flags|=kCGEventFlagMaskShift;
        else throw runtime_error("Unknown shortcut modifier: "+key);
        start=plus+1;
    }
    auto it=codes.find(chord.substr(start));
    if (it==codes.end()) throw runtime_error("Unknown key: "+chord);
    for (bool down:{true,false}) {
        auto event=CGEventCreateKeyboardEvent(nullptr,it->second,down);
        if (!event) throw runtime_error("Cannot create keyboard event");
        CGEventSetFlags(event,flags);
        CGEventPost(kCGHIDEventTap,event);
        CFRelease(event);
    }
}
void click(const string& kind) {
    auto source=CGEventCreate(nullptr);
    if (!source) throw runtime_error("Cannot read pointer location");
    auto point=CGEventGetLocation(source);
    CFRelease(source);
    bool right=kind=="right";
    for (int i=1;i<=(kind=="double" ? 2 : 1);++i) {
        for (bool down:{true,false}) {
            auto type=right ? (down?kCGEventRightMouseDown:kCGEventRightMouseUp) :
                              (down?kCGEventLeftMouseDown:kCGEventLeftMouseUp);
            auto event=CGEventCreateMouseEvent(nullptr,type,point,right?kCGMouseButtonRight:kCGMouseButtonLeft);
            if (!event) throw runtime_error("Cannot create mouse event");
            CGEventSetIntegerValueField(event,kCGMouseEventClickState,i);
            CGEventPost(kCGHIDEventTap,event);
            CFRelease(event);
        }
    }
}
CGRect bounds(id element) {
    CGPoint point{};
    CGSize size{};
    id p=attribute(element,kAXPositionAttribute),s=attribute(element,kAXSizeAttribute);
    if (!p || !s || !AXValueGetValue((__bridge AXValueRef)p,kAXValueTypeCGPoint,&point) ||
        !AXValueGetValue((__bridge AXValueRef)s,kAXValueTypeCGSize,&size) || size.width<=0 || size.height<=0)
        return CGRectNull;
    return {point,size};
}
std::optional<CGPoint> scrollPoint(int pid) {
    id app=application(pid);
    CGRect window=bounds(attribute(app,kAXFocusedWindowAttribute));
    if (CGRectIsEmpty(window)) return {};
    id item=attribute(app,kAXFocusedUIElementAttribute);
    for (int depth=0;item && depth<32;++depth) {
        NSString *role=attribute(item,kAXRoleAttribute);
        if ([role isEqual:@"AXScrollArea"] || [role isEqual:@"AXWebArea"]) {
            // Web areas can be taller than the screen. Target the visible
            // intersection, without moving the user's pointer.
            auto area=CGRectIntersection(window,bounds(item));
            if (!CGRectIsEmpty(area)) return CGPoint{CGRectGetMidX(area),CGRectGetMidY(area)};
        }
        if ([role isEqual:@"AXWindow"]) break;
        item=attribute(item,kAXParentAttribute);
    }
    return CGPoint{CGRectGetMidX(window),CGRectGetMidY(window)};
}
void scroll(CGPoint point, int pid, const string& direction, int distance) {
    bool vertical=direction=="up" || direction=="down";
    int delta=(direction=="down" || direction=="right") ? -distance : distance;
    auto event=CGEventCreateScrollWheelEvent(nullptr,kCGScrollEventUnitPixel,2,vertical?delta:0,vertical?0:delta);
    if (!event) throw runtime_error("Cannot create scroll event");
    CGEventSetLocation(event,point);
    CGEventPostToPid(pid,event);
    CFRelease(event);
}

// Use the system output device for reversible volume changes, including mute.
struct Volume {
    AudioDeviceID device{};
    Float32 level{};
    UInt32 muted{};
    bool hasLevel=false,hasMute=false;
    static AudioObjectPropertyAddress address(AudioObjectPropertySelector selector) {
        return {selector,kAudioDevicePropertyScopeOutput,kAudioObjectPropertyElementMain};
    }
    Volume() {
        AudioObjectPropertyAddress key{kAudioHardwarePropertyDefaultOutputDevice,kAudioObjectPropertyScopeGlobal,kAudioObjectPropertyElementMain};
        UInt32 bytes=sizeof(device);
        if (AudioObjectGetPropertyData(kAudioObjectSystemObject,&key,0,nullptr,&bytes,&device)!=noErr)
            throw CommandFailure("no-audio-output","No default audio output device");
        auto volume=address(kAudioDevicePropertyVolumeScalar);
        bytes=sizeof(level);
        hasLevel=AudioObjectGetPropertyData(device,&volume,0,nullptr,&bytes,&level)==noErr;
        auto mute=address(kAudioDevicePropertyMute);
        bytes=sizeof(muted);
        hasMute=AudioObjectGetPropertyData(device,&mute,0,nullptr,&bytes,&muted)==noErr;
    }
    bool matches(const Volume& actual,bool mute) const {
        if (device!=actual.device) return false;
        return mute ? actual.hasMute && muted==actual.muted :
                      actual.hasLevel && std::abs(actual.level-level)<.001f;
    }
    void write(bool mute) const {
        auto key=address(mute?kAudioDevicePropertyMute:kAudioDevicePropertyVolumeScalar);
        if ((mute && !hasMute) || (!mute && !hasLevel) ||
            AudioObjectSetPropertyData(device,&key,0,nullptr,mute?sizeof(muted):sizeof(level),
                mute?(const void*)&muted:(const void*)&level)!=noErr)
            throw CommandFailure("volume-unsupported","The output device does not support this volume control");
    }
};
void media(const string& name) {
    static const std::map<string,int> map{{"next",NX_KEYTYPE_NEXT},{"previous",NX_KEYTYPE_PREVIOUS},
        {"play",NX_KEYTYPE_PLAY},{"brighter",NX_KEYTYPE_BRIGHTNESS_UP},{"dimmer",NX_KEYTYPE_BRIGHTNESS_DOWN}};
    for (int state:{0xa00,0xb00}) {
        NSEvent *event=[NSEvent otherEventWithType:NSEventTypeSystemDefined location:NSZeroPoint
            modifierFlags:(NSEventModifierFlags)state timestamp:0 windowNumber:0 context:nil subtype:8
            data1:(map.at(name)<<16)|state data2:-1];
        if (!event.CGEvent) throw runtime_error("Cannot send media key");
        CGEventPost(kCGHIDEventTap,event.CGEvent);
    }
}
NSURL *appURL(const string& name) {
    NSWorkspace *workspace=NSWorkspace.sharedWorkspace;
    NSURL *url=nil;
    if (name=="@default")
        url=[workspace URLForApplicationToOpenURL:[NSURL URLWithString:@"https://example.com"]];
    else {
        string bundle=appBundle(name);
        if (!bundle.empty()) url=[workspace URLForApplicationWithBundleIdentifier:ns(bundle)];
    }
    return url;
}
NSURL *siteURL(const Action& action) {
    if (action.kind==Kind::OpenSite) {
        NSURL *url=[NSURL URLWithString:ns(action.value)];
        if (!url.host.length || url.user || url.password ||
            (![url.scheme.lowercaseString isEqual:@"https"] && ![url.scheme.lowercaseString isEqual:@"http"]))
            throw runtime_error("Invalid website address");
        return url;
    }
    static const std::map<string,std::pair<string,string>> providers{
        {"google",{"https://www.google.com/search","q"}},{"github",{"https://github.com/search","q"}},
        {"youtube",{"https://www.youtube.com/results","search_query"}},{"duckduckgo",{"https://duckduckgo.com/","q"}},
        {"wikipedia",{"https://en.wikipedia.org/w/index.php","search"}}};
    auto& provider=providers.at(action.target);
    NSURLComponents *url=[NSURLComponents componentsWithString:ns(provider.first)];
    url.queryItems=@[[NSURLQueryItem queryItemWithName:ns(provider.second) value:ns(action.value)]];
    url.percentEncodedQuery=[url.percentEncodedQuery stringByReplacingOccurrencesOfString:@"+" withString:@"%2B"];
    if (!url.URL) throw runtime_error("Invalid search URL");
    return url.URL;
}
} // namespace

void TextTarget::pressReturn() const {
    requireAccessibility();
    if (!field || focus.pid<=0 || !sameField(current(frontmost())))
        throw CommandFailure("focus-changed","Cannot confirm the dictation field still has focus. Return was not sent.");
    if (IsSecureEventInputEnabled() || [attribute(field,kAXSubroleAttribute) isEqual:@"AXSecureTextField"])
        throw CommandFailure("secure-input","Cannot submit secure input.");
    shortcut("return");
}

bool appInstalled(const string& name) {
    return appURL(name)!=nil;
}

Focus frontmost() {
    auto app=NSWorkspace.sharedWorkspace.frontmostApplication;
    return {app.processIdentifier,utf8(app.bundleIdentifier)};
}
void requireAccessibility() {
    if (AXIsProcessTrusted()) return;
    static bool asked=false;
    if (!asked) {
        asked=true;
        AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)@{(__bridge NSString*)kAXTrustedCheckOptionPrompt:@YES});
    }
    throw CommandFailure("accessibility-required","Enable Accessibility for the process launching HearSay in System Settings, then retry.");
}
struct Desktop::State {
    std::function<void(Json)> report;
    std::optional<Action> active, last;
    Focus origin, previousFocus;
    string lastBrowser;
    std::optional<Volume> volume;
    bool volumeWasMute=false;
    int64_t activeTurn=0;
    double activeStart=0, remaining=0, updated=0, lastReport=0, lastFocusCheck=0, carry=0;
    bool paused=false;
    std::optional<CGPoint> point;
    int scrollPID=0;
    struct Launch { Action action; int64_t turn; double start; };
    std::shared_ptr<Launch> opening;
    dispatch_source_t timer=nullptr;
    uint64_t generation=0;
    int repetitions=0;
    const Options& options;
    State(const Options& config, std::function<void(Json)> f):report(std::move(f)), options(config) {}

    void event(const char* name,const Action& action,int64_t turn,Json extra=Json::object()) {
        extra["event"]=name;
        extra["command"]=action.id;
        if (turn) extra["turn"]=turn;
        report(std::move(extra));
    }
    // Never attribute the next command's effects to a pending observation.
    std::shared_ptr<Verification> pending;
    void finished(const Action& action,int64_t turn,double start,Verification check={}) {
        Json result{{"event","command_dispatched"},{"command",action.id}};
        if (turn) result["turn"]=turn;
        if (options.diagnostics && start) result["execution_ms"]=(now()-start)*1000;
        if (!check) return report(std::move(result));
        auto probe=std::make_shared<Verification>(std::move(check));
        pending=probe;
        auto send=report;
        auto delay=action.id.starts_with("volume.") ? 60 : 240;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW,delay*NSEC_PER_MSEC),dispatch_get_main_queue(),^{
            Json outcome=result;
            try {
                if (*probe && (*probe)()) outcome["event"]="command_succeeded";
            } catch (const std::exception&) {
                // An unreadable postcondition leaves the dispatch unconfirmed.
            }
            *probe={};
            send(std::move(outcome));
        });
    }
    void clear() {
        ++generation;
        if (timer) dispatch_source_cancel(timer);
        timer=nullptr;
        paused=false;
        active.reset();
        activeTurn=0;
    }
    void cancelTimer() {
        if (active) event("command_cancelled",*active,activeTurn);
        clear();
    }
    void cancelLaunch() {
        if (opening) event("command_cancelled",opening->action,opening->turn);
        opening.reset();
    }
    void cancel() {
        if (pending) *pending={};
        cancelTimer();
        cancelLaunch();
    }
    void finish() {
        if (!active) return;
        finished(*active,activeTurn,activeStart);
        clear();
    }
    void remember(const Action& act,Focus focus) {
        // Only operations with a useful repeat or inverse participate in history.
        if (act.kind==Kind::QuitApp || act.kind==Kind::Menu || act.kind==Kind::Type ||
            act.kind==Kind::Window || act.id=="app.quit" ||
            act.id=="finder.trash" || act.kind==Kind::Click) {
            last.reset();
            return;
        }
        last=act;
        previousFocus=focus;
    }
    void open(const Action& act,const Focus& focus,int64_t turn,double start) {
        auto workspace=NSWorkspace.sharedWorkspace;
        bool site=act.kind==Kind::OpenSite || act.kind==Kind::Search;
        string app=site ? (act.kind==Kind::Search ? "" : act.target) :
                   act.kind==Kind::Shortcut ? act.target : act.value;
        if (site) {
            if (app=="@previous") {
                if (lastBrowser.empty()) throw runtime_error("No previous browser in this session.");
                app=lastBrowser;
            }
            if (app.empty() || app=="@browser") app=browserName(focus.bundle);
            if (app.empty()) app="@default";
        }
        NSURL *destination=appURL(app);
        if (!destination) throw CommandFailure("app-not-installed","Application not installed: "+app);
        NSURL *url=site ? siteURL(act) : nil;
        if (act.kind==Kind::Shortcut) requireAccessibility();
        NSWorkspaceOpenConfiguration *config=[NSWorkspaceOpenConfiguration configuration];
        config.activates=YES;
        auto request=std::make_shared<Launch>(Launch{act,turn,start});
        opening=request;
        auto completion=^(NSRunningApplication *running,NSError *error) {
            dispatch_async(dispatch_get_main_queue(), ^{
                if (opening!=request) return;
                opening.reset();
                try {
                    if (error || !running) throw CommandFailure("launch-failed",error?utf8(error.localizedDescription):"Launch failed.");
                    auto target=Focus{running.processIdentifier,utf8(running.bundleIdentifier)};
                    if (site || !browserName(target.bundle).empty()) lastBrowser=app;
                    if (request->action.kind==Kind::Shortcut) {
                        if (frontmost().pid!=running.processIdentifier)
                            throw runtime_error("The requested app did not take focus. No shortcut sent.");
                        if (request->action.count>1) {
                            if (active) cancelTimer();
                            schedule(request->action,target,request->turn);
                            remember(request->action,target);
                            return;
                        }
                    }
                    Verification check;
                    if (request->action.kind==Kind::Shortcut) check=perform(request->action,target);
                    else if (!site) check=[running] {
                        return !running.terminated && frontmost().pid==running.processIdentifier;
                    };
                    remember(request->action,target);
                    finished(request->action,request->turn,request->start,std::move(check));
                } catch (const std::exception& e) {
                    event("command_failed",request->action,request->turn,failureDetails(e));
                }
            });
        };
        if (site) [workspace openURLs:@[url] withApplicationAtURL:destination configuration:config completionHandler:completion];
        else [workspace openApplicationAtURL:destination configuration:config completionHandler:completion];
    }
    Verification perform(const Action& act,const Focus& focus) {
        if (act.kind==Kind::QuitApp) {
            auto running=[NSRunningApplication runningApplicationsWithBundleIdentifier:ns(appBundle(act.value))];
            NSRunningApplication *app=running.firstObject;
            if (!app) throw CommandFailure("app-not-running",act.value+" is not running.");
            if (![app terminate]) throw CommandFailure("quit-failed","Could not request quit for "+act.value);
            return [app] { return bool(app.terminated); };
        }
        if (act.id.starts_with("volume.")) {
            Volume target;
            bool mute=act.value=="mute" || act.value=="unmute";
            if (!mute && target.hasLevel) {
                if (act.value=="louder" && target.level>=1)
                    throw CommandFailure("maximum-volume","Volume is already at maximum.");
                if (act.value=="quieter" && target.level<=0)
                    throw CommandFailure("minimum-volume","Volume is already at minimum.");
            }
            if (!volume || volume->device!=target.device || volumeWasMute!=mute ||
                !last || !last->id.starts_with("volume.")) volume=target;
            volumeWasMute=mute;
            if (mute) target.muted=act.value=="mute";
            else target.level=std::clamp(target.level+(act.value=="louder"?.0625f:-.0625f),0.f,1.f);
            target.write(mute);
            return [target,mute] { return target.matches(Volume(),mute); };
        }
        requireAccessibility();
        auto check=prepareVerification(act,focus);
        if (focus!=frontmost()) throw CommandFailure("focus-changed","Focus changed before execution.");
        switch (act.kind) {
            case Kind::Shortcut: shortcut(act.value); break;
            case Kind::Menu: menuAction(focus.pid,act.value); break;
            case Kind::Click: click(act.value); break;
            case Kind::Window: {
                id window=focusedWindow(focus.pid);
                if (act.value=="close" || act.value=="zoom") {
                    press(attribute(window,act.value=="zoom"?kAXZoomButtonAttribute:kAXCloseButtonAttribute));
                    break;
                }
                if (act.value!="fullscreen" && act.value!="exitFullscreen")
                    throw runtime_error("Unsupported window action");
                auto element=(__bridge AXUIElementRef)window;
                auto desired=act.value=="fullscreen" ? kCFBooleanTrue : kCFBooleanFalse;
                if (AXUIElementSetAttributeValue(element,CFSTR("AXFullScreen"),desired)!=kAXErrorSuccess)
                    throw CommandFailure("fullscreen-unavailable","Cannot set fullscreen for this window");
                break;
            }
            case Kind::Media: media(act.value); break;
            case Kind::Type: TextTarget::current(focus).insert(act.value); break;
            case Kind::Scroll: {
                auto target=scrollPoint(focus.pid);
                if (!target) throw CommandFailure("window-unavailable","No focused window for scrolling");
                scroll(*target,focus.pid,act.value,int(240*act.speed));
                break;
            }
            default: throw runtime_error("Unsupported action.");
        }
        return check;
    }
    void tick() {
        if (!active || paused) return;
        try {
            auto focus=frontmost();
            if (!active->continuous) {
                if (focus!=origin) throw CommandFailure("focus-changed","Focus changed during repeated action.");
                perform(*active,focus);
                if (--repetitions==0) finish();
                return;
            }
            auto time=now();
            double dt=time-updated;
            updated=time;
            if (active->seconds && (remaining-=dt)<=0) return finish();
            if (focus.pid<=0) return;
            if (focus.pid!=scrollPID || time-lastFocusCheck>=.12) {
                point=scrollPoint(focus.pid);
                scrollPID=focus.pid;
                lastFocusCheck=time;
            }
            if (!point) return; // A Space or window transition can briefly leave focus empty.
            carry+=std::min(dt,.05)*300*active->speed;
            int px=int(carry);
            if (px>0) { scroll(*point,focus.pid,active->value,px); carry-=px; }
            if (time-lastReport>=1) {
                lastReport=time;
                event("command_progress",*active,activeTurn,status());
            }
        } catch (const std::exception& e) {
            if (active) event("command_failed",*active,activeTurn,failureDetails(e));
            clear();
        }
    }
    void schedule(const Action& act,const Focus& focus,int64_t turn) {
        active=act;
        origin=focus;
        activeTurn=turn;
        remaining=act.seconds;
        activeStart=updated=lastReport=now();
        scrollPID=0;
        carry=0;
        repetitions=act.count;
        auto ticket=generation;
        timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_main_queue());
        uint64_t interval=act.continuous ? NSEC_PER_SEC/60 : NSEC_PER_MSEC*85;
        dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,interval),interval,1000000);
        dispatch_source_set_event_handler(timer,^{ if (ticket==generation) tick(); });
        dispatch_resume(timer);
    }
    Json status() const {
        Json state{{"active-command",active?Json(active->id):opening?Json(opening->action.id):Json(nullptr)},{"paused",paused},
                   {"last-command",last?Json(last->id):Json(nullptr)}};
        if (opening) state["opening"]=opening->action.id;
        if (active && active->continuous) {
            state["direction"]=active->value;
            state["speed"]=active->speed;
            if (active->seconds>0) state["remaining-seconds"]=remaining;
        }
        return state;
    }
    void control(const Action& act) {
        if (act.kind==Kind::Stop) {
            if (act.value.empty()) cancel();
            else {
                if (!active || active->kind!=Kind::Scroll)
                    throw CommandFailure("no-active-scroll","No scrolling is active.");
                cancelTimer();
            }
            return;
        }
        if (!timer || !active) throw CommandFailure("no-active-command","No ongoing action.");
        if (act.kind==Kind::Pause || act.kind==Kind::Resume) {
            paused=act.kind==Kind::Pause;
            updated=now();
            dispatch_source_set_timer(timer,paused ? DISPATCH_TIME_FOREVER : DISPATCH_TIME_NOW,
                active->continuous ? NSEC_PER_SEC/60 : NSEC_PER_MSEC*85,1000000);
        } else if (!active->continuous) throw CommandFailure("no-active-scroll","No active auto scroll.");
        else if (act.kind==Kind::Speed) {
            auto speed=std::clamp(active->speed*(act.value=="faster"?1.5:1./1.5),.1,12.);
            if (speed==active->speed) throw CommandFailure("scroll-speed-limit","Scrolling is already at its speed limit.");
            active->speed=speed;
        } else if (act.kind==Kind::Reverse) {
            auto& d=active->value;
            d=d=="up"?"down":d=="down"?"up":d=="left"?"right":"left";
        } else if (act.kind==Kind::Extend) {
            if (!active->seconds) throw runtime_error("Auto scroll already has no time limit.");
            remaining+=act.seconds;
            active->seconds+=act.seconds;
        }
        if (active->continuous) {
            last=*active;
            last->id="scroll."+active->value;
        }
        event("command_progress",*active,activeTurn,status());
    }
    void execute(Action act,Focus focus,int64_t turn) {
        if (pending) *pending={};
        auto start=options.diagnostics ? now() : 0;
        if (act.kind==Kind::Stop || act.kind==Kind::Pause || act.kind==Kind::Resume ||
            act.kind==Kind::Speed || act.kind==Kind::Reverse || act.kind==Kind::Extend) {
            control(act);
            Json timing=Json::object();
            if (start) timing["execution_ms"]=(now()-start)*1000;
            event("command_succeeded",act,turn,std::move(timing));
            return;
        }
        if (act.kind==Kind::Restore) {
            if (!volume || volume->device!=Volume().device) throw CommandFailure("no-volume-history","No volume history for this device.");
            auto target=*volume;
            bool mute=volumeWasMute;
            target.write(mute);
            volume.reset();
            finished(act,turn,start,[target,mute] { return target.matches(Volume(),mute); });
            return;
        }
        if (act.kind==Kind::Repeat || act.kind==Kind::Undo) {
            if (!last) throw CommandFailure("no-command-history","No repeatable action yet.");
            if (act.kind==Kind::Repeat) {
                if (last->kind==Kind::Shortcut && previousFocus.bundle!=focus.bundle)
                    throw runtime_error("Switch back to the original app before repeating its shortcut.");
                int times=act.count;
                act=*last;
                if (times!=1) act.count=times;
            } else {
                if (previousFocus.bundle!=focus.bundle) throw runtime_error("The previous app no longer has focus.");
                string inverse;
                if (last->id=="tab.close" || last->id=="tab.new" || last->id=="tab.restore")
                    inverse=last->id=="tab.close"?"tab.restore":"tab.close";
                else if (last->id=="browser.back" || last->id=="browser.forward")
                    inverse=last->id=="browser.back"?"browser.forward":"browser.back";
                else if (last->id=="clipboard.paste" || last->id=="edit.delete" || last->id=="edit.deleteWord" ||
                         last->id=="clipboard.cut" || last->id=="edit.redo") inverse="edit.undo";
                else if (last->id=="edit.undo") inverse="edit.redo";
                if (inverse.empty()) throw CommandFailure("undo-unavailable","No matching inverse for this action.");
                auto binding=commandBinding(inverse,focus.bundle);
                if (!binding) throw runtime_error("Inverse unavailable in this application.");
                act=*binding;
            }
        }
        if (focus!=frontmost()) throw CommandFailure("focus-changed","Focus changed before execution.");
        bool launch=act.kind==Kind::OpenApp || act.kind==Kind::OpenSite || act.kind==Kind::Search ||
                    (act.kind==Kind::Shortcut && !act.target.empty());
        if (opening) cancelLaunch();
        if (active && (act.continuous || act.count>1 || !active->continuous)) cancelTimer();
        if (launch) return open(act,focus,turn,start);
        if (act.continuous || act.count>1) {
            requireAccessibility();
            schedule(act,focus,turn);
            remember(act,focus);
            return;
        }
        auto check=perform(act,focus);
        remember(act,focus);
        finished(act,turn,start,std::move(check));
    }
};
Desktop::Desktop(const Options& options,std::function<void(Json)> report)
    : state(std::make_unique<State>(options,std::move(report))) {}
Desktop::~Desktop()=default;
void Desktop::execute(Action action,Focus focus,int64_t turn) { state->execute(std::move(action),focus,turn); }
void Desktop::cancel() { state->cancel(); }
Json Desktop::status() const { return state->status(); }
} // namespace hearsay
