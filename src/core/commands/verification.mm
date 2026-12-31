#include "verification.hpp"

namespace hearsay {
using std::runtime_error;
id attribute(id element, CFStringRef key) {
    if (!element) return nil;
    CFTypeRef result=nullptr;
    if (AXUIElementCopyAttributeValue((__bridge AXUIElementRef)element,key,&result)!=kAXErrorSuccess) return nil;
    return CFBridgingRelease(result);
}
id application(int pid) {
    AXUIElementRef app=AXUIElementCreateApplication(pid);
    if (!app) throw runtime_error("No focused application");
    AXUIElementSetMessagingTimeout(app,.12);
    return CFBridgingRelease(app);
}
id focusedWindow(int pid) {
    id window=attribute(application(pid),kAXFocusedWindowAttribute);
    if (!window) throw runtime_error("No focused window");
    return window;
}

namespace {
// Only inspect browser chrome. Page content may contain unrelated ARIA tabs.
id tabGroup(id window) {
    NSMutableArray *queue=[NSMutableArray arrayWithObject:window];
    const double deadline=now()+.06;
    for (NSUInteger i=0;i<queue.count && i<64 && now()<deadline;++i) {
        id item=queue[i];
        NSString *role=attribute(item,kAXRoleAttribute);
        if ([role isEqual:@"AXTabGroup"]) return item;
        if (![role isEqual:@"AXWindow"] && ![role isEqual:@"AXGroup"] &&
            ![role isEqual:@"AXToolbar"] && ![role isEqual:@"AXSplitGroup"]) continue;
        NSArray *children=attribute(item,kAXChildrenAttribute);
        if ([children isKindOfClass:NSArray.class]) [queue addObjectsFromArray:children];
    }
    return nil;
}

NSArray *tabs(id group) {
    NSArray *items=attribute(group,kAXTabsAttribute);
    if ([items isKindOfClass:NSArray.class] && items.count) return items;
    // Some Chromium builds expose tab buttons directly in AXChildren.
    NSArray *children=attribute(group,kAXChildrenAttribute);
    if (![children isKindOfClass:NSArray.class] || children.count>32) return nil;
    NSMutableArray *buttons=[NSMutableArray array];
    for (id item in children) {
        NSString *role=attribute(item,kAXRoleAttribute);
        if ([role isEqual:@"AXRadioButton"] || [role isEqual:@"AXTab"]) [buttons addObject:item];
        else if (![role isEqual:@"AXButton"]) return nil; // partial or grouped list
    }
    return buttons.count ? buttons : nil;
}

bool selected(id tab) {
    id value=attribute(tab,kAXSelectedAttribute) ?: attribute(tab,kAXValueAttribute);
    return [value isEqual:@YES];
}

Verification browserCheck(const Action& a,id window,int pid) {
    id group=tabGroup(window);
    if (!group) return {};
    NSArray *before=tabs(group);
    if (!before.count) return {};
    NSUInteger count=before.count;
    NSUInteger number=0;
    if (a.id=="tab.number") number=a.value.back()-'0';
    if (a.id=="tab.first") number=1;
    if (a.id=="tab.last") number=count;
    if (number>count)
        throw CommandFailure("tab-not-found","Tab "+std::to_string(number)+" doesn't exist. Only "+
            std::to_string(count)+(count==1?" tab is open.":" tabs are open."));
    id target=number ? before[number-1] : nil;
    bool adding=a.id=="tab.new";
    return [window,pid,group,target,count,adding,number] {
        if (![window isEqual:attribute(application(pid),kAXFocusedWindowAttribute)]) return false;
        NSArray *after=tabs(group);
        if (!after.count) return false;
        if (target) return after.count==count && [target isEqual:after[number-1]] && selected(target);
        return adding ? after.count==count+1 : after.count+1==count;
    };
}
} // namespace

Verification prepareVerification(const Action& act,const Focus& focus) {
    const auto& key=act.id;
    if (key=="app.quit" || key=="app.hide") {
        auto app=[NSRunningApplication runningApplicationWithProcessIdentifier:focus.pid];
        if (!app) return {};
        bool quit=key=="app.quit";
        return [app,quit] { return quit ? bool(app.terminated) : bool(app.hidden); };
    }
    if (key=="clipboard.paste" || key=="clipboard.plain") {
        NSArray *items=NSPasteboard.generalPasteboard.pasteboardItems;
        if (items && !items.count)
            throw CommandFailure("empty-clipboard","The clipboard is empty.");
        return {};
    }
    bool tab=key=="tab.number" || key=="tab.first" || key=="tab.last" ||
             key=="tab.new" || key=="tab.close";
    if (tab && !browser(appGroup(focus.bundle))) return {};
    bool closing=key=="window.close" || key=="tab.closeAll";
    if (!tab && !closing && key!="window.minimize" && key!="window.fullscreen" &&
        key!="window.exitFullscreen" && key!="window.toggleFullscreen") return {};
    id window=attribute(application(focus.pid),kAXFocusedWindowAttribute);
    if (!window) return {};
    if (tab) return browserCheck(act,window,focus.pid);
    if (closing) {
        id app=application(focus.pid);
        NSArray *before=attribute(app,kAXWindowsAttribute);
        if (![before isKindOfClass:NSArray.class] || ![before containsObject:window]) return {};
        return [app,window] {
            NSArray *after=attribute(app,kAXWindowsAttribute);
            return [after isKindOfClass:NSArray.class] && ![after containsObject:window];
        };
    }
    bool minimize=key=="window.minimize";
    CFStringRef field=minimize?kAXMinimizedAttribute:CFSTR("AXFullScreen");
    id before=attribute(window,field);
    if (![before isKindOfClass:NSNumber.class]) return {};
    bool desired=key=="window.toggleFullscreen" ? ![before boolValue] : key!="window.exitFullscreen";
    return [window,field,desired] { return bool([attribute(window,field) isEqual:@(desired)]); };
}
} // namespace hearsay
