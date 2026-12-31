#import <Carbon/Carbon.h>
#include "../commands/verification.hpp"
#include <algorithm>

namespace hearsay {
TextTarget TextTarget::current(const Focus& focus) {
    return {focus,focus.pid>0 ? attribute(application(focus.pid),kAXFocusedUIElementAttribute) : nil};
}

bool TextTarget::sameField(const TextTarget& other) const {
    return focus==other.focus && (field==other.field || [field isEqual:other.field]);
}

static NSString *validatedText(const TextTarget& target,const string& text) {
    requireAccessibility();
    if (target.focus.pid<=0 || !target.sameField(TextTarget::current(frontmost()))) throw CommandFailure("focus-changed","Focus changed before text insertion.");
    if (IsSecureEventInputEnabled() || [attribute(target.field,kAXSubroleAttribute) isEqual:@"AXSecureTextField"])
        throw CommandFailure("secure-input","Cannot type into secure input.");
    NSString *value=[NSString stringWithUTF8String:text.c_str()];
    if (!value) throw std::runtime_error("Invalid UTF-8 text.");
    if ([value rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location!=NSNotFound)
        throw std::runtime_error("Cannot type control characters. Send a key command separately.");
    return value;
}

// Chromium editors can ignore a successful AX write or a multi-character key event.
static void postText(const TextTarget& target,NSString *value,bool dictating) {
    for (NSUInteger i=0;i<value.length;) {
        if (i && (!target.sameField(TextTarget::current(frontmost())) || IsSecureEventInputEnabled()))
            throw CommandFailure("focus-changed","Focus changed during text insertion.");
        UniChar chars[20];
        NSUInteger count=dictating ? 1 : std::min<NSUInteger>(std::size(chars),value.length-i);
        if (CFStringIsSurrogateHighCharacter([value characterAtIndex:i+count-1]))
            count=dictating ? 2 : count-1;
        [value getCharacters:chars range:NSMakeRange(i,count)];
        for (bool down:{true,false}) {
            auto event=CGEventCreateKeyboardEvent(nullptr,0,down);
            if (!event) throw std::runtime_error("Cannot create text event");
            CGEventSetFlags(event,0);
            CGEventKeyboardSetUnicodeString(event,count,chars);
            if (dictating) CGEventPost(kCGHIDEventTap,event);
            else CGEventPostToPid(target.focus.pid,event);
            CFRelease(event);
        }
        i+=count;
    }
}

static std::optional<CFRange> selection(id field) {
    id value=attribute(field,kAXSelectedTextRangeAttribute);
    CFRange range{};
    if (!value || CFGetTypeID((__bridge CFTypeRef)value)!=AXValueGetTypeID() ||
        !AXValueGetValue((__bridge AXValueRef)value,kAXValueTypeCFRange,&range) ||
        range.location<0 || range.length<0) return {};
    return range;
}

// Only read the inserted range. AX offsets and NSString lengths are UTF-16.
static bool containsText(id field,CFIndex offset,NSString *expected) {
    CFRange range=CFRangeMake(offset,expected.length);
    id parameter=CFBridgingRelease(AXValueCreate(kAXValueTypeCFRange,&range));
    CFTypeRef result=nullptr;
    if (!parameter || AXUIElementCopyParameterizedAttributeValue((__bridge AXUIElementRef)field,
            kAXStringForRangeParameterizedAttribute,(__bridge CFTypeRef)parameter,&result)!=kAXErrorSuccess)
        return false;
    return [expected isEqual:CFBridgingRelease(result)];
}

Verification TextTarget::type(const string& text) const {
    if (text.empty()) return {};
    NSString *value=validatedText(*this,text);
    auto before=selection(field);
    if (before && !sameField(current(frontmost())))
        throw CommandFailure("focus-changed","Focus changed before dictation. Select the text field again.");
    if (IsSecureEventInputEnabled()) throw CommandFailure("secure-input","Cannot dictate into secure input.");
    postText(*this,value,true);
    if (!before || before->location>LONG_MAX-CFIndex(value.length)) return {};
    return [target=*this,offset=before->location,value] {
        if (!target.sameField(current(frontmost())) || IsSecureEventInputEnabled() ||
            [attribute(target.field,kAXSubroleAttribute) isEqual:@"AXSecureTextField"]) return false;
        auto after=selection(target.field);
        return after && after->length==0 && after->location==offset+CFIndex(value.length) &&
               containsText(target.field,offset,value);
    };
}

void TextTarget::insert(const string& text) const {
    if (text.empty()) return;
    NSString *value=validatedText(*this,text);
    if (field && AXUIElementSetAttributeValue((__bridge AXUIElementRef)field,kAXSelectedTextAttribute,
                                               (__bridge CFTypeRef)value)==kAXErrorSuccess) return;
    postText(*this,value,false);
}

} // namespace hearsay
