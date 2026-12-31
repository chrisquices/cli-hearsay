#pragma once
#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#include "shared.hpp"

namespace hearsay {
id attribute(id element, CFStringRef key);
id application(int pid);
id focusedWindow(int pid);
Verification prepareVerification(const Action&,const Focus&);
}
