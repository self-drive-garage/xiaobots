#include "robotics/system/stay_awake.hpp"

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#endif

namespace xiaobots::system {

#if defined(__APPLE__)

StayAwake::StayAwake(const std::string& reason) {
    const CFStringRef text = CFStringCreateWithCString(kCFAllocatorDefault, reason.c_str(), kCFStringEncodingUTF8);
    if (text == nullptr) {
        return;
    }
    // If macOS says no, the computer sleeps as usual. Everything else still works.
    IOPMAssertionCreateWithName(kIOPMAssertPreventUserIdleDisplaySleep, kIOPMAssertionLevelOn, text, &assertion_);
    CFRelease(text);
}

StayAwake::~StayAwake() {
    if (assertion_ != kIOPMNullAssertionID) {
        IOPMAssertionRelease(assertion_);
    }
}

#else

StayAwake::StayAwake(const std::string&) {}
StayAwake::~StayAwake() = default;

#endif

}  // namespace xiaobots::system
