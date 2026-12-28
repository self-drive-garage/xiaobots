#pragma once

#include <cstdint>
#include <string>

namespace xiaobots::system {

/// Keeps the computer and its display awake for as long as this object lives, even if nobody
/// touches them. Closing the lid of a laptop still puts it to sleep.
///
/// On macOS, this also keeps the system from slowing down a program whose window is covered.
/// On Linux it does nothing yet.
class StayAwake {
public:
    /// `reason` is what `pmset -g assertions` shows.
    explicit StayAwake(const std::string& reason);
    ~StayAwake();
    StayAwake(const StayAwake&) = delete;
    StayAwake& operator=(const StayAwake&) = delete;

private:
    [[maybe_unused]] std::uint32_t assertion_ = 0;  // Only macOS has one.
};

}  // namespace xiaobots::system
