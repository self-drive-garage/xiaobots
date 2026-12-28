#pragma once

#include <cstdint>
#include <optional>

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Follows the heading that the rover's own board works out.
///
/// On six dives it did not drift at rest, and it turned as fast as the gyro said. What is
/// left to do here is to notice when it cannot be used, and when older values no longer
/// belong to the same zero.
class HeadingTracker {
public:
    HeadingEstimate Observe(const AttitudeSample& sample);

private:
    std::optional<AttitudeSample> last_;
    std::uint64_t epoch_ = 0;
};

/// Publishes a heading for every attitude that the rover reports.
class Heading final : public runtime::Component {
public:
    explicit Heading(runtime::Setup& setup);

    void Step(Time now) override;
    void Stop(Time now) override { Step(now); }

private:
    runtime::Queue<AttitudeSample> attitude_;
    runtime::Output<HeadingEstimate> estimate_;

    HeadingTracker tracker_;
};

}  // namespace xiaobots::powerray
