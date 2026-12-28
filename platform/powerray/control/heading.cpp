#include "platform/powerray/control/heading.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>

namespace xiaobots::powerray {
namespace {

constexpr std::size_t kAttitudeCapacity = 256;

// Close to standing on its nose, the heading jumps although the rover hardly moves. On its
// side, the propellers that should turn the rover push it up or down instead.
constexpr float kSteepestPitchDeg = 60.0F;
constexpr float kSteepestRollDeg = 45.0F;

float Degrees(float radians) { return radians * static_cast<float>(180.0 / std::numbers::pi); }

}  // namespace

HeadingEstimate HeadingTracker::Observe(const AttitudeSample& sample) {
    // When its clock starts again, the board has too, and it may have another zero now.
    if (!last_ || last_->generation != sample.generation || sample.source_ms < last_->source_ms) {
        ++epoch_;
    }
    last_ = sample;
    const Attitude& attitude = sample.attitude;
    return {.at = sample.at,
            .valid = std::abs(Degrees(attitude.pitch_rad)) <= kSteepestPitchDeg &&
                     std::abs(Degrees(attitude.roll_rad)) <= kSteepestRollDeg,
            .epoch = epoch_,
            .yaw_deg = Degrees(attitude.yaw_rad),
            .rate_deg_s = Degrees(attitude.yaw_rate_rad_s)};
}

Heading::Heading(runtime::Setup& setup)
    : attitude_(setup.ports, "attitude", kAttitudeCapacity), estimate_(setup.ports, "estimate") {}

void Heading::Step(Time) {
    while (const auto sample = attitude_.Pop()) {
        estimate_.Publish(tracker_.Observe(*sample));
    }
}

}  // namespace xiaobots::powerray
