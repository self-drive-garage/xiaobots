#include "platform/powerray/control/heading_hold.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kStepPeriod = 10ms;
constexpr Time kLongestGap = 2s;
constexpr Time kLongestStruggle = 3s;

// The controller works in degrees and in thousandths of full stick travel.
constexpr float kPerDegree = 12.0F;
constexpr float kPerDegreePerSecond = 4.0F;
constexpr float kQuietError = 2.0F;
constexpr float kQuietRate = 3.0F;
constexpr float kGiveUpError = 30.0F;
constexpr int kSmallestTurn = 15;
constexpr int kHardTurn = 150;

/// How far to the right of the target the rover is, by the shorter way around.
float ErrorDeg(const HeadingEstimate& heading, const HeadingEstimate& target) {
    return std::remainder(heading.yaw_deg - target.yaw_deg, 360.0F);
}

const char* StatusOf(const HeadingHold& hold, const HeadingEstimate* heading, bool usable) {
    if (hold.gave_up()) {
        return "Gave up. Switch it off and on again";
    }
    if (!usable) {
        return heading != nullptr && !heading->valid ? "The rover is tilted too far" : "No heading from the rover";
    }
    return hold.turn() < 0 ? "Turning left" : hold.turn() > 0 ? "Turning right" : "On course";
}

}  // namespace

void HeadingHold::Update(const std::optional<HeadingEstimate>& heading, Time now, int limit_percent) {
    if (gave_up_) {
        return;
    }
    if (!heading) {
        const Time lost_since = lost_since_.value_or(now);
        const auto target = now - lost_since < kLongestGap ? target_ : std::nullopt;
        *this = {};
        lost_since_ = lost_since;
        target_ = target;
        return;
    }
    lost_since_.reset();
    if (!target_ || target_->epoch != heading->epoch) {
        *this = {};
        target_ = heading;
        error_ = 0.0F;
        return;
    }
    // Wait for a newer measurement: the first one may still contain the turn that the
    // operator was making.
    if (heading->at <= target_->at) {
        return;
    }
    const float error = ErrorDeg(*heading, *target_);
    const float distance = std::abs(error);
    error_ = error;

    const bool quiet = distance <= kQuietError && std::abs(heading->rate_deg_s) <= kQuietRate;
    const float command = quiet ? 0.0F : -kPerDegree * error - kPerDegreePerSecond * heading->rate_deg_s;
    const int limit = limit_percent * 10;
    int turn = static_cast<int>(std::clamp(std::round(command), static_cast<float>(-limit), static_cast<float>(limit)));
    if (std::abs(turn) < kSmallestTurn) {
        turn = 0;
    }
    turn_ = static_cast<std::int16_t>(turn);

    if (std::abs(turn) < limit) {
        at_limit_since_.reset();
    } else if (!at_limit_since_) {
        at_limit_since_ = now;
    }
    // A blocked rover needs a steady push that can stay below the limit, so also check that
    // pushing hard brings it at least a degree closer now and then.
    if (std::abs(turn) < kHardTurn) {
        best_error_.reset();
    } else if (!best_error_ || distance <= best_error_->second - 1.0F) {
        best_error_ = {now, distance};
    }
    if (distance >= kGiveUpError || (at_limit_since_ && now - *at_limit_since_ >= kLongestStruggle) ||
        (best_error_ && now - best_error_->first >= kLongestStruggle)) {
        turn_ = 0;
        gave_up_ = true;
    }
}

HeadingHoldPolicy::HeadingHoldPolicy(runtime::Setup& setup)
    : heading_(setup.ports, "heading"), helm_(setup.ports, "helm"), proposal_(setup.ports, "proposal") {}

void HeadingHoldPolicy::Step(Time now) {
    next_step_ = now + kStepPeriod;
    const auto helm = helm_.Get();
    const auto heading = heading_.Get();
    const bool usable = heading && heading->valid && now - heading->at < kProposalFresh;

    const std::uint64_t engagement = helm ? helm->engagement : 0;
    if (std::exchange(engagement_, engagement) != engagement) {
        hold_ = {};
    }
    if (engagement != 0) {
        hold_.Update(usable ? std::optional(*heading) : std::nullopt, now, helm->assist_limit_percent);
    }

    MotionProposal proposal{.at = heading ? heading->at : Time{},
                            .engagement = engagement,
                            .ready = usable,
                            .motion = {.right = hold_.turn()},
                            .error_deg = hold_.error_deg(),
                            .source = "heading_hold",
                            .status = StatusOf(hold_, heading.get(), usable)};
    if (proposal != published_) {
        published_ = proposal;
        proposal_.Publish(std::move(proposal));
    }
}

}  // namespace xiaobots::powerray
