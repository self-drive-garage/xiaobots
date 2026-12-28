#include "platform/powerray/control/motor_lock.hpp"

#include <chrono>
#include <utility>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

// In the dives so far, the rover unlocked its motors or refused within half a second.
constexpr Time kLongestWait = 3s;

std::string Explain(const std::string& refusal) {
    if (refusal == "NOT INTO WATER") {
        return "The rover says that it is not in the water. Put it under water, then start again.";
    }
    if (refusal == "NOT ACTIVATED") {
        return "The rover says that it is not activated. Activate it with the maker's app first.";
    }
    return "The rover refused: " + refusal;
}

}  // namespace

std::optional<MotorLock::Failure> MotorLock::Update(const RoverState& rover, Time now) {
    const std::optional<Report<bool>>& unlocked = rover.board.motors_unlocked;
    if (unlocked && std::exchange(last_report_, unlocked->at) != unlocked->at) {
        // Until an unlock is answered, "locked" may be from before it.
        may_be_on_ = unlocked->value || pending() == MotorRequest::kUnlock;
    }
    if (!waiting_) {
        return std::nullopt;
    }
    if (waiting_->sent && unlocked && unlocked->at > *waiting_->sent && unlocked->value != waiting_->locked) {
        waiting_.reset();
        return std::nullopt;
    }
    std::string reason = WhyNot(*waiting_, rover, now);
    if (reason.empty()) {
        return std::nullopt;
    }
    const Waiting failed = *std::exchange(waiting_, std::nullopt);
    if (!failed.locked && failed.sent && !Refused(failed, rover)) {
        Request(true, rover.generation, now);
    }
    return Failure{.locked = failed.locked, .reason = std::move(reason)};
}

bool MotorLock::Refused(const Waiting& waiting, const RoverState& rover) {
    const std::optional<Report<std::string>>& refusal = rover.board.refusal;
    return waiting.sent && refusal && refusal->at > *waiting.sent;
}

std::string MotorLock::WhyNot(const Waiting& waiting, const RoverState& rover, Time now) {
    if (!waiting.locked) {
        if (rover.generation != waiting.generation || !Online(rover, now)) {
            return "The connection to the rover broke off. Start again when it is back.";
        }
        if (Refused(waiting, rover)) {
            return Explain(rover.board.refusal->value);
        }
    }
    if (now - waiting.sent.value_or(waiting.queued) < kLongestWait) {
        return "";
    }
    if (!waiting.locked) {
        return "The rover did not unlock its motors, and did not say why. Start again.";
    }
    return waiting.sent ? "The rover did not confirm that its motors are locked. Keep clear of the propellers."
                        : "The lock could not be sent. The motors may still be on: keep clear of the propellers.";
}

std::optional<bool> MotorLock::TakeRequest(Time now) {
    if (!waiting_ || waiting_->sent) {
        return std::nullopt;
    }
    waiting_->sent = now;
    may_be_on_ |= !waiting_->locked;
    return waiting_->locked;
}

MotorRequest MotorLock::pending() const {
    if (!waiting_) {
        return MotorRequest::kNone;
    }
    return waiting_->locked ? MotorRequest::kLock : MotorRequest::kUnlock;
}

}  // namespace xiaobots::powerray
