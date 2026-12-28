#include "platform/powerray/control/motor_lock.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <utility>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kRequestTimeout = 4s;
constexpr Time kUnlockWindow = 15s;  // for echoes to prove an unlock
constexpr Time kEchoesUntilProved = 2s;
constexpr Time kLongestEchoGap = 5s;  // the ROS 2 driver accepts the same

constexpr const char* kSubmergeFirst = "Submerge the rover, then choose Unlock motors.";
constexpr const char* kTryAgain = "Center the sticks and request Unlock again once submerged.";

/// When a report arrived. Nothing is older than a report that never came.
template <class T>
std::optional<Time> TimeOf(const std::optional<Report<T>>& report) {
    return report.transform([](const Report<T>& present) { return present.at; });
}

template <class... Cases>
struct Match : Cases... {
    using Cases::operator()...;
};

}  // namespace

void MotorLock::Update(const RoverState& rover, Time now, const OwnSticks& own) {
    if (generation_ != rover.generation || !Online(rover, now)) {
        *this = {};
        generation_ = rover.generation;
        return;
    }
    UpdateEchoes(rover, now, own);
    if (notice_ && (ProvedByEchoes() || TimeOf(rover.board.locked) > notice_->at)) {
        notice_.reset();
    }
    UpdateRequest(rover, now);
}

void MotorLock::UpdateEchoes(const RoverState& rover, Time now, const OwnSticks& own) {
    if (!sent_ || sent_->locked || !sent_->written) {
        return;
    }
    if (rover.stop_events != sent_->stop_events || TimeOf(rover.board.locked) > sent_->at) {
        sent_->echoes = NoProof{};
        return;
    }
    const std::optional<StickReport>& echo = rover.board.stick_echo;
    if (const auto* proved = std::get_if<Proved>(&sent_->echoes)) {
        if (own.session != proved->session || !echo || now - echo->at >= kLongestEchoGap) {
            sent_->echoes = NoProof{};
        }
        return;
    }
    const auto* waiting = std::get_if<Waiting>(&sent_->echoes);
    if (waiting == nullptr) {
        return;
    }
    if (now - sent_->at >= kUnlockWindow || (waiting->session && waiting->session != own.session)) {
        sent_->echoes = NoProof{};
        return;
    }
    if (!own.session) {
        return;
    }
    sent_->echoes = Waiting{own.session};
    if (!own.centered || !rover.board.echo_centered_since || !echo || !echo->centered()) {
        return;
    }
    // Our centered sticks and centered echoes, at the same time and after the unlock.
    const Time start = std::max({*sent_->written, own.centered->first, *rover.board.echo_centered_since});
    const Time end = std::min(own.centered->last, echo->at);
    if (now - end <= kStickFresh && end - start >= kEchoesUntilProved) {
        sent_->echoes = Proved{*own.session};
    }
}

void MotorLock::UpdateRequest(const RoverState& rover, Time now) {
    if (!request_) {
        return;
    }
    const BoardReports& board = rover.board;
    if (request_->sent) {
        const Time sent = *request_->sent;
        const std::optional<Time> report = TimeOf(board.locked);
        const bool unlock_after_rejection = report > TimeOf(board.rejection) && board.locked && !board.locked->value;
        if (!request_->locked && TimeOf(board.rejection) > sent && !unlock_after_rejection) {
            EndRequest(now, Rejected{board.rejection->value});
            return;
        }
        const bool confirmed = report > sent && board.locked->value == request_->locked;
        if (confirmed || (!request_->locked && ProvedByEchoes())) {
            request_.reset();
            return;
        }
        if (!request_->locked && sent_ && sent_->stop_events != rover.stop_events) {
            EndRequest(now, Interrupted{});
            return;
        }
    }
    if (now - request_->sent.value_or(request_->queued) >= kRequestTimeout) {
        EndRequest(now, TimedOut{.locked = request_->locked, .sent = request_->sent.has_value()});
    }
}

void MotorLock::EndRequest(Time now, decltype(Notice::what) why) {
    notice_ = {now, std::move(why)};
    request_.reset();
}

bool MotorLock::ProvedByEchoes() const { return sent_ && std::holds_alternative<Proved>(sent_->echoes); }

void MotorLock::Request(bool locked, Time now) {
    request_ = {.locked = locked, .queued = now, .sent = std::nullopt};
    notice_.reset();
    if (sent_) {
        sent_->echoes = NoProof{};
    }
}

std::optional<bool> MotorLock::TakeRequest(const RoverState& rover, Time now, const OwnSticks& own) {
    Update(rover, now, own);
    if (!request_ || request_->sent) {
        return std::nullopt;
    }
    request_->sent = now;
    sent_ = {
        .locked = request_->locked, .at = now, .stop_events = rover.stop_events, .written = std::nullopt, .echoes = {}};
    if (!request_->locked) {
        sent_->echoes = Waiting{own.session};
    }
    return request_->locked;
}

void MotorLock::Written(Time now) {
    if (sent_) {
        sent_->written = now;
    }
}

std::optional<bool> MotorLock::ReportedLock(const RoverState& rover, bool online) const {
    const BoardReports& board = rover.board;
    if (!online || !board.locked || (sent_ && board.locked->at <= sent_->at)) {
        return std::nullopt;
    }
    if (board.locked->value) {
        return true;
    }
    // An unlock report counts only while nothing newer speaks against it.
    const Time report = board.locked->at;
    const bool dry_since = board.in_water && !board.in_water->value && board.in_water->at >= report;
    const bool contradicted = board.motor_stop >= report || TimeOf(board.rejection) >= report || dry_since;
    return contradicted ? std::nullopt : std::optional(false);
}

MotorView MotorLock::View(const RoverState& rover, Time now) const {
    const bool online = Online(rover, now);
    MotorView view;
    view.locked = ReportedLock(rover, online);
    view.motion_permitted = online && !request_ && (view.locked == false || ProvedByEchoes());
    view.pending = request_.has_value();
    view.can_lock = online && (!request_ || !request_->locked);
    // The handset can lock the motors without any report, so an unlock may always be asked
    // for again.
    view.can_unlock = online && !request_;
    if (rover.connected) {
        view.in_water = rover.board.in_water;
    }
    Describe(rover, now, online, view);
    return view;
}

void MotorLock::Describe(const RoverState& rover, Time now, bool online, MotorView& view) const {
    const auto say = [&view](std::string label, std::string note, std::string hint) {
        view.label = std::move(label);
        view.note = std::move(note);
        view.waiting_hint = std::move(hint);
    };
    const BoardReports& board = rover.board;
    if (!rover.connected) {
        say("Offline", "Connect the Mac to the PowerRay station Wi-Fi.", "Waiting for the rover connection.");
    } else if (!online) {
        say("Waiting for rover", "Controls need a fresh rover heartbeat and telemetry.",
            "Waiting for fresh rover telemetry.");
    } else if (request_) {
        say(std::format("{} {}", request_->locked ? "Lock" : "Unlock", request_->sent ? "sent" : "queued"),
            request_->locked ? "Waiting for a rover lock report."
                             : "Checking the rover reply and centered stick echoes.",
            "Keep the sticks centered while waiting for the rover.");
    } else if (ProvedByEchoes()) {
        say("Steering ready", "Normal unlock sent; rover stick echoes continued. Motor state unverified.", "");
    } else if (notice_) {
        std::visit(
            Match{
                [&](const Rejected& rejected) {
                    say("Unlock rejected", std::format("Rover reported {}.", rejected.reason),
                        rejected.reason == "NOT ACTIVATED" ? "Rover activation is required." : kTryAgain);
                },
                [&](const Interrupted&) {
                    say("Unlock interrupted", "The rover reported a stop after the unlock request.", kTryAgain);
                },
                [&](const TimedOut& timed_out) {
                    const char* action = timed_out.locked ? "Lock" : "Unlock";
                    say(std::format("{} unconfirmed", action),
                        std::format("{} · {}.", action,
                                    timed_out.sent ? "no confirming motor report" : "request expired before sending"),
                        timed_out.locked ? kSubmergeFirst : kTryAgain);
                },
            },
            notice_->what);
    } else if (view.locked) {
        const auto age = std::chrono::duration_cast<std::chrono::seconds>(now - board.locked->at);
        say(*view.locked ? "Locked" : "Unlocked", std::format("Reported by the rover {} s ago.", age.count()),
            *view.locked ? kSubmergeFirst : "");
    } else if (board.in_water && !board.in_water->value && (!sent_ || board.in_water->at >= sent_->at)) {
        say("Dry reported", "After re-entry, enable laptop controls and request Unlock.", kTryAgain);
    } else if (sent_ && !sent_->locked) {
        say("Unlock unconfirmed", "To resume, enable laptop controls and request Unlock again.", kTryAgain);
    } else {
        say("No motor report", "Enable laptop controls, then request Unlock once submerged.", kSubmergeFirst);
    }
}

}  // namespace xiaobots::powerray
