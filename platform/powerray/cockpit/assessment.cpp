#include "platform/powerray/cockpit/assessment.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <optional>
#include <utility>

#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kPictureIsLive = 1s;
constexpr Time kWarningIsNew = 6s;
constexpr float kOnItsSide = 45.0F;  // degrees
constexpr int kLowBattery = 30;      // percent
constexpr int kEmptyBattery = 15;

/// The rover's own warnings that something else on the screen explains better.
constexpr std::array<std::string_view, 4> kExplained = {"MANUAL CONTROL LOST", "NOT INTO WATER", "OUT OF WATER",
                                                        "NOT ACTIVATED"};

std::string Capitalized(std::string_view name) {
    std::string text(name);
    text.front() = static_cast<char>(text.front() - 'a' + 'A');
    return text;
}

Level LevelOfBattery(int percent) {
    return percent <= kEmptyBattery ? Level::kDanger : percent <= kLowBattery ? Level::kCaution : Level::kGood;
}

std::string WhatTheRoverSays(const std::string& warning) {
    return warning == "IMPACT DETECTED" ? "The rover has hit something." : "The rover says: " + warning;
}

// ---- Before a dive ----------------------------------------------------------------------

Check CheckRover(const View& view) {
    const RoverState& rover = *view.rover;
    if (Online(rover, view.now)) {
        return {Level::kGood, "Rover", "Connected", ""};
    }
    return {Level::kCaution, "Rover", rover.connected ? "No reports yet" : "Not connected",
            "Switch on the rover and its base station, and join the Wi-Fi of the base station."};
}

Check CheckController(const ControllerView& controller) {
    // Something may be pushing them, for example in a bag.
    return controller.counts ? Check{Level::kGood, "Controller", "Connected", ""}
                             : Check{Level::kCaution, "Controller", "Let go of its sticks", ""};
}

Check CheckCamera(const View& view) {
    if (PictureIsLive(view)) {
        return {Level::kGood, "Camera", "Live", ""};
    }
    return {Level::kCaution, "Camera", view.picture ? "The picture has stopped" : "No picture yet", ""};
}

Check CheckBattery(const View& view) {
    const std::optional<Battery> battery = Current(view.rover->board.battery, view.now);
    if (!battery || !battery->percent) {
        return {Level::kNeutral, "Battery", "Not known yet", ""};
    }
    return {LevelOfBattery(*battery->percent), "Battery", std::format("{}%", *battery->percent), ""};
}

Check CheckWater(const View& view) {
    const std::optional<Report<bool>>& in_water = view.rover->board.in_water;
    if (!in_water) {
        return {Level::kNeutral, "Water", "Not known yet", ""};
    }
    if (in_water->value) {
        return {Level::kGood, "Water", "In the water", ""};
    }
    return {Level::kCaution, "Water", "Out of the water", "The rover starts its motors only under water."};
}

Check CheckDisk(std::uint64_t free_bytes) {
    return {LowSpace(free_bytes) ? Level::kCaution : Level::kGood, "Disk", "Room for " + RoomFor(free_bytes), ""};
}

}  // namespace

bool PictureIsLive(const View& view) { return view.picture && view.now - view.picture->at < kPictureIsLive; }

// ---- The situation -----------------------------------------------------------------------

Situation SituationOf(const View& view) {
    const HelmState& helm = *view.helm;
    const std::optional<Report<bool>>& unlocked = view.rover->board.motors_unlocked;
    if (helm.motor_request == MotorRequest::kLock) {
        return Situation::kEnding;
    }
    if (!Online(*view.rover, view.now) || !unlocked) {
        return Situation::kNotConnected;
    }
    if (!unlocked->value) {
        return helm.motor_request == MotorRequest::kUnlock ? Situation::kStarting : Situation::kMotorsOff;
    }
    if (!helm.steering) {
        return Situation::kMotorsOn;
    }
    return helm.paused.empty() ? Situation::kDriving : Situation::kPaused;
}

bool MotorsMayBeOn(const View& view) {
    const Situation situation = SituationOf(view);
    return situation == Situation::kNotConnected ? view.helm->motors_may_be_on : situation != Situation::kMotorsOff;
}

std::string_view Name(Situation situation) {
    switch (situation) {
        case Situation::kMotorsOff:
            return "Motors off";
        case Situation::kStarting:
            return "Starting";
        case Situation::kDriving:
            return "Driving";
        case Situation::kPaused:
            return "Paused";
        case Situation::kMotorsOn:
            return "Motors on";
        case Situation::kEnding:
            return "Ending";
        case Situation::kNotConnected:
            break;
    }
    return "Not connected";
}

Level LevelOf(Situation situation) {
    switch (situation) {
        case Situation::kDriving:
            return Level::kGood;
        case Situation::kPaused:
        case Situation::kMotorsOn:
            return Level::kCaution;
        case Situation::kNotConnected:
        case Situation::kMotorsOff:
        case Situation::kStarting:
        case Situation::kEnding:
            break;
    }
    return Level::kNeutral;
}

// ---- Alerts --------------------------------------------------------------------------------

bool Steady::Update(bool present, Time now) {
    if (!present) {
        since_.reset();
    } else if (!since_) {
        since_ = now;
    }
    if (since_ && now - *since_ >= before_) {
        counted_ = now;
    }
    return counted_ && now - *counted_ <= after_;
}

std::vector<Alert> Alerts::Update(const View& view, bool pushed_in_vain) {
    const HelmState& helm = *view.helm;
    const BoardReports& board = view.rover->board;
    const Situation situation = SituationOf(view);
    std::vector<Alert> alerts;
    const auto add = [&](Level level, std::string text) { alerts.push_back({level, std::move(text)}); };

    if (!helm.problem.empty()) {
        add(Level::kDanger, helm.problem);
    }
    const bool steering = situation == Situation::kDriving || situation == Situation::kPaused;
    if (not_heard_.Update(steering && board.sticks_lost && board.sticks_lost->value, view.now)) {
        add(Level::kDanger, "The rover does not hear the laptop. Check the cable, and get closer to the base station.");
    }
    const std::optional<Attitude> attitude = Current(board.attitude, view.now);
    const bool tipped = attitude && Degrees(std::abs(attitude->roll_rad)) > kOnItsSide;
    if (on_its_side_.Update(steering && tipped, view.now)) {
        // Rise and Dive push it sideways then, and more of the same makes it worse.
        add(Level::kCaution, "The rover is on its side. Let go of the controls until it is upright.");
    }
    if (steering && view.controller.lost) {
        add(Level::kCaution, "The controller has gone away. Press its PS button, or use the keys.");
    }
    const std::optional<Battery> battery = Current(board.battery, view.now);
    if (const int percent = battery ? battery->percent.value_or(100) : 100; percent <= kLowBattery) {
        add(LevelOfBattery(percent), std::format("The battery is at {}%. {}", percent,
                                                 percent <= kEmptyBattery ? "Bring the rover up now." : "Head back."));
    }
    if (situation == Situation::kPaused) {
        add(Level::kCaution, std::format("Paused: {}.", helm.paused));
    }
    if (situation == Situation::kMotorsOn && !view.replay) {
        add(Level::kCaution, "The motors are on, but the laptop does not steer. Click Take over, or End dive.");
    }
    if (helm.gear.ignored) {
        const std::optional<SpeedGear> reported = Current(board.speed_gear, view.now);
        add(Level::kCaution,
            std::format("The rover does not take the gear {}. It {}.", Capitalized(Name(helm.gear.chosen)),
                        reported ? "stays in " + Capitalized(Name(*reported)) : "does not say why"));
    }
    if (const RecorderState* recorder = view.recorder.get()) {
        if (!recorder->error.empty()) {
            add(Level::kCaution, recorder->error);
        } else if (recorder->active && recorder->free_bytes && LowSpace(*recorder->free_bytes)) {
            add(Level::kCaution, std::format("The disk has room for only {}.", RoomFor(*recorder->free_bytes)));
        }
    }
    if (view.journal && !view.journal->error.empty()) {
        add(Level::kCaution, view.journal->error);
    }
    if (const auto& warning = board.warning;
        warning && view.now - warning->at < kWarningIsNew && !std::ranges::contains(kExplained, warning->value)) {
        add(Level::kCaution, WhatTheRoverSays(warning->value));
    }
    if (pushed_in_vain && situation == Situation::kMotorsOff) {
        add(Level::kNeutral, "The motors are off. Start the dive first.");
    }
    std::ranges::stable_sort(alerts, std::ranges::greater(), &Alert::level);
    return alerts;
}

// ---- Before a dive ----------------------------------------------------------------------

std::vector<Check> ChecksBeforeDive(const View& view) {
    std::vector<Check> checks = {CheckRover(view), CheckCamera(view)};
    if (Online(*view.rover, view.now)) {
        checks.push_back(CheckBattery(view));
        checks.push_back(CheckWater(view));
    }
    if (view.recorder && view.recorder->free_bytes) {
        checks.push_back(CheckDisk(*view.recorder->free_bytes));
    }
    if (view.controller.connected) {
        checks.push_back(CheckController(view.controller));
    }
    return checks;
}

}  // namespace xiaobots::powerray
