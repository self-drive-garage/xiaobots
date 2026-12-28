#include "platform/powerray/rover/simulated_rover.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <mutex>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "platform/powerray/messages/little_endian.hpp"
#include "platform/powerray/rover/mavlink.hpp"
#include "robotics/runtime/settings.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using mavlink::Id;
namespace board = mavlink::board;

constexpr Time kStepPeriod = 50ms;
constexpr float kStepSeconds = 0.05F;

// How often the real board sends its messages, in steps.
constexpr int kStepsPerHeartbeat = 6;
constexpr int kStepsPerStatus = 4;
constexpr int kStepsPerImu = 2;
constexpr int kStepsPerPower = 20;

/// The real board centers the sticks by itself when nothing comes for this long.
constexpr Time kSticksTimeout = 600ms;
constexpr std::uint8_t kCritical = 2;
constexpr std::uint8_t kInformation = 6;

/// What the maker gives for the three gears. The movements below fit what the real rover did
/// in its low gear.
constexpr std::array kKnots = {1.0F, 2.0F, 4.0F};
constexpr float kStrongestCurrent = 3.0F;  // degrees per second
constexpr float kFloatsUp = 0.15F;         // meters per second
constexpr float kSeabed = 10.0F;           // meters
constexpr float kGravity = 9.81F;

float Radians(float degrees) { return degrees * std::numbers::pi_v<float> / 180.0F; }

/// From 0 to 1, for full travel.
float Travel(int stick) { return static_cast<float>(stick) / 1000.0F; }

MotorReadout Motor(int command) {
    const float travel = std::min(std::abs(Travel(command)), 1.0F);
    return {.rpm = static_cast<std::uint16_t>(18'000.0F * travel), .amps_candidate = std::round(6.0F * travel)};
}

}  // namespace

/// Takes what the helm sends, from the helm's own lane.
class SimulatedRover::Link final : public RoverLink {
public:
    void Write(std::span<const std::uint8_t> bytes) override {
        const std::scoped_lock lock(mutex_);
        frames_.emplace_back(bytes.begin(), bytes.end());
    }
    void Close() override {}

    std::vector<Bytes> Take() {
        const std::scoped_lock lock(mutex_);
        return std::exchange(frames_, {});
    }

private:
    std::mutex mutex_;
    std::vector<Bytes> frames_;
};

SimulatedRover::SimulatedRover(runtime::Setup& setup)
    : stream_(setup.ports, "stream"),
      writer_(setup.ports, "writer", runtime::Readers::OnlyOne),
      info_(setup.ports, "info"),
      in_water_(setup.settings.Get<bool>("in_water", true)),
      link_(std::make_shared<Link>()) {}

void SimulatedRover::Start(Time now) {
    next_step_ = now;
    info_.Publish(SourceInfo{.simulated = true, .address = {}, .transport = "generated", .interface = {}});
    stream_.Publish({now, RoverConnected{.connection = 1, .simulated = true}});
    writer_.Publish(RoverWriter{.connection = 1, .link = link_});
}

void SimulatedRover::Step(Time now) {
    if (now < next_step_) {
        return;
    }
    next_step_ += kStepPeriod;
    for (const Bytes& frame : link_->Take()) {
        Handle(frame, now);
    }
    NoticeLostSticks(now);
    const float seconds = std::chrono::duration<float>(now).count();
    movement_.Step(Command(), kKnots[static_cast<std::size_t>(gear_)], kStrongestCurrent * std::sin(seconds / 5.0F));
    SendReports(now);
    ++steps_;
}

void SimulatedRover::Handle(const Bytes& frame, Time now) {
    const std::span<const std::uint8_t> payload = mavlink::PayloadOf(frame);
    switch (static_cast<Id>(frame.at(5))) {
        case Id::PvCommand: {
            const bool unlock = ReadLittleEndian<std::uint16_t>(payload, 0) == mavlink::kUnlockCommand;
            unlocked_ = unlock && in_water_;
            if (unlock && !in_water_) {
                Send(board::Text(kCritical, "NOT INTO WATER"), now);
            }
            break;
        }
        case Id::ManualControl:
            if (std::exchange(sticks_lost_, false)) {
                const auto lost = std::chrono::duration_cast<std::chrono::milliseconds>(now - *last_sticks_);
                Send(board::Text(kInformation, std::format("MANUAL CONTROL REGAINED after {}ms", lost.count())), now);
            }
            sticks_ = mavlink::ReadSticks(payload);
            last_sticks_ = now;
            break;
        case Id::SetMode:
            if (const auto gear = ReadLittleEndian<std::uint32_t>(payload, 0); gear < kSpeedGears.size()) {
                gear_ = kSpeedGears[gear];
            }
            break;
        case Id::PvLightControl:
            light_percent_ = payload[0];
            break;
        default:
            break;
    }
}

void SimulatedRover::NoticeLostSticks(Time now) {
    if (last_sticks_ && !sticks_lost_ && now - *last_sticks_ > kSticksTimeout) {
        sticks_lost_ = true;
        sticks_ = {};
        const auto at = std::chrono::duration_cast<std::chrono::milliseconds>(now);
        Send(board::Text(kCritical, std::format("MANUAL CONTROL LOST (at t={}ms)", at.count())), now);
    }
}

void SimulatedRover::Movement::Step(const Motion& command, float knots, float current) {
    const Motion now = commands.front();
    std::ranges::rotate(commands, commands.begin() + 1);
    commands.back() = command;

    turn_rate += 0.19F * (current + 40.0F * knots * Travel(now.right) - turn_rate);
    heading = std::remainder(heading + turn_rate * kStepSeconds, 360.0F);
    // It dives with its nose down, and floats up by itself.
    pitch += 0.1F * (40.0F * Travel(now.up) - pitch);
    const float rising = kFloatsUp + 0.3F * knots * Travel(now.up);
    depth = std::clamp(depth - rising * kStepSeconds, 0.0F, kSeabed);
}

// ---- Reports ---------------------------------------------------------------------------

void SimulatedRover::SendReports(Time now) {
    Send(board::DepthReport(movement_.depth, in_water_), now);
    if (steps_ % kStepsPerHeartbeat == 0) {
        Send(board::Heartbeat(gear_), now);
    }
    if (steps_ % kStepsPerStatus == 0) {
        Send(board::Status(unlocked_, light_percent_), now);
        SendAttitude(now);
        const float air_kpa = 101.3F;
        const float kpa_per_meter = 10.06F;
        Send(board::PressureReport(air_kpa + kpa_per_meter * movement_.depth, static_cast<std::uint64_t>(now.count())),
             now);
        if (last_sticks_ && !sticks_lost_) {
            Send(board::StickEcho(sticks_), now);
        }
    }
    if (steps_ % kStepsPerImu == 0) {
        SendImu(now);
    }
    if (steps_ % kStepsPerPower == 0) {
        SendPower(now);
    }
}

void SimulatedRover::SendAttitude(Time now) {
    const Attitude attitude{.pitch_rad = Radians(movement_.pitch),
                            .yaw_rad = Radians(movement_.heading),
                            .yaw_rate_rad_s = Radians(movement_.turn_rate)};
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    Send(board::AttitudeReport(attitude, static_cast<std::uint32_t>(milliseconds)), now);
}

void SimulatedRover::SendImu(Time now) {
    constexpr std::uint16_t kAllFields = 0x1ff;
    const float pitch = Radians(movement_.pitch);
    const float heading = Radians(movement_.heading);
    Send(board::Imu({.source_us = static_cast<std::uint64_t>(now.count()),
                     .fields_updated = kAllFields,
                     .acceleration = {kGravity * std::sin(pitch), 0.0F, -kGravity * std::cos(pitch)},
                     .angular_velocity = {0.0F, 0.0F, Radians(movement_.turn_rate)},
                     .magnetic_field = {0.25F * std::cos(heading), -0.25F * std::sin(heading), -0.35F}}),
         now);
}

void SimulatedRover::SendPower(Time now) {
    const Motion command = Command();
    const std::array motors = {Motor(command.forward + command.right), Motor(command.forward - command.right),
                               Motor(command.up)};
    float amps = 0.5F;
    for (std::uint8_t index = 0; index < motors.size(); ++index) {
        Send(board::MotorStatus(index, motors[index]), now);
        amps += *motors[index].amps_candidate;
    }
    // The real battery went from 97 to 88 percent in 14 minutes of diving.
    const auto minutes = std::chrono::duration<double, std::ratio<60>>(now).count();
    const double percent = std::max(97.0 - 0.65 * minutes, 0.0);
    Send(board::BatteryStatus(
             {.volts = 16.2 + 0.05 * (percent - 88.0), .amps = amps, .percent = static_cast<int>(percent)}),
         now);
}

void SimulatedRover::Send(const board::Message& message, Time now) {
    stream_.Publish(
        {now,
         RoverBytes{mavlink::Encode(
             {.sequence = sequence_++, .sender = mavlink::kBoard, .id = message.id, .payload = message.payload})}});
}

}  // namespace xiaobots::powerray
