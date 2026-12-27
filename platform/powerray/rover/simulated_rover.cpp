#include "platform/powerray/rover/simulated_rover.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <numbers>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "platform/powerray/messages/little_endian.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using mavlink::Id;

constexpr Time kStepPeriod = 50ms;
constexpr int kStepsPerHeartbeat = 20;
constexpr int kStepsPerStatus = 4;
constexpr int kStepsPerImu = 2;
constexpr float kImuSeconds = 0.1F;

/// The rover lies still first, so that the gyro can be calibrated.
constexpr float kStillSeconds = 3.0F;
constexpr float kStrongestCurrent = 3.0F;  // degrees per second

float Radians(float degrees) { return degrees * std::numbers::pi_v<float> / 180.0F; }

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
      link_(std::make_shared<Link>()) {}

void SimulatedRover::Start(Time now) {
    next_step_ = now;
    info_.Publish(SourceInfo{.simulated = true, .address = {}, .transport = "generated", .interface = {}});
    stream_.Publish({now, RoverConnected{.connection = 1, .simulated = true}});
    writer_.Publish(RoverWriter{.connection = 1, .link = link_});
    ReportMotors(now);
}

void SimulatedRover::Step(Time now) {
    if (now < next_step_) {
        return;
    }
    next_step_ += kStepPeriod;
    if (steps_ % kStepsPerHeartbeat == 0) {
        Send(Id::Heartbeat, {0, 0, 0, 0, 12, 3, 0, 3, 3}, now);
    }
    for (const Bytes& frame : link_->Take()) {
        Handle(frame, now);
    }
    if (steps_ % kStepsPerStatus == 0) {
        Bytes status(21);
        status[14] = light_percent_;
        Send(Id::PvStatus, status, now);
    }
    if (steps_ % kStepsPerImu == 0) {
        SendImu(now);
    }
    ++steps_;
}

void SimulatedRover::Handle(const Bytes& frame, Time now) {
    const auto id = static_cast<Id>(frame.at(5));
    const std::span<const std::uint8_t> payload = mavlink::PayloadOf(frame);
    if (id == Id::PvCommand) {
        locked_ = ReadLittleEndian<std::uint16_t>(payload, 0) == mavlink::kLockCommand;
        ReportMotors(now);
    } else if (id == Id::ManualControl) {
        turn_command_ = StickReport::FromPayload(payload, now).axes[1];
        Send(Id::ManualControl, Bytes(payload.begin(), payload.end()), now);
    } else if (id == Id::PvLightControl) {
        light_percent_ = payload[0];
    }
}

void SimulatedRover::Turning::Move(float command, float current) {
    const float delayed = commands.front();
    std::ranges::rotate(commands, commands.begin() + 1);
    commands.back() = command;
    rate += 0.35F * (current + 0.065F * delayed - rate);
    heading += rate * kImuSeconds;
}

void SimulatedRover::SendImu(Time now) {
    const float seconds = std::chrono::duration<float>(now).count();
    const float current = kStrongestCurrent * std::sin(std::max(seconds - kStillSeconds, 0.0F) / 5.0F);
    turning_.Move(locked_ ? 0.0F : turn_command_, current);

    const float heading = Radians(turning_.heading);
    Bytes payload;
    AppendLittleEndian(payload, static_cast<std::uint64_t>(now.count()));
    for (const float value : {
             0.0F,
             0.1F,
             -9.8F,  // acceleration
             0.01F,
             0.02F,
             0.035F + Radians(turning_.rate),  // gyro, with its error at rest
             0.25F * std::cos(heading),
             -0.25F * std::sin(heading),
             -0.35F,  // compass
             1000.0F,
             0.0F,
             0.0F,
             24.0F,  // pressure and temperature
         }) {
        AppendLittleEndian(payload, value);
    }
    AppendLittleEndian<std::uint16_t>(payload, 0x1ff);
    Send(Id::HighresImu, payload, now);
}

void SimulatedRover::Send(Id id, const Bytes& payload, Time now) {
    stream_.Publish({now, RoverBytes{mavlink::Encode(
                              {.sequence = sequence_++, .sender = mavlink::kBoard, .id = id, .payload = payload})}});
}

void SimulatedRover::ReportMotors(Time now) {
    const std::string_view text = locked_ ? "MANUAL CONTROL LOST" : "ARM BOOT";
    Bytes payload(51);
    payload[0] = locked_ ? 2 : 6;  // MAVLink's numbers for critical and for information
    std::ranges::copy(text, payload.begin() + 1);
    Send(Id::StatusText, payload, now);
}

}  // namespace xiaobots::powerray
