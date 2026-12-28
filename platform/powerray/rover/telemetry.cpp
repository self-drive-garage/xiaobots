#include "platform/powerray/rover/telemetry.hpp"

#include <chrono>
#include <cstddef>
#include <string>
#include <utility>
#include <variant>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr std::size_t kStreamCapacity = 4096;
constexpr Time kStaleCheckPeriod = 100ms;

}  // namespace

Telemetry::Telemetry(runtime::Setup& setup)
    : stream_(setup.ports, "stream", kStreamCapacity),
      state_(setup.ports, "state"),
      attitude_(setup.ports, "attitude"),
      imu_(setup.ports, "imu"),
      records_(setup.ports, "records"),
      events_(setup.ports, "events") {}

void Telemetry::Step(Time now) {
    while (const auto message = stream_.Pop()) {
        std::visit([&](const auto& what) { Handle(what, message->at); }, message->what);
    }
    ExpireStale(now);
    next_check_ = now + kStaleCheckPeriod;
}

std::optional<Time> Telemetry::NextWake() const {
    return decoder_.state().board.heartbeat ? std::optional(next_check_) : std::nullopt;
}

void Telemetry::Handle(const RoverConnected& connected, Time at) {
    decoder_.Connected(connected.connection, connected.simulated);
    PublishState();
    events_.Publish({at, TelemetryConnected{.connection = connected.connection,
                                            .generation = decoder_.state().generation,
                                            .simulated = connected.simulated}});
}

void Telemetry::Handle(const RoverLost& lost, Time at) {
    // Report the first failure and every lost connection, but not each failed retry.
    if (decoder_.state().connected || !std::exchange(error_reported_, true)) {
        events_.Publish({at, TelemetryConnectionError{.connection = decoder_.state().connection,
                                                      .generation = decoder_.state().generation,
                                                      .error = lost.reason}});
    }
    decoder_.Lost(lost.reason);
    PublishState();
}

void Telemetry::Handle(const RoverBytes& received, Time at) {
    ExpireStale(at);
    // The board repeats its state all the time. Only a change is an event.
    const auto value = [](const auto& report) { return report.value; };
    auto unlocked = decoder_.state().board.motors_unlocked.transform(value);
    auto gear = decoder_.state().board.speed_gear.transform(value);
    TelemetryRecord record = decoder_.Decode(received.bytes, at);
    // The state goes first: steering must never wait for the recording.
    PublishState();
    for (const AttitudeSample& sample : decoder_.TakeAttitude()) {
        attitude_.Publish(sample);
    }
    for (const ImuSample& sample : decoder_.TakeImu()) {
        imu_.Publish(sample);
    }
    for (const TelemetrySample& sample : record.samples) {
        if (sample.type == "STATUSTEXT" && sample.row["sysid"] == mavlink::kBoard.system &&
            sample.row["compid"] == mavlink::kBoard.component) {
            events_.Publish({at, BoardStatus{.connection = record.connection,
                                             .generation = record.generation,
                                             .text = sample.row["text"],
                                             .severity = sample.row["severity"]}});
        }
        if (sample.motors_unlocked && std::exchange(unlocked, sample.motors_unlocked) != sample.motors_unlocked) {
            events_.Publish({at, BoardMotorStatus{.generation = record.generation, .locked = !*unlocked}});
        }
        if (sample.speed_gear && std::exchange(gear, sample.speed_gear) != sample.speed_gear) {
            events_.Publish({at, BoardSpeedGear{.generation = record.generation, .gear = std::string(Name(*gear))}});
        }
    }
    records_.Publish(std::move(record));
}

void Telemetry::ExpireStale(Time now) {
    if (decoder_.ExpireStale(now)) {
        PublishState();
        events_.Publish({now, TelemetryStale{.connection = decoder_.state().connection,
                                             .generation = decoder_.state().generation}});
    }
}

}  // namespace xiaobots::powerray
