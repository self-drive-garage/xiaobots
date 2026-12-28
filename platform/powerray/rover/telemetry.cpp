#include "platform/powerray/rover/telemetry.hpp"

#include <chrono>
#include <cstddef>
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
    TelemetryRecord record = decoder_.Decode(received.bytes, at);
    // The state goes first: steering must never wait for the recording.
    PublishState();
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
        if (sample.motors_locked) {
            events_.Publish({at, BoardMotorStatus{.generation = record.generation, .locked = *sample.motors_locked}});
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
