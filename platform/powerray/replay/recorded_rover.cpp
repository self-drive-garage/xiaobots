#include "platform/powerray/replay/recorded_rover.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {

RecordedRover::RecordedRover(runtime::Setup& setup)
    : stream_(setup.ports, "stream"),
      info_(setup.ports, "info"),
      folder_(system::UserPath(setup.settings.Require<std::string>("recording"))) {}

void RecordedRover::Start(Time) {
    dive_.emplace(folder_);
    info_.Publish({.simulated = dive_->simulated(), .address = "recording", .transport = "recording", .interface = {}});
    index_.emplace(dive_->FileFor("wire_clock"));
    bytes_.open(dive_->FileFor("wire"), std::ios::binary);
    RowReader events(dive_->FileFor("control_events"));
    while (const auto event = events.Next()) {
        const Time at = dive_->ReplayTime(event->at("host_us"));
        if (event->at("event") == "telemetry_connection_error" && at > Time::zero()) {
            losses_.push_back({at, event->at("error")});
        }
    }
    ReadNextChunk();
}

std::optional<Time> RecordedRover::NextWake() const {
    if (next_ && !losses_.empty()) {
        return std::min(next_->at, losses_.front().at);
    }
    return next_ ? std::optional(next_->at) : losses_.empty() ? std::nullopt : std::optional(losses_.front().at);
}

void RecordedRover::Step(Time now) {
    while (const auto due = NextWake()) {
        if (*due > now) {
            break;
        }
        if (!losses_.empty() && losses_.front().at == *due) {
            stream_.Publish({*due, RoverLost{losses_.front().reason}});
            losses_.pop_front();
        } else {
            Play(*next_);
            ReadNextChunk();
        }
    }
}

void RecordedRover::ReadNextChunk() {
    next_.reset();
    if (const auto row = index_->Next()) {
        next_ = {.at = dive_->ReplayTime(row->at("host_us")),
                 .connection = row->at("connection"),
                 .length = row->at("length")};
    }
}

void RecordedRover::Play(const Chunk& chunk) {
    if (std::exchange(connection_, chunk.connection) != chunk.connection) {
        stream_.Publish({chunk.at, RoverConnected{.connection = chunk.connection, .simulated = dive_->simulated()}});
    }
    Bytes bytes(chunk.length);
    bytes_.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!bytes_) {
        throw std::runtime_error("The recording is damaged: telemetry.bin is too short");
    }
    stream_.Publish({chunk.at, RoverBytes{std::move(bytes)}});
}

}  // namespace xiaobots::powerray
