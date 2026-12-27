#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/replay/recorded_dive.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Takes the place of the rover in a replay: it sends the recorded bytes again, at the
/// recorded times. They go through the same decoder as during the dive.
///
/// Setting: "recording", the folder of one recording.
class RecordedRover final : public runtime::Component {
public:
    explicit RecordedRover(runtime::Setup& setup);

    void Start(Time now) override;
    void Step(Time now) override;
    std::optional<Time> NextWake() const override;

private:
    struct Chunk {
        Time at{};
        std::uint64_t connection = 0;
        std::size_t length = 0;
    };
    struct Loss {
        Time at{};
        std::string reason;
    };

    void ReadNextChunk();
    void Play(const Chunk& chunk);

    runtime::Output<RoverStream> stream_;
    runtime::Output<SourceInfo> info_;

    const std::filesystem::path folder_;
    std::optional<RecordedDive> dive_;
    std::optional<RowReader> index_;
    std::ifstream bytes_;
    std::optional<Chunk> next_;
    std::deque<Loss> losses_;
    std::uint64_t connection_ = 0;
};

}  // namespace xiaobots::powerray
