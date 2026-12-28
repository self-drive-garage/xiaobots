#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

#include "foxglove/error.hpp"
#include "foxglove/mcap.hpp"
#include "platform/powerray/lichtblick/channels.hpp"
#include "platform/powerray/lichtblick/topics.hpp"

namespace xiaobots::powerray {

/// A new file with messages for viewers. MCAP is a common format for robot recordings: the file
/// also describes its messages, so that other programs can read them without this one.
///
/// Every function throws if something could not be saved.
class McapFile {
public:
    /// Never overwrites: it fails if the file exists already.
    explicit McapFile(const std::filesystem::path& path);
    ~McapFile();

    void Write(const TopicMessage& message);
    /// Completes the file. If the app dies before this, the file can still be opened.
    void Close();

private:
    struct Disk;

    /// Throws if this error, or any one before, means that the file is not complete.
    void Check(foxglove::FoxgloveError error = foxglove::FoxgloveError::Ok) const;

    std::unique_ptr<Disk> disk_;  // where the writer sends its bytes, so before it
    Channels channels_;
    std::optional<foxglove::McapWriter> writer_;
    std::uint64_t next_flush_ns_ = 0;
};

}  // namespace xiaobots::powerray
