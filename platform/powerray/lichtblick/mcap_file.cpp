#include "platform/powerray/lichtblick/mcap_file.hpp"

#include <cerrno>
#include <cstddef>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "robotics/system/output_file.hpp"

namespace xiaobots::powerray {
namespace {

constexpr std::uint64_t kFlushPeriodNs = 1'000'000'000;

}  // namespace

/// Foxglove's library could write the file itself, but then nobody would hear that the disk is
/// full: it reports only that something went wrong, and not even that while messages come in.
struct McapFile::Disk {
    explicit Disk(const std::filesystem::path& path) : file(path) {}

    /// Runs `write`, which may not throw through the library, and returns the error for it.
    /// After the first error nothing is written any more: the file stays good up to there.
    template <class Write>
    int Try(Write write) {
        if (error.empty()) {
            try {
                write();
                return 0;
            } catch (const std::exception& failure) {
                error = failure.what();
            }
        }
        return EIO;
    }

    system::OutputFile file;
    std::uint64_t position = 0;
    std::string error;
};

McapFile::McapFile(const std::filesystem::path& path) : disk_(std::make_unique<Disk>(path)) {
    foxglove::McapWriterOptions options;
    options.context = channels_.context();
    options.custom_writer = foxglove::CustomWriter{
        .write =
            [&disk = *disk_](const std::uint8_t* data, std::size_t size, int* error) {
                *error = disk.Try([&] { disk.file.Write(std::span(data, size)); });
                const std::size_t written = *error == 0 ? size : 0;
                disk.position += written;
                return written;
            },
        .flush = [&disk = *disk_] { return disk.Try([&] { disk.file.Flush(); }); },
        .seek = foxglove::noSeekFn(&disk_->position),
    };
    options.disable_seeking = true;
    // The video is most of it, and that cannot be made any smaller.
    options.compression = foxglove::McapCompression::None;
    auto writer = foxglove::McapWriter::create(options);
    Check(writer ? foxglove::FoxgloveError::Ok : writer.error());
    writer_.emplace(*std::move(writer));
}

McapFile::~McapFile() = default;

void McapFile::Write(const TopicMessage& message) {
    channels_.Send(message);
    Check();
    if (message.utc_ns >= next_flush_ns_) {
        next_flush_ns_ = message.utc_ns + kFlushPeriodNs;
        Check(writer_->flush());
    }
}

void McapFile::Close() {
    const foxglove::FoxgloveError error = writer_->close();
    disk_->Try([&] { disk_->file.Sync(); });
    Check(error);
}

void McapFile::Check(foxglove::FoxgloveError error) const {
    if (!disk_->error.empty()) {
        throw std::runtime_error(disk_->error);
    }
    if (error != foxglove::FoxgloveError::Ok) {
        throw std::runtime_error(std::string("MCAP: ") + foxglove::strerror(error));
    }
}

}  // namespace xiaobots::powerray
