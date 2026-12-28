#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

#include "robotics/system/file_descriptor.hpp"

namespace xiaobots::system {

/// A new file that is written from start to end. Every function throws std::system_error
/// when something could not be saved.
class OutputFile {
public:
    /// Never overwrites: it fails if the file exists already.
    explicit OutputFile(const std::filesystem::path& path);

    void Write(std::span<const std::uint8_t> bytes);
    void Write(std::string_view text);

    /// Hands everything to the operating system, so it survives a crash of this app.
    void Flush();
    /// Also waits until the disk has it, so it survives a power loss.
    void Sync();

private:
    std::filesystem::path path_;
    FileDescriptor file_;
    std::vector<std::uint8_t> buffer_;
};

/// Replaces a small file in one step: whoever reads it sees the old or the new text, never
/// half of one.
void ReplaceFile(const std::filesystem::path& path, std::string_view text);

}  // namespace xiaobots::system
