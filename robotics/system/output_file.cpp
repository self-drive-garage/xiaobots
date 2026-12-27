#include "robotics/system/output_file.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <system_error>
#include <utility>

namespace xiaobots::system {
namespace {

constexpr std::size_t kBufferSize = 64 * 1024;
constexpr mode_t kReadableByAll = 0644;

[[noreturn]] void ThrowErrno(const std::filesystem::path& path) {
    throw std::system_error(errno, std::generic_category(), path.filename().string());
}

void WriteAll(const FileDescriptor& file, std::span<const std::uint8_t> bytes, const std::filesystem::path& path) {
    while (!bytes.empty()) {
        const ssize_t count = ::write(file.get(), bytes.data(), bytes.size());
        if (count >= 0) {
            bytes = bytes.subspan(static_cast<std::size_t>(count));
        } else if (errno != EINTR) {
            ThrowErrno(path);
        }
    }
}

void SyncFile(const FileDescriptor& file, const std::filesystem::path& path) {
#ifdef F_FULLFSYNC
    // On macOS, fsync() alone may leave the data in the drive's own memory.
    if (::fcntl(file.get(), F_FULLFSYNC) == 0) {
        return;
    }
#endif
    if (::fsync(file.get()) != 0) {
        ThrowErrno(path);
    }
}

std::span<const std::uint8_t> AsBytes(std::string_view text) {
    return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

}  // namespace

OutputFile::OutputFile(const std::filesystem::path& path)
    : path_(path), file_(::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, kReadableByAll)) {
    if (!file_) {
        ThrowErrno(path_);
    }
}

void OutputFile::Write(std::span<const std::uint8_t> bytes) {
    buffer_.insert(buffer_.end(), bytes.begin(), bytes.end());
    if (buffer_.size() >= kBufferSize) {
        Flush();
    }
}

void OutputFile::Write(std::string_view text) { Write(AsBytes(text)); }

void OutputFile::Flush() {
    // Empty the buffer first: after a failed write, writing the same bytes again would only
    // hide where the file is damaged.
    const std::vector<std::uint8_t> bytes = std::exchange(buffer_, {});
    WriteAll(file_, bytes, path_);
}

void OutputFile::Sync() {
    Flush();
    SyncFile(file_, path_);
}

void ReplaceFile(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::path temporary = path;
    temporary.replace_filename("." + path.filename().string() + ".tmp");
    {
        const FileDescriptor file(::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, kReadableByAll));
        if (!file) {
            ThrowErrno(temporary);
        }
        WriteAll(file, AsBytes(text), temporary);
        SyncFile(file, temporary);
    }
    std::filesystem::rename(temporary, path);
}

}  // namespace xiaobots::system
