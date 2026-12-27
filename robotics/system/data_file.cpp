#include "robotics/system/data_file.hpp"

#include <memory>
#include <stdexcept>

#include "rules_cc/cc/runfiles/runfiles.h"

#if defined(__APPLE__)
#include <mach-o/dyld.h>

#include <cstdint>
#endif

namespace xiaobots::system {
namespace {

/// Bazel puts the data next to the program.
std::string OwnPath() {
#if defined(__APPLE__)
    std::uint32_t size = 0;
    ::_NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    ::_NSGetExecutablePath(path.data(), &size);
    return path.c_str();  // without the zeros at the end
#else
    return std::filesystem::read_symlink("/proc/self/exe");
#endif
}

}  // namespace

std::filesystem::path DataFile(const std::string& path) {
    using rules_cc::cc::runfiles::Runfiles;
    std::string error;
    const std::unique_ptr<Runfiles> runfiles(Runfiles::Create(OwnPath(), BAZEL_CURRENT_REPOSITORY, &error));
    if (runfiles == nullptr) {
        throw std::runtime_error("Cannot find the files that belong to the app: " + error);
    }
    const std::filesystem::path file = runfiles->Rlocation("xiaobots/" + path);
    if (!std::filesystem::exists(file)) {
        throw std::runtime_error("The file " + path + " that belongs to the app is missing");
    }
    return file;
}

}  // namespace xiaobots::system
