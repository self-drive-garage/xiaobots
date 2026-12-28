#include "platform/powerray/recording/files.hpp"

#include <format>

namespace xiaobots::powerray {

std::string FileStamp(runtime::UtcTime time) { return std::format("{:%Y-%m-%d_%H-%M-%S}Z", time); }

void WriteRow(system::OutputFile& file, const nlohmann::json& row) { file.Write(ToText(row) + "\n"); }

std::string ToText(const nlohmann::json& value, int indent) {
    return value.dump(indent, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace);
}

}  // namespace xiaobots::powerray
