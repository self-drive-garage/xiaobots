#include "platform/powerray/messages/events.hpp"

namespace xiaobots::powerray {

std::string_view Name(const Event& event) {
    return std::visit([](const auto& what) { return what.kName; }, event.what);
}

nlohmann::json ToJson(const Event& event) {
    nlohmann::json row = std::visit([](const auto& what) { return nlohmann::json(what); }, event.what);
    row["event"] = Name(event);
    row["host_us"] = event.at.count();
    return row;
}

}  // namespace xiaobots::powerray
