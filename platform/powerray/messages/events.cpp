#include "platform/powerray/messages/events.hpp"

#include <cstddef>
#include <utility>

namespace xiaobots::powerray {
namespace {

using What = decltype(Event::what);

/// Tries the event types one after the other until the name fits.
template <std::size_t kIndex = 0>
std::optional<What> ReadWhat(const nlohmann::json& row, std::string_view name) {
    if constexpr (kIndex == std::variant_size_v<What>) {
        return std::nullopt;
    } else {
        using Type = std::variant_alternative_t<kIndex, What>;
        return Type::kName == name ? std::optional<What>(row.get<Type>()) : ReadWhat<kIndex + 1>(row, name);
    }
}

}  // namespace

std::string_view Name(const Event& event) {
    return std::visit([](const auto& what) { return what.kName; }, event.what);
}

nlohmann::json ToJson(const Event& event) {
    nlohmann::json row = std::visit([](const auto& what) { return nlohmann::json(what); }, event.what);
    row["event"] = Name(event);
    row["host_us"] = event.at.count();
    return row;
}

std::optional<Event> EventFromJson(const nlohmann::json& row) {
    auto what = ReadWhat(row, row.at("event").get<std::string>());
    if (!what) {
        return std::nullopt;
    }
    return Event{.at = Time(row.at("host_us").get<Time::rep>()), .what = *std::move(what)};
}

}  // namespace xiaobots::powerray
