#include "robotics/runtime/settings.hpp"

namespace xiaobots::runtime {

Settings::Settings(std::string node, nlohmann::json values) : node_(std::move(node)), values_(std::move(values)) {
    if (values_.is_null()) {
        values_ = nlohmann::json::object();
    }
    if (!values_.is_object()) {
        throw std::invalid_argument("node '" + node_ + "': \"config\" must be an object");
    }
}

void Settings::RejectUnknown() const {
    for (const auto& [key, value] : values_.items()) {
        if (!known_.contains(key)) {
            throw std::invalid_argument("node '" + node_ + "' has an unknown setting '" + key + "'");
        }
    }
}

}  // namespace xiaobots::runtime
