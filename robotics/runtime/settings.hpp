#pragma once

#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "nlohmann/json.hpp"

namespace xiaobots::runtime {

/// The "config" section of one node in a DAG file. Reading a setting marks it as known, so
/// a misspelled setting is reported instead of being ignored.
class Settings {
public:
    Settings(std::string node, nlohmann::json values);

    /// The value, or nullopt if the DAG file leaves this setting out.
    template <class T>
    std::optional<T> Find(const std::string& key) {
        known_.insert(key);
        const auto found = values_.find(key);
        return found == values_.end() ? std::nullopt : std::optional<T>(Convert<T>(key, *found));
    }

    template <class T>
    T Get(const std::string& key, T fallback) {
        return Find<T>(key).value_or(std::move(fallback));
    }

    template <class T>
    T Require(const std::string& key) {
        if (std::optional<T> value = Find<T>(key)) {
            return *std::move(value);
        }
        throw std::invalid_argument("node '" + node_ + "' needs the setting '" + key + "'");
    }

    /// Throws if the DAG file has a setting that the component never asked for.
    void RejectUnknown() const;

private:
    template <class T>
    T Convert(const std::string& key, const nlohmann::json& value) const {
        try {
            return value.get<T>();
        } catch (const nlohmann::json::exception& error) {
            throw std::invalid_argument("node '" + node_ + "', setting '" + key + "': " + error.what());
        }
    }

    std::string node_;
    nlohmann::json values_;
    std::set<std::string> known_;
};

}  // namespace xiaobots::runtime
