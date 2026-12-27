#pragma once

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

    template <class T>
    T Get(const std::string& key, T fallback) {
        known_.insert(key);
        const auto found = values_.find(key);
        return found == values_.end() ? std::move(fallback) : Convert<T>(key, *found);
    }

    template <class T>
    T Require(const std::string& key) {
        known_.insert(key);
        const auto found = values_.find(key);
        if (found == values_.end()) {
            throw std::invalid_argument("node '" + node_ + "' needs the setting '" + key + "'");
        }
        return Convert<T>(key, *found);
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
