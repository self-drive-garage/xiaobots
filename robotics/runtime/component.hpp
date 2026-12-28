#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <utility>

#include "nlohmann/json.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/ports.hpp"
#include "robotics/runtime/settings.hpp"

namespace xiaobots::runtime {

/// What a component gets when the graph creates it.
struct Setup {
    PortTable& ports;
    Settings& settings;
    const Clock& clock;
    /// Lets a component end the whole run, for example when its window is closed.
    std::stop_source stop;
    /// The complete DAG file, for a component that keeps a record of what was running.
    const nlohmann::json& dag;
};

/// One node of the graph: a sensor, an estimator, a policy, a recorder and so on.
///
/// The constructor only declares ports and reads settings. It must not open devices or
/// files, so a DAG file can be checked on any computer.
class Component {
public:
    Component() = default;
    Component(const Component&) = delete;
    Component& operator=(const Component&) = delete;
    virtual ~Component() = default;

    /// Runs once, before the first Step. All components start in DAG order.
    virtual void Start(Time) {}

    /// Handles everything that is due at `now` and returns within about 100 ms. It can also
    /// be called when nothing is due.
    virtual void Step(Time now) = 0;

    /// Runs once when the run is ending, right away and without waiting for any other
    /// component. A component that can move the robot must leave it safe here.
    virtual void MakeSafe(Time) {}

    /// Runs once at the very end, in DAG order: handle the messages that are still waiting,
    /// then close. Whatever is published here still reaches the components further down.
    virtual void Stop(Time) {}

    /// When Step should run again even if no message arrives. A time that has already
    /// passed means "right away".
    virtual std::optional<Time> NextWake() const { return std::nullopt; }

    /// True when Step waits for a real device, which a replayed clock cannot do.
    virtual bool NeedsRealTime() const { return false; }
};

/// The component types a DAG file may name.
class Registry {
public:
    using Factory = std::function<std::unique_ptr<Component>(Setup&)>;

    template <class T>
    void Add(std::string type) {
        Add(std::move(type), [](Setup& setup) { return std::make_unique<T>(setup); });
    }

    void Add(std::string type, Factory factory) { factories_.insert_or_assign(std::move(type), std::move(factory)); }

    /// Null when the type is not known.
    const Factory* Find(const std::string& type) const {
        const auto found = factories_.find(type);
        return found == factories_.end() ? nullptr : &found->second;
    }

    const std::map<std::string, Factory>& factories() const { return factories_; }

private:
    std::map<std::string, Factory> factories_;
};

}  // namespace xiaobots::runtime
