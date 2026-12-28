#pragma once

#include <map>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

#include "robotics/runtime/component.hpp"
#include "robotics/runtime/dag.hpp"

namespace xiaobots::runtime {

/// The components of one DAG file, created, connected and in the order they run.
///
/// "inputs" may not form a loop, so there is always an order in which every component
/// runs after the ones it depends on. Some information has to flow back, for example what
/// the helm just did, so that the policy or the window can use it. Those wires are listed
/// under "feedback": they never decide the order, never wake a component, and deliver
/// what was published in an earlier step.
class Graph {
public:
    struct Node {
        std::string name;
        std::string lane;
        PortTable ports;  // Before the component: its ports register themselves here.
        std::unique_ptr<Component> component;
    };

    /// Throws std::invalid_argument if anything in the DAG does not fit together. Nothing
    /// is opened or started, so this is also how a DAG file is checked.
    Graph(const DagSpec& dag, const Registry& registry, const Clock& clock, std::stop_source stop);

    /// Every node, each one after the nodes it depends on.
    const std::vector<std::unique_ptr<Node>>& nodes() const { return nodes_; }

    /// One waker for each lane in the DAG file.
    std::map<std::string, Waker>& wakers() { return wakers_; }

private:
    void Create(const DagSpec& dag, const Registry& registry, const Clock& clock, const std::stop_source& stop);
    void Connect(const DagSpec& dag);
    void Sort(const DagSpec& dag);
    Node& Find(const std::string& name, const std::string& used_by) const;

    std::vector<std::unique_ptr<Node>> nodes_;
    std::map<std::string, Waker> wakers_;
};

}  // namespace xiaobots::runtime
