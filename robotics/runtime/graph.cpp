#include "robotics/runtime/graph.hpp"

#include <algorithm>
#include <format>
#include <set>
#include <stdexcept>
#include <utility>

namespace xiaobots::runtime {
namespace {

template <class... Args>
[[noreturn]] void Fail(std::format_string<Args...> message, Args&&... args) {
    throw std::invalid_argument(std::format(message, std::forward<Args>(args)...));
}

/// Visits nodes so that each one comes after everything in its "inputs".
class Sorter {
public:
    explicit Sorter(const DagSpec& dag) : dag_(dag) {}

    std::vector<std::string> Run() {
        for (const auto& [name, spec] : dag_.nodes) {
            Visit(name);
        }
        return std::move(order_);
    }

private:
    void Visit(const std::string& name) {
        if (done_.contains(name)) {
            return;
        }
        if (const auto loop = std::ranges::find(path_, name); loop != path_.end()) {
            std::string text;
            for (auto step = loop; step != path_.end(); ++step) {
                text += *step + " needs ";
            }
            Fail("the inputs form a loop: {}{}. One of them must be listed under \"feedback\"", text, name);
        }
        path_.push_back(name);
        for (const auto& [port, sources] : dag_.nodes.at(name).inputs) {
            for (const Source& source : sources) {
                Visit(source.node);
            }
        }
        path_.pop_back();
        done_.insert(name);
        order_.push_back(name);
    }

    const DagSpec& dag_;
    std::set<std::string> done_;
    std::vector<std::string> path_;
    std::vector<std::string> order_;
};

}  // namespace

Graph::Graph(const DagSpec& dag, const Registry& registry, const Clock& clock, std::stop_source stop) {
    Create(dag, registry, clock, stop);
    Connect(dag);
    Sort(dag);
}

void Graph::Create(const DagSpec& dag, const Registry& registry, const Clock& clock, const std::stop_source& stop) {
    for (const auto& [name, spec] : dag.nodes) {
        const Registry::Factory* factory = registry.Find(spec.type);
        if (factory == nullptr) {
            Fail("node '{}' has the unknown type '{}'", name, spec.type);
        }
        auto node = std::make_unique<Node>();
        node->name = name;
        node->lane = spec.lane;
        Settings settings(name, spec.config);
        Setup setup{node->ports, settings, clock, stop, dag.document};
        node->component = (*factory)(setup);
        settings.RejectUnknown();
        if (dag.clock == ClockKind::Virtual && node->component->NeedsRealTime()) {
            Fail("node '{}' ({}) works with a real device, so it cannot run on a virtual clock", name, spec.type);
        }
        wakers_.try_emplace(spec.lane);
        nodes_.push_back(std::move(node));
    }
}

void Graph::Connect(const DagSpec& dag) {
    std::map<const OutputPort*, std::string> only_reader;
    const auto connect = [&](Node& node, const Wires& wires, bool feedback) {
        for (const auto& [port, sources] : wires) {
            const std::string where = std::format("'{}.{}'", node.name, port);
            InputPort* input = node.ports.FindInput(port);
            if (input == nullptr) {
                Fail("{} does not exist: this type of node has no such input", where);
            }
            if (input->connected()) {
                Fail("{} is listed under both \"inputs\" and \"feedback\"", where);
            }
            for (const Source& source : sources) {
                OutputPort* output = Find(source.node, where).ports.FindOutput(source.port);
                if (output == nullptr) {
                    Fail("{} reads '{}.{}', which does not exist", where, source.node, source.port);
                }
                if (output->readers() == Readers::OnlyOne) {
                    const auto [other, first] = only_reader.try_emplace(output, where);
                    if (!first) {
                        Fail("'{}.{}' may have only one reader, but {} and {} both read it", source.node, source.port,
                             other->second, where);
                    }
                }
                if (!output->Connect(*input)) {
                    Fail("{} expects {}, but '{}.{}' sends {}", where, input->TypeName(), source.node, source.port,
                         output->TypeName());
                }
            }
            input->MarkConnected();
            if (!feedback) {
                input->WakeOnMessage(&wakers_.at(node.lane));
            }
        }
    };
    for (const auto& node : nodes_) {
        const NodeSpec& spec = dag.nodes.at(node->name);
        connect(*node, spec.inputs, /*feedback=*/false);
        connect(*node, spec.feedback, /*feedback=*/true);
        for (const InputPort* input : node->ports.inputs()) {
            if (input->need() == Need::Required && !input->connected()) {
                Fail("'{}.{}' must be connected", node->name, input->name());
            }
        }
    }
}

void Graph::Sort(const DagSpec& dag) {
    std::vector<std::unique_ptr<Node>> sorted;
    for (const std::string& name : Sorter(dag).Run()) {
        sorted.push_back(std::move(*std::ranges::find(
            nodes_, name, [](const auto& node) { return node == nullptr ? std::string() : node->name; })));
    }
    nodes_ = std::move(sorted);
}

Graph::Node& Graph::Find(const std::string& name, const std::string& used_by) const {
    const auto found = std::ranges::find(nodes_, name, [](const auto& node) { return node->name; });
    if (found == nodes_.end()) {
        Fail("{} reads from the node '{}', which does not exist", used_by, name);
    }
    return **found;
}

}  // namespace xiaobots::runtime
