#include "robotics/runtime/lifecycle.hpp"

#include <exception>
#include <format>
#include <stdexcept>
#include <utility>

namespace xiaobots::runtime {

Lifecycle::Lifecycle(Graph& graph, const Clock& clock, std::stop_source stop)
    : graph_(graph), clock_(clock), stop_(std::move(stop)) {}

void Lifecycle::Start() {
    for (const auto& node : graph_.nodes()) {
        if (!Call(*node, &Component::Start)) {
            return;
        }
        started_.push_back(node.get());
    }
}

bool Lifecycle::Step(const Nodes& nodes) {
    for (Graph::Node* node : nodes) {
        if (stop_.stop_requested() || !Call(*node, &Component::Step)) {
            return false;
        }
    }
    return !stop_.stop_requested();
}

void Lifecycle::MakeSafe(const Nodes& nodes) {
    for (Graph::Node* node : nodes) {
        Call(*node, &Component::MakeSafe);
    }
}

void Lifecycle::Stop() {
    for (Graph::Node* node : started_) {
        Call(*node, &Component::Stop);
    }
}

void Lifecycle::ThrowFirstError() const {
    const std::scoped_lock lock(mutex_);
    if (!first_error_.empty()) {
        throw std::runtime_error(first_error_);
    }
}

bool Lifecycle::Call(Graph::Node& node, void (Component::*action)(Time)) {
    std::string error;
    try {
        ((*node.component).*action)(clock_.Now());
        return true;
    } catch (const std::exception& failure) {
        error = failure.what();
    } catch (...) {
        error = "unknown error";
    }
    {
        const std::scoped_lock lock(mutex_);
        if (first_error_.empty()) {
            first_error_ = std::format("{}: {}", node.name, error);
        }
    }
    stop_.request_stop();
    return false;
}

std::optional<Time> EarliestWake(const Lifecycle::Nodes& nodes) {
    std::optional<Time> earliest;
    for (const Graph::Node* node : nodes) {
        const std::optional<Time> wake = node->component->NextWake();
        if (wake && (!earliest || *wake < *earliest)) {
            earliest = wake;
        }
    }
    return earliest;
}

}  // namespace xiaobots::runtime
