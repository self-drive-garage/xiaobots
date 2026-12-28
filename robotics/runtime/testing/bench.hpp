#pragma once

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::runtime::testing {

/// Holds one component for a test. The test plays the rest of the graph: it sends messages
/// to the inputs, collects the outputs and moves the clock.
///
///     Bench<Helm> bench({{"limit", 50}});
///     auto& commands = bench.Sender<PilotCommand>("commands");
///     auto& state = bench.Receiver<HelmState>("state");
///     bench.Start();
///     commands.Publish(PilotCommand{...});
///     bench.RunFor(100ms);
template <class T>
class Bench {
public:
    explicit Bench(nlohmann::json config = nlohmann::json::object())
        : settings_("test", std::move(config)), setup_{ports_, settings_, clock_, stop_, dag_}, component_(setup_) {
        settings_.RejectUnknown();
    }

    T& component() { return component_; }
    ManualClock& clock() { return clock_; }
    std::stop_source& stop() { return stop_; }

    template <class Message>
    Output<Message>& Sender(const std::string& input) {
        auto output = std::make_shared<Output<Message>>(test_ports_, input);
        InputPort* port = ports_.FindInput(input);
        if (port == nullptr || !output->Connect(*port)) {
            throw std::logic_error("no input '" + input + "' of this type");
        }
        port->MarkConnected();
        kept_.push_back(output);
        return *output;
    }

    template <class Message>
    Queue<Message>& Receiver(const std::string& output) {
        auto queue = std::make_shared<Queue<Message>>(test_ports_, output, 100'000);
        OutputPort* port = ports_.FindOutput(output);
        if (port == nullptr || !port->Connect(*queue)) {
            throw std::logic_error("no output '" + output + "' of this type");
        }
        kept_.push_back(queue);
        return *queue;
    }

    void Start() { component_.Start(clock_.Now()); }
    void Step() { component_.Step(clock_.Now()); }

    /// Steps the component every time it wants to be woken during the next `duration`.
    void RunFor(Time duration) {
        const Time end = clock_.Now() + duration;
        while (true) {
            Step();
            const auto wake = component_.NextWake();
            if (!wake || *wake > end) {
                break;
            }
            clock_.AdvanceTo(std::max(*wake, clock_.Now() + Time(1)));
        }
        clock_.AdvanceTo(end);
        Step();
    }

private:
    PortTable ports_;
    PortTable test_ports_;
    Settings settings_;
    ManualClock clock_;
    std::stop_source stop_;
    const nlohmann::json dag_ = nlohmann::json::object();
    Setup setup_;
    std::vector<std::shared_ptr<void>> kept_;
    T component_;
};

/// Everything that is waiting in `queue`, copied so that a test can compare it.
template <class Message>
std::vector<Message> TakeAll(Queue<Message>& queue) {
    std::vector<Message> messages;
    while (const MessagePtr<Message> message = queue.Pop()) {
        messages.push_back(*message);
    }
    return messages;
}

}  // namespace xiaobots::runtime::testing
