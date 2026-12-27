#include "robotics/runtime/ports.hpp"

#include <cxxabi.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>

namespace xiaobots::runtime {

void Waker::Wake() {
    {
        const std::scoped_lock lock(mutex_);
        awake_ = true;
    }
    changed_.notify_one();
}

void Waker::Sleep(const std::stop_token& stop, std::optional<std::chrono::steady_clock::time_point> deadline) {
    std::unique_lock lock(mutex_);
    const auto awake = [this] { return awake_; };
    if (deadline) {
        changed_.wait_until(lock, stop, *deadline, awake);
    } else {
        changed_.wait(lock, stop, awake);
    }
    awake_ = false;
}

InputPort::InputPort(PortTable& ports, std::string name, Need need) : name_(std::move(name)), need_(need) {
    ports.inputs_.push_back(this);
}

OutputPort::OutputPort(PortTable& ports, std::string name, Readers readers)
    : name_(std::move(name)), readers_(readers) {
    ports.outputs_.push_back(this);
}

InputPort* PortTable::FindInput(std::string_view name) const {
    const auto found = std::ranges::find(inputs_, name, &InputPort::name);
    return found == inputs_.end() ? nullptr : *found;
}

OutputPort* PortTable::FindOutput(std::string_view name) const {
    const auto found = std::ranges::find(outputs_, name, &OutputPort::name);
    return found == outputs_.end() ? nullptr : *found;
}

std::string ReadableTypeName(const std::type_info& type) {
    int status = 0;
    const std::unique_ptr<char, void (*)(void*)> name(abi::__cxa_demangle(type.name(), nullptr, nullptr, &status),
                                                      std::free);
    return status == 0 ? name.get() : type.name();
}

}  // namespace xiaobots::runtime
