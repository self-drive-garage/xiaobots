#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <vector>

// A component talks to the rest of the graph only through its ports. It declares them as
// members, and the DAG file decides what they are connected to.
//
//     Output<T>  publishes a message to every connected input.
//     Queue<T>   keeps every message, in order, up to a limit.
//     Latest<T>  keeps only the newest message.

namespace xiaobots::runtime {

/// A message is written once and then shared, read-only, by everything that receives it.
template <class T>
using MessagePtr = std::shared_ptr<const T>;

/// Wakes a sleeping lane when a message arrives for one of its components.
class Waker {
public:
    void Wake();
    /// Sleeps until Wake(), `deadline` or a stop request, whichever comes first.
    void Sleep(const std::stop_token& stop, std::optional<std::chrono::steady_clock::time_point> deadline);

private:
    std::mutex mutex_;
    std::condition_variable_any changed_;
    bool awake_ = false;
};

class PortTable;

/// Whether the DAG file may leave an input unconnected.
enum class Need { Required, Optional };

/// How many inputs may read an output.
enum class Readers { Many, OnlyOne };

class InputPort {
public:
    InputPort(const InputPort&) = delete;
    InputPort& operator=(const InputPort&) = delete;
    virtual ~InputPort() = default;

    const std::string& name() const { return name_; }
    Need need() const { return need_; }
    bool connected() const { return connected_; }
    virtual std::string TypeName() const = 0;

    void MarkConnected() { connected_ = true; }
    /// Called once per connection from another lane. Feedback connections never wake.
    void WakeOnMessage(Waker* waker) { waker_ = waker; }

protected:
    InputPort(PortTable& ports, std::string name, Need need);
    void Notify() {
        if (waker_ != nullptr) {
            waker_->Wake();
        }
    }

private:
    std::string name_;
    Need need_;
    bool connected_ = false;
    Waker* waker_ = nullptr;
};

class OutputPort {
public:
    OutputPort(const OutputPort&) = delete;
    OutputPort& operator=(const OutputPort&) = delete;
    virtual ~OutputPort() = default;

    const std::string& name() const { return name_; }
    Readers readers() const { return readers_; }
    virtual std::string TypeName() const = 0;
    /// Returns false when the input carries a different message type.
    virtual bool Connect(InputPort& input) = 0;

protected:
    OutputPort(PortTable& ports, std::string name, Readers readers);

private:
    std::string name_;
    Readers readers_;
};

/// The ports of one component, filled in by the ports themselves.
class PortTable {
public:
    InputPort* FindInput(std::string_view name) const;
    OutputPort* FindOutput(std::string_view name) const;
    const std::vector<InputPort*>& inputs() const { return inputs_; }
    const std::vector<OutputPort*>& outputs() const { return outputs_; }

private:
    friend class InputPort;
    friend class OutputPort;
    std::vector<InputPort*> inputs_;
    std::vector<OutputPort*> outputs_;
};

/// A type's readable name, for error messages.
std::string ReadableTypeName(const std::type_info& type);

template <class T>
class Input : public InputPort {
public:
    std::string TypeName() const override { return ReadableTypeName(typeid(T)); }
    virtual void Receive(MessagePtr<T> message) = 0;

protected:
    using InputPort::InputPort;
};

template <class T>
class Output final : public OutputPort {
public:
    Output(PortTable& ports, std::string name, Readers readers = Readers::Many)
        : OutputPort(ports, std::move(name), readers) {}

    /// False when nothing listens, for example to the controls of a window during a replay.
    bool connected() const { return !connected_.empty(); }

    void Publish(T message) { Publish(std::make_shared<const T>(std::move(message))); }

    void Publish(const MessagePtr<T>& message) {
        for (Input<T>* reader : connected_) {
            reader->Receive(message);
        }
    }

    std::string TypeName() const override { return ReadableTypeName(typeid(T)); }

    bool Connect(InputPort& input) override {
        auto* reader = dynamic_cast<Input<T>*>(&input);
        if (reader == nullptr) {
            return false;
        }
        connected_.push_back(reader);
        return true;
    }

private:
    std::vector<Input<T>*> connected_;
};

template <class T>
class Queue final : public Input<T> {
public:
    Queue(PortTable& ports, std::string name, std::size_t capacity, Need need = Need::Required)
        : Input<T>(ports, std::move(name), need), capacity_(capacity) {}

    /// The oldest waiting message, or null when there is none.
    MessagePtr<T> Pop() {
        const std::scoped_lock lock(mutex_);
        if (messages_.empty()) {
            return nullptr;
        }
        MessagePtr<T> message = std::move(messages_.front());
        messages_.pop_front();
        return message;
    }

    /// How many messages were lost since the last call because the queue was full. The
    /// oldest ones are dropped, so a slow reader never holds up the sender.
    std::uint64_t TakeDropped() {
        const std::scoped_lock lock(mutex_);
        return std::exchange(dropped_, 0);
    }

    void Receive(MessagePtr<T> message) override {
        {
            const std::scoped_lock lock(mutex_);
            if (messages_.size() == capacity_) {
                messages_.pop_front();
                ++dropped_;
            }
            messages_.push_back(std::move(message));
        }
        this->Notify();
    }

private:
    const std::size_t capacity_;
    std::mutex mutex_;
    std::deque<MessagePtr<T>> messages_;
    std::uint64_t dropped_ = 0;
};

template <class T>
class Latest final : public Input<T> {
public:
    Latest(PortTable& ports, std::string name, Need need = Need::Required) : Input<T>(ports, std::move(name), need) {}

    /// The newest message, or null before the first one.
    MessagePtr<T> Get() const {
        const std::scoped_lock lock(mutex_);
        return message_;
    }

    void Receive(MessagePtr<T> message) override {
        {
            const std::scoped_lock lock(mutex_);
            message_ = std::move(message);
        }
        this->Notify();
    }

private:
    mutable std::mutex mutex_;
    MessagePtr<T> message_;
};

}  // namespace xiaobots::runtime
