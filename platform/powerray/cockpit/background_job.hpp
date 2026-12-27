#pragma once

#include <chrono>
#include <functional>
#include <future>
#include <optional>
#include <stop_token>
#include <thread>
#include <utility>

namespace xiaobots::powerray {

/// Runs one slow function at a time on its own thread, so that the window keeps moving. When
/// this object goes away, the function is asked to stop and waited for.
template <class T>
class BackgroundJob {
public:
    using Work = std::function<T(std::stop_token)>;

    bool running() const { return result_.valid(); }

    void Start(Work work) {
        std::packaged_task<T(std::stop_token)> task(std::move(work));
        result_ = task.get_future();
        thread_ = std::jthread(std::move(task));
    }

    /// The result, once, as soon as there is one. Throws what the function threw.
    std::optional<T> TakeResult() {
        if (!running() || result_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return std::nullopt;
        }
        return result_.get();
    }

private:
    std::future<T> result_;
    std::jthread thread_;
};

}  // namespace xiaobots::powerray
