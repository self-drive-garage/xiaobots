#include "robotics/runtime/stop_on_signal.hpp"

#include <pthread.h>

#include <csignal>
#include <cstdlib>
#include <utility>

namespace xiaobots::runtime {
namespace {

sigset_t StopSignals() {
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    return signals;
}

}  // namespace

StopOnSignal::StopOnSignal(std::stop_source stop) {
    const sigset_t signals = StopSignals();
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    thread_ = std::jthread([run = std::move(stop)](std::stop_token done) mutable {
        const sigset_t expected = StopSignals();
        while (true) {
            int signal = 0;
            sigwait(&expected, &signal);
            if (done.stop_requested()) {
                return;
            }
            if (!run.request_stop()) {
                std::_Exit(128 + signal);
            }
        }
    });
}

StopOnSignal::~StopOnSignal() {
    thread_.request_stop();
    pthread_kill(thread_.native_handle(), SIGTERM);
}

}  // namespace xiaobots::runtime
