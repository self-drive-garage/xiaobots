#include "platform/powerray/recording/recording_gate.hpp"

namespace xiaobots::powerray {

void RecordingGate::Request(std::uint64_t generation, Time at, bool locked) {
    if (generation >= generation_ && (!last_operator_action_ || at >= *last_operator_action_)) {
        generation_ = generation;
        last_operator_action_ = at;
        unlock_used_ = locked;
    }
}

void RecordingGate::Stop(Time at) {
    last_operator_action_ = at;
    unlock_used_ = true;
}

bool RecordingGate::Report(std::uint64_t generation, Time at, bool locked) {
    if (generation < generation_ || (last_operator_action_ && at < *last_operator_action_)) {
        return false;
    }
    if (generation > generation_ || locked) {
        generation_ = generation;
        unlock_used_ = false;
    }
    if (locked || unlock_used_) {
        return false;
    }
    unlock_used_ = true;
    return true;
}

}  // namespace xiaobots::powerray
