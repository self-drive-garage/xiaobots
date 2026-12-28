#pragma once

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "robotics/runtime/ports.hpp"

namespace xiaobots::powerray {

/// What the operator's clicks, keys and controller turn into.
struct Outbox {
    explicit Outbox(runtime::PortTable& ports)
        : commands(ports, "commands"), recording(ports, "recording"), events(ports, "events") {}

    runtime::Output<HelmCommand> commands;
    runtime::Output<RecorderCommand> recording;
    runtime::Output<Event> events;
};

}  // namespace xiaobots::powerray
