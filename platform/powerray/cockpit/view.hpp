#pragma once

#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/ports.hpp"

namespace xiaobots::powerray {

/// Everything one frame shows: the newest message of every kind.
struct View {
    Time now{};
    bool focused = true;
    bool closing = false;

    runtime::MessagePtr<CameraStatus> camera;
    runtime::MessagePtr<SourceInfo> rover_info;
    runtime::MessagePtr<RoverState> rover;
    runtime::MessagePtr<HelmState> helm;

    // These are null when there is nothing to show.
    runtime::MessagePtr<VideoFrame> picture;      // before the first picture
    runtime::MessagePtr<RecorderState> recorder;  // when this mode records nothing
    runtime::MessagePtr<JournalState> journal;
    runtime::MessagePtr<MotionProposal> proposal;  // when this mode has no policy
    runtime::MessagePtr<LichtblickState> lichtblick;
};

/// What the operator's clicks and keys turn into.
struct Outbox {
    explicit Outbox(runtime::PortTable& ports)
        : commands(ports, "commands"), recording(ports, "recording"), events(ports, "events") {}

    runtime::Output<HelmCommand> commands;
    runtime::Output<RecorderCommand> recording;
    runtime::Output<Event> events;
};

}  // namespace xiaobots::powerray
