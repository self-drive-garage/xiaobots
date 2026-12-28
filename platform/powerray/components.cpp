#include "platform/powerray/components.hpp"

#include <memory>
#include <utility>

#include "platform/powerray/camera/rtsp_camera.hpp"
#include "platform/powerray/camera/test_pattern_camera.hpp"
#include "platform/powerray/cockpit/cockpit.hpp"
#include "platform/powerray/control/heading.hpp"
#include "platform/powerray/control/heading_hold.hpp"
#include "platform/powerray/control/helm.hpp"
#include "platform/powerray/lichtblick/lichtblick.hpp"
#include "platform/powerray/recording/recorder.hpp"
#include "platform/powerray/recording/unlock_journal.hpp"
#include "platform/powerray/replay/recorded_camera.hpp"
#include "platform/powerray/replay/recorded_helm.hpp"
#include "platform/powerray/replay/recorded_rover.hpp"
#include "platform/powerray/rover/simulated_rover.hpp"
#include "platform/powerray/rover/tcp_rover.hpp"
#include "platform/powerray/rover/telemetry.hpp"

namespace xiaobots::powerray {

runtime::Registry Components(OpenWindow open_window) {
    runtime::Registry registry;
    // The operator.
    registry.Add("Cockpit", [open_window = std::move(open_window)](runtime::Setup& setup) {
        return std::make_unique<Cockpit>(setup, open_window);
    });
    // The robot, for real, simulated and recorded.
    registry.Add<RtspCamera>("RtspCamera");
    registry.Add<TestPatternCamera>("TestPatternCamera");
    registry.Add<RecordedCamera>("RecordedCamera");
    registry.Add<TcpRover>("TcpRover");
    registry.Add<SimulatedRover>("SimulatedRover");
    registry.Add<RecordedRover>("RecordedRover");
    // Understanding what it says.
    registry.Add<Telemetry>("Telemetry");
    registry.Add<Heading>("Heading");
    // Policies.
    registry.Add<HeadingHoldPolicy>("HeadingHoldPolicy");
    // Steering.
    registry.Add<Helm>("Helm");
    registry.Add<RecordedHelm>("RecordedHelm");
    // Keeping records.
    registry.Add<Recorder>("Recorder");
    registry.Add<UnlockJournal>("UnlockJournal");
    // Showing it to others.
    registry.Add<Lichtblick>("Lichtblick");
    return registry;
}

}  // namespace xiaobots::powerray
