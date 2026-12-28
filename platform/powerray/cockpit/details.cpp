#include "platform/powerray/cockpit/details.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <format>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr const char* kNone = "–";

/// A name on the left and its value on the right.
void Row(std::string_view name, const std::string& value) {
    constexpr ui::Look kValue{.size = 14.0F};
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    ui::Text(name, ui::Quiet());
    ui::TextAt({corner.x + width, corner.y}, {1.0F, 0.0F}, value, kValue);
}

std::string Ago(std::optional<Time> at, Time now) {
    return at ? std::format("{:.1f} s ago", SecondsSince(*at, now)) : kNone;
}

std::string Optional(std::optional<double> value, const char* unit) {
    return value ? std::format("{:.1f} {}", *value, unit) : kNone;
}

/// Buttons may not be used while a dialog is open.
class WhileFree {
public:
    explicit WhileFree(const Dialogs& dialogs) { ImGui::BeginDisabled(dialogs.open()); }
    ~WhileFree() { ImGui::EndDisabled(); }
    WhileFree(const WhileFree&) = delete;
    WhileFree& operator=(const WhileFree&) = delete;
};

// ---- Steering -----------------------------------------------------------------------------

void DrawSticks(const View& view, Outbox& out) {
    const HelmState& helm = *view.helm;
    const BoardReports& board = view.rover->board;
    const auto sticks = [&](const std::optional<StickReport>& report) {
        return report && view.now - report->at < kStickFresh ? Describe(report->motion) : kNone;
    };
    Row("Sent", sticks(helm.sent));
    Row("The rover heard", sticks(board.stick_echo));
    if (view.proposal) {
        Row("The policy proposes", Describe(view.proposal->motion));
    }
    if (helm.steering && !view.replay) {
        if (ui::Button("Give the sticks to the handset")) {
            out.commands.Publish(HandOver{});
        }
        ui::Hint("The motors stay on. Click Take over to steer with the laptop again.");
    }
}

void DrawPolicyLimit(const View& view, Outbox& out) {
    const HelmState& helm = *view.helm;
    ui::Paragraph("The policy may push the sticks up to:", ui::Quiet());
    std::vector<std::string> percents;
    std::ranges::transform(kAssistLimits, std::back_inserter(percents),
                           [](int percent) { return std::format("{}%", percent); });
    const auto current =
        static_cast<std::size_t>(std::ranges::find(kAssistLimits, helm.assist_limit_percent) - kAssistLimits.begin());
    if (const auto limit = ui::Choices("limit", percents, current, {64.0F, 32.0F}, !view.replay && !helm.assist_on)) {
        out.commands.Publish(SetAssistLimit{.percent = kAssistLimits.at(*limit)});
    }
}

void DrawController(const ControllerView& controller, Controls& controls) {
    static const std::vector<std::string> kSides = {"Left stick", "Right stick"};
    Row("Connected", controller.name);
    ui::Paragraph("Forward and back is on the:", ui::Quiet());
    if (const auto side = ui::Choices("side", kSides, static_cast<std::size_t>(controller.drives), {96.0F, 32.0F})) {
        controls.Drive(static_cast<Side>(*side));
    }
    ui::Hint("Rise and dive is on the other one. Both turn the rover. On its own handset, forward and back is on the "
             "right stick.");
}

void DrawMotors(const View& view) {
    const BoardReports& board = view.rover->board;
    for (std::size_t i = 0; i < kMotorNames.size(); ++i) {
        const std::optional<MotorReadout> motor = Current(board.motors.at(i), view.now);
        Row(std::format("Motor, {}", kMotorNames.at(i)), motor ? std::format("{} rpm", motor->rpm) : kNone);
    }
    const std::optional<Battery> battery = Current(board.battery, view.now);
    Row("Battery", battery ? Optional(battery->volts, "V") + " · " + Optional(battery->amps, "A") : kNone);
}

void DrawAttitude(const View& view) {
    const BoardReports& board = view.rover->board;
    const std::optional<Attitude> attitude = Current(board.attitude, view.now);
    Row("Heading",
        attitude ? std::format("{:.1f}°, {:+.1f}°/s", Degrees(attitude->yaw_rad), Degrees(attitude->yaw_rate_rad_s))
                 : kNone);
    ui::Hint("Worked out by the rover's own board. Nobody has checked yet where its zero points to.");
    Row("Its depth hold", !board.depth_hold ? kNone : *board.depth_hold ? "On" : "Off");
    ui::Hint("The handset can switch it on. This app does not use it.");
}

// ---- Recording ----------------------------------------------------------------------------

void DrawCoverage(const CoverageView& coverage) {
    Row("Training windows", std::format("{}, {} with movement", coverage.windows, coverage.active_windows));
    ui::Hint("Pieces of 8 seconds in which nothing is missing. In those with movement a stick was moved too.");
    Row("Forward", MinutesAndSeconds(coverage.forward));
    Row("Forward and left", MinutesAndSeconds(coverage.left));
    Row("Forward and right", MinutesAndSeconds(coverage.right));
    Row("Marks", std::to_string(coverage.marks));
    Row("Marks named Sync", std::to_string(coverage.syncs));
    if (coverage.alerts > 0) {
        Row("Interruptions", std::to_string(coverage.alerts));
        ui::Paragraph(coverage.alert_detail, ui::Quiet());
    }
    if (!coverage.waiting.empty()) {
        ui::Paragraph(coverage.waiting, {.size = 14.0F, .color = ui::Colors().caution.ink});
    }
}

void DrawRecorder(const View& view, Dialogs& dialogs) {
    const RecorderState& recorder = *view.recorder;
    if (const auto& dive = recorder.active) {
        Row("Video", std::format("{:.0f} MB", static_cast<double>(dive->video_bytes) / 1e6));
        Row("Motion measurements", std::to_string(dive->imu_messages));
        DrawCoverage(dive->coverage);
    }
    if (recorder.free_bytes) {
        Row("Free on the disk", std::format("{:.0f} GB", static_cast<double>(*recorder.free_bytes) / 1e9));
    }
    ui::Paragraph(recorder.folder.string(), ui::Quiet());
    if (ui::Button("Another folder…")) {
        dialogs.ChooseFolder(recorder.folder);
    }
}

void DrawLichtblick(const LichtblickState& state) {
    if (!state.error.empty()) {
        ui::Paragraph(state.error, {.size = 14.0F, .color = ui::Colors().caution.ink});
    }
    if (!state.address.empty()) {
        Row("Address", state.address);
        Row("Watching now", std::to_string(state.viewers));
        ui::Paragraph("In Lichtblick, open a connection of the type Foxglove WebSocket to this address.", ui::Quiet());
    }
}

// ---- Sensors and messages --------------------------------------------------------------------

void DrawImu(const ImuReadout& imu, Time now) {
    const auto axes = [](const Vector3& values) {
        std::string text;
        for (const std::optional<float>& value : values) {
            text += (text.empty() ? "" : "  ") + (value ? std::format("{:.2f}", *value) : kNone);
        }
        return text;
    };
    Row("Last one", Ago(imu.at, now));
    Row("Received", std::to_string(imu.count));
    Row("Per second, by the rover's clock", Optional(imu.source_hz, "Hz"));
    Row("Per second, as they arrive", Optional(imu.arrival_hz, "Hz"));
    Row("With six new values", Optional(imu.fresh_hz, "Hz"));
    Row("Gaps", std::to_string(imu.source_gaps));
    Row("Acceleration, m/s²", axes(imu.acceleration));
    Row("Turning, rad/s", axes(imu.angular_velocity));
    Row("Magnetic field, gauss", axes(imu.magnetic_field));
}

void DrawConnection(const View& view, Dialogs& dialogs) {
    const RoverState& rover = *view.rover;
    ui::Paragraph(rover.status, {.size = 14.0F});
    if (!view.rover_info->interface.empty()) {
        Row("Network adapter", view.rover_info->interface);
    }
    Row("Last data", Ago(rover.last_byte, view.now));
    Row("Received", std::format("{:.1f} MB", static_cast<double>(rover.bytes) / 1e6));
    if (const VideoFrame* picture = view.picture.get()) {
        Row("Picture", std::format("{} × {}, number {}", picture->width, picture->height, picture->id));
    }
    if (!view.replay && ui::Button("Check network", !dialogs.checking())) {
        dialogs.CheckNetwork();
    }
}

}  // namespace

void DrawDetails(const View& view, Outbox& out, Dialogs& dialogs, Controls& controls) {
    const WhileFree scope(dialogs);
    if (ui::Section("Steering", /*open_at_first=*/true)) {
        DrawSticks(view, out);
        if (!view.helm->policy.empty()) {
            DrawPolicyLimit(view, out);
        }
    }
    if (view.controller.connected && ui::Section("Controller", true)) {
        DrawController(view.controller, controls);
    }
    if (ui::Section("Rover", true)) {
        DrawMotors(view);
        DrawAttitude(view);
    }
    if (view.recorder && ui::Section("Recording", true)) {
        DrawRecorder(view, dialogs);
    }
    if (view.lichtblick && *view.lichtblick != LichtblickState() && ui::Section("Live view in Lichtblick", false)) {
        DrawLichtblick(*view.lichtblick);
    }
    if (ui::Section("Connection", false)) {
        DrawConnection(view, dialogs);
    }
    if (ui::Section("Motion sensors", false)) {
        DrawImu(view.rover->imu, view.now);
    }
    if (ui::Section("MAVLink messages", false)) {
        for (const auto& [id, count] : view.rover->message_counts) {
            Row(std::format("Number {}", id), std::format("{} received", count));
        }
    }
}

}  // namespace xiaobots::powerray
