#include "platform/powerray/cockpit/telemetry_panel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <numbers>
#include <optional>
#include <string>
#include <utility>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kImuFresh = 1s;
constexpr Time kRollFresh = 2s;
constexpr Time kRpmFresh = 3s;
constexpr const char* kNone = "—";

std::string OneDecimal(std::optional<double> value) { return value ? std::format("{:.1f}", *value) : kNone; }

// ---- Sticks and motors ------------------------------------------------------------------

std::string MotorSpeeds(const BoardReports& board, Time now) {
    std::optional<Time> latest;
    std::string speeds;
    for (const auto& rpm : board.motor_rpm) {
        const bool fresh = rpm && now - rpm->at < kRpmFresh;
        speeds += (speeds.empty() ? "" : " / ") + (fresh ? std::to_string(rpm->value) : kNone);
        if (rpm) {
            latest = std::max(latest.value_or(rpm->at), rpm->at);
        }
    }
    if (!latest) {
        return "No readings yet";
    }
    if (now - *latest >= kRpmFresh) {
        return std::format("Last sample {:.0f} s ago", std::floor(SecondsSince(*latest, now)));
    }
    return speeds;
}

void DrawSticks(const View& view) {
    const HelmState& helm = *view.helm;
    const BoardReports& board = view.rover->board;
    const auto reading = [&](const std::optional<StickReport>& sticks, auto describe, const char* none) {
        return sticks ? std::format("{} · {:.1f} s ago", describe(*sticks), SecondsSince(sticks->at, view.now)) : none;
    };
    ui::Paragraph("Mac sent · " + reading(helm.sent, Describe, "No stick frame sent"), ui::kCaption);
    ui::Paragraph("Rover echoed · " + reading(board.stick_echo, DescribeRaw, "No echo received"), ui::kCaption);
    if (view.proposal) {
        ui::Paragraph("Policy proposes · " + DescribeMotion(view.proposal->motion), ui::kCaption);
        ui::Hint("What the policy would do now. The rover follows only while the policy is switched on.");
    }
    ui::Paragraph("Motor RPM · " + MotorSpeeds(board, view.now), ui::kCaption);
    ui::Hint("ESC channels 0 / 1 / 2. A dash means no reading in the last 3 seconds.");

    const auto comparison = CompareSticks(helm.sent, board.stick_echo, view.now);
    const std::string title = "Stick history" + (comparison ? " · " + *comparison : "");
    if (ui::Section(title, "stick_history")) {
        ui::Paragraph("Last directional input sent · " + reading(helm.last_directional_sent, Describe, "None sent"),
                      ui::kCaption);
        ui::Paragraph("Last directional echo · " + reading(board.last_directional_echo, DescribeRaw, "None received"),
                      ui::kCaption);
        ui::Paragraph("The rover can echo stick inputs from the Mac or the handset.", ui::kCaption);
    }
}

void DrawAttitude(const View& view, bool online) {
    const BoardReports& board = view.rover->board;
    std::string roll = kNone;
    if (view.rover->connected && board.roll_rad && view.now - board.roll_rad->at < kRollFresh) {
        roll = std::format("{:+.1f}°", board.roll_rad->value * 180.0F / std::numbers::pi_v<float>);
    }
    const char* hold = !online || !board.depth_hold ? kNone : *board.depth_hold ? "On" : "Off";
    ui::Text(std::format("Roll · {}     Depth hold · {}", roll, hold));
    ui::Hint("Roll is the rover’s reported attitude. Depth hold is the mode reported by its heartbeat.");
}

// ---- Inertial sensors ---------------------------------------------------------------------

void DrawRates(const ImuReadout& imu, bool fresh) {
    const ui::Look look{.color = fresh ? ui::kSea : ui::kMuted, .size = 24.0F, .mono = true};
    ImGui::BeginTable("rates", 2);
    for (const auto& [name, rate] :
         {std::pair("Source rate", imu.source_hz), std::pair("Arrival rate", imu.arrival_hz)}) {
        ImGui::TableNextColumn();
        ui::Text(name, ui::kCaption);
        ui::Text(OneDecimal(fresh ? rate : std::nullopt) + " Hz", look);
    }
    ImGui::EndTable();
}

void DrawAxes(const ImuReadout& imu, bool fresh) {
    struct Sensor {
        const char* name;
        const char* unit;
        const Vector3& values;
        unsigned first_bit;  // of its three in the update mask
    };
    const std::array sensors = {Sensor{"Accel", "m/s²", imu.acceleration, 0},
                                Sensor{"Gyro", "rad/s", imu.angular_velocity, 3},
                                Sensor{"Mag", "gauss", imu.magnetic_field, 6}};
    ImGui::BeginTable("axes", 4);
    for (const char* column : {"", "X", "Y", "Z"}) {
        ImGui::TableNextColumn();
        ui::Text(column, ui::kCaption);
    }
    for (const Sensor& sensor : sensors) {
        ImGui::TableNextColumn();
        ui::Text(sensor.name);
        ui::Text(sensor.unit, ui::kCaption);
        for (unsigned axis = 0; axis < 3; ++axis) {
            ImGui::TableNextColumn();
            const std::optional<float> value = sensor.values.at(axis);
            const bool updated = ((imu.fields_updated.value_or(0) >> (sensor.first_bit + axis)) & 1U) != 0;
            ui::Text(value ? std::format("{:.3f}", *value) : kNone,
                     {.color = fresh && updated ? ui::kText : ui::kMuted, .mono = true});
        }
    }
    ImGui::EndTable();
}

void DrawImu(const View& view) {
    const RoverState& rover = *view.rover;
    const ImuReadout& imu = rover.imu;
    const bool fresh = rover.connected && imu.at && view.now - *imu.at < kImuFresh;
    ui::Text("IMU telemetry", ui::kHeading);
    ui::StatusOnRight(fresh              ? "Receiving"
                      : !rover.connected ? "Disconnected"
                      : imu.count == 0   ? "Waiting for IMU"
                                         : "Stale",
                      fresh ? ui::kSea : ui::kAmber);
    if (!fresh && !rover.status.empty()) {
        ui::Paragraph(rover.status, ui::kCaption);
    }
    DrawRates(imu, fresh);
    ImGui::Separator();
    DrawAxes(imu, fresh);
    ImGui::Separator();

    const auto row = [](const char* name, const std::string& value) {
        constexpr ui::Look kValue{.mono = true};
        ui::Text(name, ui::kCaption);
        ui::BesideRight(ui::Width(value, kValue));
        ui::Text(value, kValue);
    };
    row("IMU messages", std::to_string(imu.count));
    row("Last IMU arrival", imu.at ? std::format("{:.2f} s ago", SecondsSince(*imu.at, view.now)) : kNone);
    row("Six axes updated", OneDecimal(fresh ? imu.fresh_hz : std::nullopt) + " Hz");
    row("Update mask", imu.fields_updated ? std::format("{:#06x}", *imu.fields_updated) : kNone);
    row("Source clock gaps", std::to_string(imu.source_gaps));

    if (ui::Section("MAVLink details", "mavlink")) {
        ui::Text(std::format("{} wire bytes", rover.bytes));
        if (rover.last_byte) {
            ui::Text(std::format("Last TCP data {:.2f} s ago", SecondsSince(*rover.last_byte, view.now)));
        }
        if (imu.source_us) {
            ui::Text(std::format("IMU source time {} µs", *imu.source_us));
        }
        for (const auto& [id, count] : rover.message_counts) {
            ui::Text(std::format("Message {}   ·   {} received", id, count));
        }
    }
}

}  // namespace

void DrawTelemetry(const View& view) {
    // The scroll bar has its place in the panel's margin, so that nothing moves when it appears.
    constexpr float kMargin = 8.0F;
    const float width = ImGui::GetContentRegionAvail().x;
    ImGui::SetNextWindowContentSize({width, 0.0F});
    ImGui::BeginChild("telemetry", {width + kMargin, 0.0F});
    const bool online = Online(*view.rover, view.now);
    if (online) {
        DrawSticks(view);
        ImGui::Separator();
    }
    DrawAttitude(view, online);
    DrawImu(view);
    ImGui::EndChild();
}

}  // namespace xiaobots::powerray
