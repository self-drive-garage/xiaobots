#include "platform/powerray/cockpit/pilot_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <span>
#include <string>

#include "platform/powerray/cockpit/ui.hpp"

namespace xiaobots::powerray {

/// What holds for the whole panel in one frame.
struct PilotPanel::Moment {
    bool enabled = false;   // laptop controls are on
    bool can_move = false;  // and the motors are unlocked
    bool keys_up = false;   // no movement key is down
    bool blocked = false;   // the operator is busy with something else
    bool stopping = false;  // the operator just pressed "Stop & release"
};

namespace {

struct Direction {
    ImGuiKey key;
    const char* label;
};
// Seen from the rover. Left and right turn its bow, because it cannot move sideways.
constexpr std::array<Direction, 6> kDirections = {{{ImGuiKey_W, "Forward  W"},
                                                   {ImGuiKey_A, "Turn left  A"},
                                                   {ImGuiKey_R, "Rise  R"},
                                                   {ImGuiKey_S, "Reverse  S"},
                                                   {ImGuiKey_D, "Turn right  D"},
                                                   {ImGuiKey_F, "Dive  F"}}};
constexpr std::size_t kButtonsPerRow = 3;
constexpr float kButtonHeight = 25.0F;

/// The name of the policy that comes with this app. Another one is shown by its own name.
constexpr const char* kHeadingHold = "heading_hold";

Axes ToAxes(const std::array<bool, 6>& held) {
    const auto axis = [&](std::size_t plus, std::size_t minus) { return int{held.at(plus)} - int{held.at(minus)}; };
    return {.forward = axis(0, 3), .right = axis(4, 1), .up = axis(2, 5)};
}

std::array<bool, 6> ToDirections(const Axes& axes) {
    return {axes.forward > 0, axes.right < 0, axes.up > 0, axes.forward < 0, axes.right > 0, axes.up < 0};
}

/// A name and a small button for each value, in the current line. Returns the clicked value.
std::optional<int> Choose(const char* name, std::span<const int> percents, int current, bool enabled) {
    constexpr float kGap = 4.0F;
    std::optional<int> chosen;
    ImGui::AlignTextToFramePadding();
    ui::Text(name, ui::kCaption);
    ui::Beside();
    ImGui::PushID(name);
    ImGui::BeginGroup();
    for (const int percent : percents) {
        if (percent != percents.front()) {
            ImGui::SameLine(0.0F, kGap);
        }
        if (ui::Choice(std::format("{}%", percent).c_str(), percent == current, enabled)) {
            chosen = percent;
        }
    }
    ImGui::EndGroup();
    ImGui::PopID();
    return chosen;
}

std::string PolicyName(const HelmState& helm) {
    return helm.policy == kHeadingHold ? "Hold heading" : std::format("Let {} steer", helm.policy);
}

}  // namespace

void PilotPanel::Draw(const View& view, Outbox& out, bool editing, bool asking) {
    const HelmState& helm = *view.helm;
    Moment moment{.enabled = helm.enabled, .can_move = helm.enabled && helm.can_move};
    moment.keys_up = std::ranges::none_of(kDirections, [](const Direction& to) { return ImGui::IsKeyDown(to.key); });
    const bool halted = editing || (asking && moment.can_move) || !view.focused || view.closing ||
                        ImGui::GetIO().KeyMods != ImGuiMod_None || ImGui::IsKeyDown(ImGuiKey_Space) ||
                        ImGui::IsKeyDown(ImGuiKey_Escape);
    moment.blocked = halted || asking;
    if (halted && moment.enabled) {
        out.commands.Publish(ReleasePilot{});
        moment.enabled = moment.can_move = false;
    }
    if (moment.can_move && !asking) {
        centered_ = centered_ || (moment.keys_up && !ImGui::IsMouseDown(ImGuiMouseButton_Left));
    } else {
        centered_ = false;
    }

    ui::Text("Pilot controls", ui::kHeading);
    if (moment.enabled) {
        ui::BesideRight(ui::ButtonWidth("Stop & release"));
        // It acts when the mouse goes down, not only when it comes up again.
        moment.stopping = ui::Button("Stop & release") || ImGui::IsItemActivated();
    } else {
        ui::BesideRight(ui::ButtonWidth("Enable laptop controls"));
        if (ui::Button("Enable laptop controls", helm.can_enable && !moment.blocked && moment.keys_up)) {
            out.commands.Publish(EnablePilot{.generation = helm.generation});
        }
    }

    ui::Text(Advice(helm, moment), ui::kCaption);
    DrawSwitches(view, out, moment);
    DrawDirections(view, centered_ && !moment.stopping);
    DrawLimits(view, out, moment);

    if (moment.stopping) {
        out.commands.Publish(ReleasePilot{});
    } else if (moment.enabled) {
        std::array<bool, kDirectionCount> held{};
        for (std::size_t i = 0; i < held.size(); ++i) {
            held.at(i) = (centered_ && ImGui::IsKeyDown(kDirections.at(i).key)) || held_button_ == i;
        }
        out.commands.Publish(PilotInput{.at = view.now,
                                        .generation = helm.generation,
                                        .axes = ToAxes(held),
                                        .all_released = centered_ && moment.keys_up && !mouse_steers_});
    }
}

std::string PilotPanel::Advice(const HelmState& helm, const Moment& moment) const {
    if (helm.pilot_refusal && helm.pilot_refusal->generation == helm.generation) {
        return helm.pilot_refusal->text;
    }
    if (moment.enabled) {
        if (!moment.can_move) {
            return helm.motors.waiting_hint;
        }
        if (!centered_) {
            return "Release the movement keys and mouse button to start.";
        }
        if (helm.assist_on) {
            return std::format("Auto-turn up to {}% when idle · Space or Esc stops and releases.",
                               helm.assist_limit_percent);
        }
        return "Hold a button or key to move. Space or Esc stops.";
    }
    if (!helm.can_enable) {
        return "Waiting for a connection to the rover.";
    }
    if (!moment.keys_up) {
        return "Release the movement keys to enable laptop controls.";
    }
    return "Enable laptop controls to steer. Center the handset sticks.";
}

void PilotPanel::DrawSwitches(const View& view, Outbox& out, const Moment& moment) const {
    const HelmState& helm = *view.helm;
    bool light = helm.light.on;
    if (ui::Checkbox("LED lights", light, helm.light.available && !moment.blocked)) {
        out.commands.Publish(RequestLight{.generation = helm.generation, .on = light});
    }
    ui::Hint("Front lights · 100% or off. The status shows the board's latest report.");
    ui::Beside();
    const float status_start = ImGui::GetCursorPosX();
    ui::Text(helm.light.status, ui::kCaption);
    if (helm.policy.empty()) {
        return;
    }

    // Always at the same place, however long the status of the light is.
    constexpr float kStatusWidth = 124.0F;
    ImGui::SameLine(status_start + kStatusWidth);
    bool assist = helm.assist_on;
    if (ui::Checkbox(PolicyName(helm).c_str(), assist,
                     (helm.can_assist || helm.assist_on) && !moment.stopping && !moment.blocked)) {
        out.commands.Publish(SetAssist{.generation = helm.generation, .on = assist});
    }
    if (helm.policy == kHeadingHold) {
        ui::Hint(
            helm.can_assist || helm.assist_on
                ? std::format("Experimental yaw assist. Releasing movement inputs allows automatic turns up to {}%. "
                              "Space or Esc releases control. Cannot correct roll or sideways drift.",
                              helm.assist_limit_percent)
                : "Keep the ROV still for 2 seconds to calibrate. Requires fresh IMU, laptop controls and steering "
                  "permission.");
    }
    ui::Beside();
    ui::Text(helm.assist_status, ui::kCaption);
}

void PilotPanel::DrawDirections(const View& view, bool usable) {
    const std::array<bool, kDirectionCount> commanded = ToDirections(view.helm->axes);
    const float gaps = static_cast<float>(kButtonsPerRow - 1) * ImGui::GetStyle().ItemSpacing.x;
    const float width = std::floor((ImGui::GetContentRegionAvail().x - gaps) / static_cast<float>(kButtonsPerRow));
    std::optional<std::size_t> held;
    for (std::size_t i = 0; i < kDirections.size(); ++i) {
        if (i % kButtonsPerRow != 0) {
            ui::Beside();
        }
        ui::ButtonLook look{.size = {width, kButtonHeight}};
        if (usable && commanded.at(i)) {
            look.fill = ui::kSea;
        }
        ui::Button(kDirections.at(i).label, usable, look);
        // Moving away from the button ends the movement, and coming back does not start it again.
        const bool pressed = ImGui::IsItemActivated() || (ImGui::IsItemActive() && held_button_ == i);
        if (usable && pressed && ImGui::IsItemHovered()) {
            held = i;
        }
    }
    held_button_ = held;
    mouse_steers_ = usable && ImGui::IsMouseDown(ImGuiMouseButton_Left) && (mouse_steers_ || held);
}

void PilotPanel::DrawLimits(const View& view, Outbox& out, const Moment& moment) const {
    const HelmState& helm = *view.helm;
    const bool released = !moment.blocked && moment.keys_up && !mouse_steers_ && helm.axes == Axes{};
    if (const auto percent = Choose("Stick input", kStickStrengths, helm.strength_percent, released)) {
        out.commands.Publish(SetStickStrength{.percent = *percent});
    }
    if (!released) {
        ui::Hint("Release movement inputs to change stick strength.");
    }
    if (helm.policy.empty()) {
        return;
    }
    constexpr float kGap = 16.0F;
    const bool changeable = released && !helm.assist_on && !moment.stopping;
    ImGui::SameLine(0.0F, kGap);
    const char* name = helm.policy == kHeadingHold ? "Auto-turn max" : "Policy max";
    if (const auto percent = Choose(name, kAssistLimits, helm.assist_limit_percent, changeable)) {
        out.commands.Publish(SetAssistLimit{.percent = *percent});
    }
    ui::Hint(changeable
                 ? "The most that the policy may use, as a percentage of full stick. Manual steering is independent."
                 : "Switch the policy off and release movement inputs to change this limit.");
}

}  // namespace xiaobots::powerray
