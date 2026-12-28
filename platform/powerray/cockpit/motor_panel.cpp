#include "platform/powerray/cockpit/motor_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string>
#include <utility>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

std::string WaterReport(const MotorView& motors, Time now) {
    if (!motors.in_water) {
        return "No water report on this connection.";
    }
    return std::format("Last water report · {} · {:.0f} s ago", motors.in_water->value ? "wet" : "dry",
                       std::floor(SecondsSince(motors.in_water->at, now)));
}

}  // namespace

void MotorPanel::Draw(const View& view, Outbox& out, bool editing) {
    const MotorView& motors = view.helm->motors;
    const std::uint64_t generation = view.helm->generation;

    ui::Text("Motors", ui::kHeading);
    const bool may_move = motors.motion_permitted || motors.pending;
    ui::StatusOnRight(motors.label, may_move ? ui::kAmber : motors.locked == true ? ui::kSea : ui::kMuted);

    if (out.commands.connected()) {
        if (ui::Button("Lock motors", motors.can_lock)) {
            asked_generation_.reset();
            out.commands.Publish(RequestMotors{.generation = generation, .locked = true});
        }
        ui::Beside();
        if (ui::Button("Unlock motors…", motors.can_unlock && !editing)) {
            asked_generation_ = generation;
            just_asked_ = true;
            out.events.Publish({view.now, UnlockIntent{.generation = generation}});
        }
    }

    ui::Paragraph(WaterReport(motors, view.now), ui::kCaption);
    if (!motors.note.empty()) {
        ui::Paragraph(motors.note, ui::kCaption);
    } else if (motors.pending) {
        ui::Paragraph("Awaiting motor status…", ui::kCaption);
    }
    const bool recording = view.recorder && view.recorder->active;
    if (view.recorder && motors.motion_permitted && motors.locked != false && !recording) {
        ui::Paragraph("For video on this dive, click Record locally.", ui::kCaption);
    }
    if (const auto& refusal = view.helm->motor_refusal; refusal && refusal->generation == generation) {
        ui::Paragraph(refusal->text, {.color = ui::kAmber});
    }
}

void MotorPanel::DrawQuestion(const View& view, Outbox& out) {
    const bool just_asked = std::exchange(just_asked_, false);
    if (!asking()) {
        return;
    }
    // Enter and Space say no: only a deliberate click unlocks the motors.
    constexpr std::array kNo = {ImGuiKey_Escape, ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space};
    const bool no = std::ranges::any_of(kNo, [](ImGuiKey key) { return ImGui::IsKeyPressed(key, false); });
    if (no || !view.helm->motors.can_unlock || asked_generation_ != view.helm->generation) {
        asked_generation_.reset();
        return;
    }
    const ui::Dialog dialog(view.rover_info->simulated ? "Simulate motor unlock?" : "Unlock motors?",
                            {.width = 420.0F});
    ui::Paragraph("Confirm the PowerRay is submerged and everyone is clear of the thrusters.");
    if (view.recorder && !view.recorder->error.empty()) {
        ui::Paragraph(view.recorder->error, {.color = ui::kAmber});
    }
    if (ui::Button("Cancel")) {
        asked_generation_.reset();
    }
    ui::Beside();
    if (ui::Button("Confirm and unlock", !just_asked)) {
        out.commands.Publish(RequestMotors{.generation = view.helm->generation, .locked = false});
        asked_generation_.reset();
    }
}

}  // namespace xiaobots::powerray
