#include "platform/powerray/cockpit/sticks.hpp"

#include <algorithm>
#include <cmath>

#include "platform/powerray/cockpit/controller.hpp"
#include "platform/powerray/cockpit/ui.hpp"

namespace xiaobots::powerray {
namespace {

/// A stick from above.
void DrawStick(const Thumbstick& stick, ImVec2 middle, float radius, bool usable) {
    constexpr float kKnob = 10.0F;
    constexpr float kEdge = 3.0F;
    const ui::Palette& palette = ui::Colors();
    ImDrawList& canvas = *ImGui::GetWindowDrawList();
    if (usable) {
        canvas.AddCircleFilled(middle, radius, ImGui::GetColorU32(palette.button));
    }
    canvas.AddCircle(middle, radius - 1.0F, ImGui::GetColorU32(palette.line), 0, 1.5F);
    ImVec2 place(static_cast<float>(stick.x), static_cast<float>(-stick.y));
    place /= std::max(1.0F, std::hypot(place.x, place.y));
    const bool pushed = stick != Thumbstick();
    canvas.AddCircleFilled(middle + place * (radius - kKnob - kEdge), kKnob,
                           ImGui::GetColorU32(pushed ? palette.chosen.fill : palette.quiet));
}

}  // namespace

void DrawSticks(const View& view, ImVec2 corner, ImVec2 size, bool usable) {
    constexpr float kGap = 6.0F;
    constexpr ImVec2 kLamp = {52.0F, 17.0F};
    const float radius = size.y / 2.0F;
    const Axes& axes = view.helm->axes;
    const auto draw = [&](Side side, const Thumbstick& stick, float x) {
        DrawStick(stick, {x + radius, corner.y + radius}, radius, usable);
        const bool drives = side == view.controller.drives;
        const double along = drives ? axes.forward : axes.up;
        const auto lamp = [&](int line, const char* text, bool lit) {
            const float y = corner.y + static_cast<float>(line) * (size.y - kLamp.y) / 2.0F;
            ui::Lamp(text, lit, {x + 2.0F * radius + kGap, y}, kLamp);
        };
        lamp(0, drives ? "Forward" : "Rise", along > 0.0);
        lamp(1, drives ? "Back" : "Dive", along < 0.0);
        lamp(2, "Turn", axes.right != 0.0 && stick.x != 0.0);
    };
    draw(Side::kLeft, view.controller.left, corner.x);
    draw(Side::kRight, view.controller.right, corner.x + size.x - 2.0F * radius - kGap - kLamp.x);
}

}  // namespace xiaobots::powerray
