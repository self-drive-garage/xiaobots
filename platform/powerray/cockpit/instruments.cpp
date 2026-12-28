#include "platform/powerray/cockpit/instruments.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <optional>
#include <string>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

constexpr float kRounding = 8.0F;
constexpr float kFeetPerMeter = 3.28084F;
constexpr const char* kNone = "–";

ImDrawList& Canvas() { return *ImGui::GetWindowDrawList(); }
ImU32 Packed(const ImVec4& color) { return ImGui::GetColorU32(color); }

/// From 0 to 359.
int CompassNumber(float degrees) {
    const auto whole = static_cast<int>(std::lround(degrees)) % 360;
    return whole < 0 ? whole + 360 : whole;
}

}  // namespace

void DrawHeading(const View& view, ImVec2 corner, ImVec2 size) {
    constexpr float kPixelsPerDegree = 2.4F;
    constexpr int kTickEvery = 10;
    constexpr int kNumberEvery = 30;
    constexpr float kNumberSize = 12.0F;
    constexpr float kNumberGap = 4.0F;
    constexpr float kBoxWidth = 50.0F;
    const ui::Palette& palette = ui::Colors();
    ImDrawList& canvas = Canvas();
    const ImVec2 end = corner + size;
    const float middle = corner.x + size.x / 2.0F;
    canvas.AddRectFilled(corner, end, Packed(palette.button), kRounding);
    const std::optional<Attitude> attitude = Current(view.rover->board.attitude, view.now);
    if (!attitude) {
        ui::TextAt((corner + end) / 2.0F, {0.5F, 0.5F}, "No heading", ui::Quiet());
        return;
    }
    const float heading = Degrees(attitude->yaw_rad);
    ui::PlaceAt(corner);
    ImGui::Dummy(size);
    ui::Hint("Which way the rover looks, as its own board works it out. Nobody has checked yet whether 0° is north.");

    canvas.PushClipRect(corner, end, /*intersect_with_current_clip_rect=*/true);
    const float reach = size.x / 2.0F / kPixelsPerDegree;
    for (int tick = static_cast<int>(std::ceil((heading - reach) / kTickEvery)) * kTickEvery;
         static_cast<float>(tick) <= heading + reach; tick += kTickEvery) {
        const float x = middle + (static_cast<float>(tick) - heading) * kPixelsPerDegree;
        const bool numbered = tick % kNumberEvery == 0;
        canvas.AddLineV(x, end.y - (numbered ? 10.0F : 6.0F), end.y, Packed(palette.quiet), 1.5F);
        if (!numbered) {
            continue;
        }
        const std::string number = std::to_string(CompassNumber(static_cast<float>(tick)));
        const float half = ui::SizeOf(number, {.size = kNumberSize}).x / 2.0F + kNumberGap;
        // Half a number would be misread.
        const bool beside_box = std::abs(x - middle) >= half + kBoxWidth / 2.0F;
        if (beside_box && x - half >= corner.x && x + half <= end.x) {
            canvas.AddText(nullptr, kNumberSize, {x - half + kNumberGap, corner.y + 6.0F}, Packed(palette.quiet),
                           number.c_str());
        }
    }
    if (view.helm->assist_on && view.proposal && view.proposal->error_deg) {
        const float target = std::clamp(-*view.proposal->error_deg, -reach, reach);
        const float x = middle + target * kPixelsPerDegree;
        canvas.AddTriangleFilled({x - 7.0F, end.y}, {x + 7.0F, end.y}, {x, end.y - 11.0F}, Packed(palette.chosen.fill));
    }
    const ImVec2 box(kBoxWidth, size.y - 12.0F);
    canvas.AddRectFilled({middle - box.x / 2.0F, corner.y}, {middle + box.x / 2.0F, corner.y + box.y},
                         Packed(palette.text), kRounding);
    ui::TextAt({middle, corner.y + box.y / 2.0F}, {0.5F, 0.5F}, std::format("{}°", CompassNumber(heading)),
               {.size = 16.0F, .color = palette.panel});
    canvas.PopClipRect();
}

void DrawDepth(const View& view, ImVec2 corner) {
    Canvas().AddRectFilled(corner, corner + kDepthSize, Packed(ui::kPlate), kRounding);
    const float middle = corner.x + kDepthSize.x / 2.0F;
    const std::optional<float> measured = Current(view.rover->board.depth_m, view.now);
    // It is a few centimeters off, so at the surface it can be above the water.
    const std::optional<float> depth = measured.transform([](float meters) { return std::max(0.0F, meters); });
    ui::TextAt({middle, corner.y + 7.0F}, {0.5F, 0.0F}, "Depth", {.size = 12.0F, .color = ui::kOnPlate});
    ui::TextAt({middle, corner.y + 20.0F}, {0.5F, 0.0F}, depth ? std::format("{:.1f} m", *depth) : kNone,
               {.size = 32.0F, .color = ui::kOnPlate});
    if (depth) {
        ui::TextAt({middle, corner.y + 55.0F}, {0.5F, 0.0F}, std::format("{:.0f} ft", *depth * kFeetPerMeter),
                   {.size = 13.0F, .color = ui::kOnPlate});
    }
}

void DrawTilt(const View& view, ImVec2 corner) {
    constexpr float kRadius = 42.0F;
    constexpr float kFullPitch = std::numbers::pi_v<float> / 3.0F;  // moves the horizon to the edge
    constexpr ImVec4 kAbove = ui::Rgb(108, 172, 214);
    constexpr ImVec4 kBelow = ui::Rgb(38, 66, 84);
    constexpr ImVec4 kRover = ui::Rgb(255, 205, 84);
    ImDrawList& canvas = Canvas();
    canvas.AddRectFilled(corner, corner + kTiltSize, Packed(ui::kPlate), kRounding);
    const ImVec2 middle = corner + ImVec2(kTiltSize.x / 2.0F, kRadius + 9.0F);
    const std::optional<Attitude> attitude = Current(view.rover->board.attitude, view.now);

    const auto line = [&](float y, const char* name, const std::string& value) {
        const float x = corner.x + 10.0F;
        ui::TextAt({x, corner.y + y}, {0.0F, 0.0F}, name, {.size = 13.0F, .color = ui::kOnPlate});
        ui::TextAt({corner.x + kTiltSize.x - 10.0F, corner.y + y}, {1.0F, 0.0F}, value,
                   {.size = 13.0F, .color = ui::kOnPlate});
    };
    line(103.0F, "Roll", attitude ? DescribeRoll(*attitude) : kNone);
    line(121.0F, "Nose", attitude ? DescribePitch(*attitude) : kNone);
    if (!attitude) {
        canvas.AddCircle(middle, kRadius, Packed(ui::kOnPlate), 0, 1.5F);
        return;
    }

    // With the right side down, the horizon rises on the right.
    const float roll = attitude->roll_rad;
    const ImVec2 down(std::sin(roll), std::cos(roll));
    const float shift = std::clamp(attitude->pitch_rad / kFullPitch, -0.95F, 0.95F);
    const float half_angle = std::acos(shift);
    const float down_angle = std::atan2(down.y, down.x);
    canvas.AddCircleFilled(middle, kRadius, Packed(kAbove));
    canvas.PathArcTo(middle, kRadius, down_angle - half_angle, down_angle + half_angle);
    canvas.PathFillConvex(Packed(kBelow));
    canvas.AddCircle(middle, kRadius, Packed(ui::kOnPlate), 0, 1.5F);
    for (const float side : {-1.0F, 1.0F}) {
        canvas.AddLine(middle + ImVec2(side * 9.0F, 0.0F), middle + ImVec2(side * 27.0F, 0.0F), Packed(kRover), 3.0F);
    }
    canvas.AddCircleFilled(middle, 3.5F, Packed(kRover));
}

}  // namespace xiaobots::powerray
