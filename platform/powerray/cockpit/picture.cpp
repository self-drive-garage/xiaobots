#include "platform/powerray/cockpit/picture.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <optional>
#include <string>

#include "platform/powerray/cockpit/instruments.hpp"
#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

constexpr float kMargin = 12.0F;
constexpr float kRounding = 8.0F;
constexpr ImVec4 kShade = {0.0F, 0.0F, 0.0F, 0.55F};

ImDrawList& Canvas() { return *ImGui::GetWindowDrawList(); }

/// How far from the edge of the panel something goes that is `needed` wide. A picture with
/// another shape than the panel leaves black bars. What fits into such a bar goes there, and
/// everything else onto the picture, so that nothing lies across its edge.
float Inset(float bar, float needed) { return bar >= needed + 2.0F * kMargin ? kMargin : bar + kMargin; }

/// Why there is no live picture, or nothing.
std::optional<std::string> WhyNoPicture(const View& view) {
    if (PictureIsLive(view)) {
        return std::nullopt;
    }
    if (view.picture) {
        return std::format("The picture stopped {:.0f} s ago", std::floor(SecondsSince(view.picture->at, view.now)));
    }
    return view.camera->text == CameraStatus{}.text ? "Connecting to the camera…" : view.camera->text;
}

/// What a policy does while it steers. It has its own place, so that nothing else moves.
void DrawPolicy(const View& view, ImVec2 top) {
    constexpr ui::Look kLook{.size = 15.0F, .color = ui::kOnPlate};
    const std::string text = DescribePolicy(view.helm->policy).name + ": " + view.helm->assist_status;
    const ImVec2 size = ui::SizeOf(text, kLook) + ImVec2(28.0F, 12.0F);
    const ImVec2 corner = top - ImVec2(size.x / 2.0F, 0.0F);
    Canvas().AddRectFilled(corner, corner + size, ImGui::GetColorU32(ui::kPlate), kRounding);
    ui::TextAt(corner + size / 2.0F, {0.5F, 0.5F}, text, kLook);
}

/// Returns its height.
float DrawAlert(const Alert& alert, ImVec2 top, float width) {
    constexpr float kSymbol = 18.0F;
    constexpr ImVec2 kPadding = {14.0F, 8.0F};
    const ui::Tone tone = ui::Colors().Of(alert.level);
    const ui::Look look{.size = 15.0F, .color = tone.text};
    const float text_width = width - 2.0F * kPadding.x - kSymbol - 10.0F;
    const ImVec2 text = ui::SizeOf(alert.text, look, text_width);
    const ImVec2 size(text.x + width - text_width, text.y + 2.0F * kPadding.y);
    const ImVec2 corner = top - ImVec2(size.x / 2.0F, 0.0F);
    Canvas().AddRectFilled(corner, corner + size, ImGui::GetColorU32(tone.fill), kRounding);
    ui::Draw(alert.level == Level::kNeutral ? ui::Symbol::kPlay : ui::Symbol::kWarning,
             corner + ImVec2(kPadding.x + kSymbol / 2.0F, size.y / 2.0F), kSymbol, tone.text);
    ui::TextAt(corner + ImVec2(kPadding.x + kSymbol + 10.0F, kPadding.y), {}, alert.text, look, text_width);
    return size.y;
}

}  // namespace

Area DrawPicture(const View& view, ImTextureID picture, const std::vector<Alert>& alerts) {
    constexpr std::size_t kMostAlerts = 3;
    constexpr float kPolicyHeight = 38.0F;
    constexpr float kMarksHeight = 40.0F;
    constexpr float kWideEnough = 420.0F;  // for an alert
    constexpr float kHighEnough = 330.0F;  // for the instruments and two lines of marks
    const ImVec2 corner = ImGui::GetWindowPos();
    const ImVec2 size = ImGui::GetWindowSize();
    const ImVec2 end = corner + size;
    ImDrawList& canvas = Canvas();
    ImVec2 bars;  // the black bars on each side, and above and below
    if (const VideoFrame* frame = view.picture.get()) {
        const ImVec2 original(static_cast<float>(frame->width), static_cast<float>(frame->height));
        const ImVec2 fitted = original * std::min(size.x / original.x, size.y / original.y);
        bars = (size - fitted) / 2.0F;
        canvas.AddImage(picture, corner + bars, end - bars);
        if (fitted.y < kHighEnough) {
            bars.y = 0.0F;  // Rather across the edge than on top of each other.
        }
    }
    const std::optional<std::string> problem = WhyNoPicture(view);
    if (problem && view.picture) {
        canvas.AddRectFilled(corner, end, ImGui::GetColorU32(kShade));
    }

    const ImVec2 instruments = corner + ImVec2(Inset(bars.x, kDepthSize.x), bars.y + kMargin);
    DrawDepth(view, instruments);
    DrawTilt(view, instruments + ImVec2(0.0F, kDepthSize.y + 8.0F));

    // In the middle of the picture, or beside the instruments if that is too narrow.
    const float left = instruments.x + kDepthSize.x + kMargin;
    float middle = corner.x + size.x / 2.0F;
    float width = 2.0F * (middle - left);
    if (width < kWideEnough) {
        width = end.x - kMargin - left;
        middle = left + width / 2.0F;
    }
    float y = corner.y + kMargin;
    if (view.helm->assist_on) {
        DrawPolicy(view, {middle, y});
        y += kPolicyHeight;
    }
    for (std::size_t i = 0; i < std::min(alerts.size(), kMostAlerts); ++i) {
        y += DrawAlert(alerts[i], {middle, y}, width) + 6.0F;
    }
    if (problem) {
        // Not in the middle of the picture, where the card between two dives would cover it.
        ui::TextAt({middle, std::max(y + 24.0F, corner.y + 0.28F * size.y)}, {0.5F, 0.5F}, *problem,
                   {.size = 20.0F, .color = ui::kOnPlate}, width);
    }
    return {.min = corner + bars + ImVec2(kMargin, kMargin),
            .max = end - ImVec2(bars.x + kMargin, Inset(bars.y, kMarksHeight))};
}

}  // namespace xiaobots::powerray
