#include "platform/powerray/cockpit/camera_view.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <string>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kLive = 1s;
constexpr float kSmallestHeight = 100.0F;
constexpr float kRounding = 4.0F;
constexpr ImVec4 kBackground = ui::Rgb(7, 12, 15);
constexpr ImVec4 kShade = {0.0F, 0.0F, 0.0F, 0.63F};

std::string MessageFor(const View& view) {
    if (view.picture) {
        return "Feed stalled · last frame";
    }
    return view.camera->text == CameraStatus{}.text ? "Connecting to camera…" : view.camera->text;
}

}  // namespace

void DrawCamera(const View& view, ImTextureID picture) {
    const VideoFrame* frame = view.picture.get();
    const bool live = frame != nullptr && view.now - frame->at < kLive;
    ui::Text("Forward camera", ui::kHeading);
    ui::StatusOnRight(live               ? "Live"
                      : frame != nullptr ? "Feed stalled"
                                         : "Waiting for video",
                      live ? ui::kSea : ui::kAmber);

    const ImVec2 space = ImGui::GetContentRegionAvail();
    const float footer = ui::kCaption.size + ImGui::GetStyle().ItemSpacing.y;
    const ImVec2 size(space.x, std::max(kSmallestHeight, space.y - footer));
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    ImDrawList& canvas = *ImGui::GetWindowDrawList();
    canvas.AddRectFilled(corner, corner + size, ImGui::GetColorU32(kBackground), kRounding);
    if (frame != nullptr) {
        const ImVec2 original(static_cast<float>(frame->width), static_cast<float>(frame->height));
        const ImVec2 fitted = original * std::min(size.x / original.x, size.y / original.y);
        const ImVec2 margin = (size - fitted) / 2.0F;
        canvas.AddImage(picture, corner + margin, corner + margin + fitted);
    }
    if (!live) {
        canvas.AddRectFilled(corner, corner + size, ImGui::GetColorU32(kShade), kRounding);
        ui::TextInMiddle(MessageFor(view), corner, size, {.size = 18.0F});
    }
    ImGui::Dummy(size);

    if (frame == nullptr) {
        ui::Text("H.264 preview", ui::kCaption);
        return;
    }
    ui::Text(std::format("{} × {}   ·   {} frames", frame->width, frame->height, frame->id), ui::kCaption);
    const std::string age = std::format("Last frame {:.0f} ms ago", SecondsSince(frame->at, view.now) * 1000.0);
    ui::BesideRight(ui::Width(age, ui::kCaption));
    ui::Text(age, ui::kCaption);
}

}  // namespace xiaobots::powerray
