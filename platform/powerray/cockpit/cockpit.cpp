#include "platform/powerray/cockpit/cockpit.hpp"

#include <chrono>
#include <utility>

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/camera_view.hpp"
#include "platform/powerray/cockpit/telemetry_panel.hpp"
#include "platform/powerray/cockpit/ui.hpp"

namespace xiaobots::powerray {
namespace {

using runtime::Need;

constexpr Time kFramePeriod = std::chrono::milliseconds(25);
constexpr float kSidePanelWidth = 293.0F;

/// The newest message, or an empty one before the first has arrived.
template <class T>
runtime::MessagePtr<T> NewestOf(const runtime::Latest<T>& input) {
    auto message = input.Get();
    return message ? message : std::make_shared<const T>();
}

}  // namespace

Cockpit::Cockpit(runtime::Setup& setup, OpenWindow open_window)
    : picture_(setup.ports, "camera_frame"),
      camera_(setup.ports, "camera_status"),
      camera_info_(setup.ports, "camera_info"),
      rover_info_(setup.ports, "rover_info"),
      rover_(setup.ports, "rover"),
      helm_(setup.ports, "helm"),
      recorder_(setup.ports, "recorder", Need::Optional),
      journal_(setup.ports, "journal", Need::Optional),
      proposal_(setup.ports, "proposal", Need::Optional),
      lichtblick_(setup.ports, "lichtblick", Need::Optional),
      out_(setup.ports),
      title_(setup.settings.Get<std::string>("title", "")),
      open_window_(std::move(open_window)),
      stop_(setup.stop),
      toolbar_(title_) {}

void Cockpit::Start(Time) { window_ = open_window_("PowerRay " + title_); }

void Cockpit::Stop(Time) { window_.reset(); }

void Cockpit::Step(Time now) {
    if (now < next_frame_) {
        return;  // Woken by a message. The next frame shows it.
    }
    next_frame_ = now + kFramePeriod;
    const Window::Input input = window_->BeginFrame(now);
    Draw(CollectView(now, input));
    window_->EndFrame();
    if (input.close_requested) {
        stop_.request_stop();
    }
}

View Cockpit::CollectView(Time now, const Window::Input& input) const {
    return {.now = now,
            .focused = input.focused,
            .closing = input.close_requested,
            .camera = NewestOf(camera_),
            .rover_info = NewestOf(rover_info_),
            .rover = NewestOf(rover_),
            .helm = NewestOf(helm_),
            .picture = picture_.Get(),
            .recorder = recorder_.connected() ? NewestOf(recorder_) : nullptr,
            .journal = journal_.Get(),
            .proposal = proposal_.Get(),
            .lichtblick = lichtblick_.Get()};
}

void Cockpit::Draw(const View& view) {
    if (view.picture && view.picture != uploaded_) {
        texture_ = window_->Upload(*view.picture);
        uploaded_ = view.picture;
    }

    // From the edges to the middle. The camera gets what is left.
    const ImVec2 screen = ImGui::GetIO().DisplaySize;
    float top = 0.0F;
    float bottom = screen.y;
    const float middle = screen.x - kSidePanelWidth;
    {
        const ui::Panel panel("toolbar", {.corner = {0.0F, 0.0F}, .size = {screen.x, 0.0F}});
        toolbar_.Draw(view, out_, recording_, checks_, motors_.asking());
        top += panel.height();
    }
    if (view.recorder) {
        recording_.DrawDialogs(view, out_);
        const ui::Panel panel("recording", {.corner = {0.0F, bottom}, .size = {screen.x, 0.0F}, .from_bottom = true});
        recording_.Draw(view, out_, checks_, motors_.asking());
        bottom -= panel.height();
    }
    {
        const ui::Panel panel("rover", {.corner = {middle, top}, .size = {kSidePanelWidth, bottom - top}});
        motors_.Draw(view, out_, recording_.editing());
        ImGui::Separator();
        DrawTelemetry(view);
    }
    motors_.DrawQuestion(view, out_);
    if (out_.commands.connected()) {
        const ui::Panel panel(
            "pilot",
            {.corner = {0.0F, bottom}, .size = {middle, 0.0F}, .from_bottom = true, .padding = {10.0F, 10.0F}});
        pilot_.Draw(view, out_, recording_.editing(), motors_.asking());
        bottom -= panel.height();
    }
    {
        const ui::Panel panel("camera", {.corner = {0.0F, top}, .size = {middle, bottom - top}, .fill = ui::kBase});
        DrawCamera(view, texture_);
    }
    checks_.DrawReport(view);
}

}  // namespace xiaobots::powerray
