#include "platform/powerray/cockpit/cockpit.hpp"

#include <chrono>
#include <format>
#include <stdexcept>
#include <utility>

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/details.hpp"
#include "platform/powerray/cockpit/picture.hpp"
#include "platform/powerray/cockpit/ui.hpp"

namespace xiaobots::powerray {
namespace {

using runtime::Need;

constexpr Time kFramePeriod = std::chrono::milliseconds(25);

/// The newest message, or an empty one before the first has arrived.
template <class T>
runtime::MessagePtr<T> NewestOf(const runtime::Latest<T>& input) {
    auto message = input.Get();
    return message ? message : std::make_shared<const T>();
}

Side DriveStickFrom(runtime::Settings& settings) {
    const auto name = settings.Get<std::string>("drive_stick", "left");
    const std::optional<Side> side = SideFromName(name);
    if (!side) {
        throw std::invalid_argument(std::format("\"drive_stick\" must be left or right, not {}", name));
    }
    return *side;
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
      controls_(DriveStickFrom(setup.settings)) {}

void Cockpit::Start(Time) { window_ = open_window_("PowerRay " + title_); }

void Cockpit::Stop(Time) { window_.reset(); }

void Cockpit::Step(Time now) {
    if (now < next_frame_) {
        return;  // Woken by a message. The next frame shows it.
    }
    next_frame_ = now + kFramePeriod;
    const Window::Input input = window_->BeginFrame(now);
    View view = CollectView(now, input);
    if (!view.replay) {
        view.controller = controls_.Read(input.gamepad, out_, now);
    }
    if (input.close_requested) {
        if (view.replay || !MotorsMayBeOn(view)) {
            stop_.request_stop();
        } else {
            dialogs_.AskToLeave();
        }
    }
    Draw(view);
    window_->EndFrame();
    if (dialogs_.may_leave()) {
        stop_.request_stop();
    }
}

View Cockpit::CollectView(Time now, const Window::Input& input) const {
    return {.now = now,
            .focused = input.focused,
            .replay = !out_.commands.connected(),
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
    constexpr float kMargin = 12.0F;
    if (view.picture && view.picture != uploaded_) {
        texture_ = window_->Upload(*view.picture);
        uploaded_ = view.picture;
    }
    ui::Use(appearance_.night ? ui::kNight : ui::kDay);

    // What is drawn first lies in front. The picture gets what the others leave.
    const ImVec2 screen = ImGui::GetIO().DisplaySize;
    const float bottom = screen.y - Controls::kHeight;
    dialogs_.Draw(view, out_);
    {
        const ui::Panel panel("top", {.size = {screen.x, kTopBarHeight}});
        DrawTopBar(view, out_, appearance_);
    }
    {
        const ui::Panel panel("controls", {.position = {0.0F, bottom}, .size = {screen.x, Controls::kHeight}});
        controls_.Draw(view, out_, dialogs_);
    }
    const float right = screen.x - (appearance_.details ? kDetailsWidth : 0.0F);
    if (appearance_.details) {
        const ui::Panel panel("details", {.position = {right, kTopBarHeight},
                                          .size = {kDetailsWidth, bottom - kTopBarHeight},
                                          .padding = {16.0F, 10.0F},
                                          .scrolls = true});
        DrawDetails(view, out_, dialogs_, controls_);
    }
    if (view.recorder) {
        dive_card_.Draw(view, dialogs_, {right - kMargin, bottom - kMargin});
    }

    const ImVec2 corner(0.0F, kTopBarHeight);
    const ImVec2 size(right, bottom - kTopBarHeight);
    const ui::Panel panel("picture", {.position = corner, .size = size, .fill = ImVec4(0.0F, 0.0F, 0.0F, 1.0F)});
    const Area free = DrawPicture(view, texture_, alerts_.Update(view, controls_.pushed_in_vain(view.now)));
    if (view.recorder && view.recorder->active) {
        marks_.Draw(view, out_, {free.min.x, free.max.y}, free.max.x - free.min.x, !dialogs_.open());
    }
    if (dialogs_.open()) {
        constexpr ImVec4 kShade = {0.0F, 0.0F, 0.0F, 0.5F};
        ImGui::GetWindowDrawList()->AddRectFilled(corner, corner + size, ImGui::GetColorU32(kShade));
    }
}

}  // namespace xiaobots::powerray
