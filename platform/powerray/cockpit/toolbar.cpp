#include "platform/powerray/cockpit/toolbar.hpp"

#include <chrono>
#include <format>
#include <stop_token>
#include <system_error>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kLookPeriod = 5s;
constexpr double kLowSpaceGb = 2.0;

/// Room for new files in `folder`, or where it will be created.
std::optional<std::uintmax_t> FreeBytes(std::filesystem::path folder) {
    std::error_code error;
    while (!std::filesystem::is_directory(folder, error) && folder.has_relative_path()) {
        folder = folder.parent_path();
    }
    const std::filesystem::space_info space = std::filesystem::space(folder, error);
    return error ? std::nullopt : std::optional(space.available);
}

/// Whether others are watching, and how they can.
void DrawLichtblick(const LichtblickState& state) {
    const std::string viewers = state.viewers > 0 ? std::format(" · {}", state.viewers) : "";
    ui::Text("Lichtblick" + viewers,
             {.color = state.error.empty() ? ui::kMuted : ui::kAmber, .size = ui::kCaption.size});
    ui::Hint(!state.error.empty() ? state.error
                                  : "To watch live, open a connection of the type Foxglove WebSocket to " +
                                        state.address + " in Lichtblick.");
}

}  // namespace

void Toolbar::Draw(const View& view, const Outbox& out, RecordingPanel& recording, Checks& checks, bool asking) {
    constexpr ui::Look kName{.size = 28.0F};
    constexpr ui::Look kMode{.color = ui::kMuted, .size = 19.0F};
    ui::Text("PowerRay", kName);
    ui::Beside(kName.size);
    ui::Text(title_, kMode);

    if (view.recorder) {
        ui::Beside(kName.size);
        if (ui::Button("Dive setup…", !view.recorder->active && !recording.editing() && !asking)) {
            recording.OpenDiveSetup(*view.recorder);
        }
        ui::Hint("Set site, dive group and conditions before recording. Editing releases pilot controls.");
    }
    const bool replay = !out.commands.connected();
    if (!replay) {
        ui::Beside(kName.size);
        checks.DrawNetworkButton();
    }
    if (view.recorder) {
        ui::Beside(kName.size);
        DrawFreeSpace(view.recorder->folder, view.now);
    }
    if (view.lichtblick && *view.lichtblick != LichtblickState()) {
        ui::Beside(kName.size);
        DrawLichtblick(*view.lichtblick);
    }

    const std::string adapter = view.rover_info->interface.empty() ? "unavailable" : view.rover_info->interface;
    const std::string source = replay                       ? "Recorded  /  " + MinutesAndSeconds(view.now)
                               : view.rover_info->simulated ? "Simulated input"
                                                            : "Wi-Fi  /  " + adapter;
    const ui::Look look{.color = replay || view.rover_info->simulated ? ui::kAmber : ui::kMuted, .mono = true};
    ui::BesideRight(ui::Width(source, look), kName.size);
    ui::Text(source, look);
}

void Toolbar::DrawFreeSpace(const std::filesystem::path& folder, Time now) {
    if (auto found = looking_.TakeResult()) {
        free_ = *std::move(found);
    }
    if (!looking_.running() && (now >= next_look_ || free_.folder != folder)) {
        next_look_ = now + kLookPeriod;
        free_.folder = folder;
        looking_.Start([folder](std::stop_token) { return FreeSpace{.folder = folder, .bytes = FreeBytes(folder)}; });
    }
    if (free_.folder != folder || !free_.bytes) {
        ui::Text("Free space —", ui::kCaption);
        return;
    }
    const double gb = static_cast<double>(*free_.bytes) / 1e9;
    const bool low = gb < kLowSpaceGb;
    ui::Text(std::format("{} {:.1f} GB", low ? "Low space" : "Free", gb),
             {.color = low ? ui::kRed : ui::kMuted, .size = ui::kCaption.size});
}

}  // namespace xiaobots::powerray
