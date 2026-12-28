#include "platform/powerray/cockpit/dive_card.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <stdexcept>
#include <stop_token>
#include <utility>
#include <vector>

#include "platform/powerray/cockpit/assessment.hpp"
#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"
#include "robotics/system/subprocess.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr float kWidth = 296.0F;
constexpr float kPadding = 16.0F;
constexpr float kGap = 8.0F;
constexpr float kSymbol = 15.0F;

/// Two of these fill a line.
bool HalfButton(const char* label, bool enabled = true) {
    constexpr float kHalf = (kWidth - 2.0F * kPadding - kGap) / 2.0F;
    return ui::Button(label, enabled, {.size = {kHalf, 0.0F}});
}

/// Opens a folder in the Finder. Returns what went wrong, or an empty text.
std::string OpenFolder(const std::filesystem::path& folder, std::stop_token stop) {
#if defined(__APPLE__)
    constexpr const char* kProgram = "open";
#else
    constexpr const char* kProgram = "xdg-open";
#endif
    try {
        return system::RunProgram({kProgram, folder.string()}, 10s, std::move(stop)).errors;
    } catch (const std::runtime_error& error) {
        return error.what();
    }
}

/// A symbol for the level, and a text beside it.
void DrawLine(Level level, const std::string& text) {
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    ui::Draw(ui::SymbolOf(level), corner + ImVec2(kSymbol / 2.0F, ui::Look().size / 2.0F), kSymbol,
             ui::Colors().Of(level).ink);
    ui::PlaceAt(corner + ImVec2(kSymbol + 9.0F, 0.0F));
    ui::Paragraph(text);
}

void DrawCheck(const Check& check) {
    constexpr float kNames = 64.0F;
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    DrawLine(check.level, check.name);
    ui::PlaceAt(corner + ImVec2(kSymbol + 9.0F + kNames, 0.0F));
    ui::Paragraph(check.state);
    if (!check.advice.empty()) {
        ui::PlaceAt({corner.x + kSymbol + 9.0F, ImGui::GetCursorScreenPos().y});
        ui::Paragraph(check.advice, ui::Quiet());
    }
}

}  // namespace

void DiveCard::Draw(const View& view, Dialogs& dialogs, ImVec2 bottom_right) {
    const Situation situation = SituationOf(view);
    if (view.recorder->active || (situation != Situation::kNotConnected && situation != Situation::kMotorsOff)) {
        return;
    }
    if (auto problem = opening_.TakeResult()) {
        problem_ = *std::move(problem);
    }
    const ui::Panel panel("dive", {.position = bottom_right,
                                   .anchor = {1.0F, 1.0F},
                                   .size = {kWidth, 0.0F},
                                   .padding = {kPadding, 14.0F},
                                   .rounding = 10.0F});
    ImGui::BeginDisabled(dialogs.open());
    std::vector<Check> checks = ChecksBeforeDive(view);
    const auto& last = view.recorder->last;
    const bool about_last = last && last->directory != hidden_;
    if (about_last) {
        DrawLastDive(view, dialogs);
        // Only what needs attention, so that the card stays small.
        std::erase_if(checks, [](const Check& check) { return check.level == Level::kGood || check.advice.empty(); });
        if (!checks.empty()) {
            ImGui::Separator();
        }
    } else {
        ui::Text("Before the dive", {.size = ui::kTitleSize});
    }
    std::ranges::for_each(checks, DrawCheck);

    if (!checks.empty()) {
        ImGui::Spacing();
    }
    if (HalfButton("Dive notes…")) {
        dialogs.EditNotes(view.recorder->notes);
    }
    ui::Hint("Where the dive is, and how the conditions are. Optional.");
    ImGui::SameLine(0.0F, kGap);
    if (situation == Situation::kNotConnected) {
        if (HalfButton("Check network", !dialogs.checking())) {
            dialogs.CheckNetwork();
        }
    } else if (about_last && HalfButton("Hide")) {
        hidden_ = last->directory;
    }
    ImGui::EndDisabled();
}

void DiveCard::DrawLastDive(const View& view, Dialogs& dialogs) {
    const RecorderState::Saved& last = *view.recorder->last;
    ui::Text("Last recording, " + MinutesAndSeconds(last.duration), {.size = ui::kTitleSize});
    if (last.problems.empty()) {
        DrawLine(Level::kGood, "Complete");
    }
    for (const std::string& problem : last.problems) {
        DrawLine(Level::kCaution, problem);
    }
    ui::Paragraph(
        std::format("{} training windows, {} with movement", last.coverage.windows, last.coverage.active_windows),
        ui::Quiet());
    if (!problem_.empty()) {
        ui::Paragraph(problem_, {.color = ui::Colors().caution.ink});
    }
    if (HalfButton("Show files", !opening_.running())) {
        problem_.clear();
        opening_.Start([folder = last.directory](std::stop_token stop) { return OpenFolder(folder, std::move(stop)); });
    }
    ImGui::SameLine(0.0F, kGap);
    if (HalfButton("Check files", !dialogs.checking())) {
        dialogs.CheckFiles(last.directory, view.rover_info->simulated);
    }
    ui::Hint("Reads the whole recording again, and looks for damaged or missing parts.");
}

}  // namespace xiaobots::powerray
