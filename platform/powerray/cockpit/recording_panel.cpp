#include "platform/powerray/cockpit/recording_panel.hpp"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <stop_token>
#include <utility>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"
#include "robotics/system/subprocess.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr ImVec2 kRecordButton = {150.0F, 36.0F};
constexpr Time kMarkShown = 3s;
constexpr Time kUsefulCoverage = 8s;  // The length of one training window.

struct Mark {
    ImGuiKey key;
    ImGuiKey keypad;
    const char* label;
    const char* kind;  // its name in the recording
};
constexpr Mark kMarks[] = {
    {ImGuiKey_1, ImGuiKey_Keypad1, "1  Sync", "sync"},      {ImGuiKey_2, ImGuiKey_Keypad2, "2  Pass", "pass"},
    {ImGuiKey_3, ImGuiKey_Keypad3, "3  Depart", "depart"},  {ImGuiKey_4, ImGuiKey_Keypad4, "4  Recover", "recover"},
    {ImGuiKey_5, ImGuiKey_Keypad5, "5  Lost", "edge_lost"}, {ImGuiKey_6, ImGuiKey_Keypad6, "6  Found", "edge_found"},
    {ImGuiKey_7, ImGuiKey_Keypad7, "7  Issue", "issue"},
};

/// The next text or button goes next to the high recording button.
void BesideButton() { ui::Beside(kRecordButton.y); }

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

std::string Trimmed(const std::string& text) {
    const std::size_t first = text.find_first_not_of(' ');
    return first == std::string::npos ? "" : text.substr(first, text.find_last_not_of(' ') - first + 1);
}

}  // namespace

void RecordingPanel::Draw(const View& view, Outbox& out, Checks& checks, bool asking) {
    const RecorderState& recorder = *view.recorder;
    if (const auto problem = opening_.TakeResult()) {
        notice_ = *problem;
    }
    if (recorder.active) {
        DrawActive(view, *recorder.active, out, asking);
    } else {
        DrawIdle(view, out, checks);
    }

    constexpr ui::Look kWarning{.color = ui::kAmber};
    if (view.journal && !view.journal->error.empty()) {
        ui::Paragraph(view.journal->error, kWarning);
    } else if (!recorder.error.empty()) {
        ui::Paragraph(recorder.error, kWarning);
    } else if (!notice_.empty()) {
        ui::Paragraph(notice_, kWarning);
    } else if (!recorder.active) {
        const std::string site = Trimmed(recorder.notes.site);
        const std::string text =
            std::format("{}   ·   {}", site.empty() ? "Forward camera" : site, recorder.folder.string());
        ui::Text(ui::Shortened(text, ImGui::GetContentRegionAvail().x, ui::kCaption), ui::kCaption);
    }
}

void RecordingPanel::DrawActive(const View& view, const RecorderState::Active& dive, Outbox& out, bool asking) {
    const CoverageView& coverage = dive.coverage;
    if (ui::Button("■  Stop recording", true, {.size = kRecordButton, .fill = ui::kRed})) {
        notice_.clear();
        out.recording.Publish({view.now, StopRecording{}});
    }
    BesideButton();
    ui::Text(MinutesAndSeconds(view.now - dive.start), {.color = ui::kRed, .mono = true});
    BesideButton();
    ui::Text(std::format("{:.0f} MB  ·  {} IMU", static_cast<double>(dive.video_bytes) / 1e6, dive.imu_messages));
    BesideButton();
    ui::Text(std::format("{} alerts", coverage.alerts), {.color = coverage.alerts > 0 ? ui::kAmber : ui::kMuted});
    ui::Hint(coverage.alert_detail);
    BesideButton();
    if (!coverage.waiting.empty()) {
        ui::Text(coverage.waiting, {.color = ui::kAmber});
    } else if (coverage.continuous < kUsefulCoverage) {
        ui::Text(std::format("Coverage {:.1f} / 8 s", std::chrono::duration<double>(coverage.continuous).count()),
                 {.color = ui::kSea});
    } else {
        ui::Text("All streams", {.color = ui::kSea});
    }

    DrawMarks(view, dive, out, !editing() && !asking);

    const auto seconds = [](Time time) { return std::chrono::duration_cast<std::chrono::seconds>(time).count(); };
    ui::Text(std::format("{} windows · {} active     Forward {} s   + left {} s   + right {} s     {} marks · {} sync",
                         coverage.windows, coverage.active_windows, seconds(coverage.forward), seconds(coverage.left),
                         seconds(coverage.right), coverage.marks, coverage.syncs),
             {.color = coverage.active_windows == 0 ? ui::kAmber : ui::kSea});
    ui::Hint(
        "Overlapping 2 + 6 s candidates on the Mac clock. Active means a nonzero command during the future. Timing "
        "and decoding still need review.");
}

void RecordingPanel::DrawMarks(const View& view, const RecorderState::Active& dive, Outbox& out, bool usable) {
    const bool keys = usable && view.focused && ImGui::GetIO().KeyMods == ImGuiMod_None;
    for (const Mark& mark : kMarks) {
        const bool pressed = keys && (ImGui::IsKeyPressed(mark.key, false) || ImGui::IsKeyPressed(mark.keypad, false));
        if (ui::Button(mark.label, usable) || pressed) {
            out.recording.Publish({view.now, AddMark{.dive_start = dive.start, .kind = mark.kind}});
            last_mark_ = {.at = view.now, .label = mark.label};
        }
        ui::Beside();
    }
    if (last_mark_ && last_mark_->at >= dive.start && view.now - last_mark_->at < kMarkShown) {
        ui::Text(std::format("{}  {}", MinutesAndSeconds(last_mark_->at - dive.start), last_mark_->label),
                 {.color = ui::kSea});
    } else {
        ImGui::NewLine();
    }
}

void RecordingPanel::DrawIdle(const View& view, Outbox& out, Checks& checks) {
    const RecorderState& recorder = *view.recorder;
    if (ui::Button("●  Record locally", !editing(), {.size = kRecordButton, .fill = ui::kSea})) {
        notice_.clear();
        out.recording.Publish({view.now, StartRecording{}});
    }
    if (recorder.last) {
        const float space_for_buttons = ui::ButtonWidth("Check capture") + ui::ButtonWidth("Open capture") +
                                        ui::ButtonWidth("Folder…") + 4.0F * ImGui::GetStyle().ItemSpacing.x;
        BesideButton();
        const float space = ImGui::GetContentRegionAvail().x - space_for_buttons;
        ui::Text(ui::Shortened(recorder.last->detail, space),
                 {.color = recorder.last->needs_review ? ui::kAmber : ui::kText});
        ui::Hint(recorder.last->detail);
        BesideButton();
        checks.DrawCaptureButton(recorder.last->directory, view.rover_info->simulated);
        BesideButton();
        if (ui::Button("Open capture", !opening_.running())) {
            opening_.Start([folder = recorder.last->directory](std::stop_token stop) {
                return OpenFolder(folder, std::move(stop));
            });
        }
    } else {
        BesideButton();
        ui::Text("Recording starts when you click Unlock motors", ui::kCaption);
    }
    ui::BesideRight(ui::ButtonWidth("Folder…"), kRecordButton.y);
    if (ui::Button("Folder…", !editing())) {
        folder_draft_ = recorder.folder.string();
    }
}

// ---- Dialogs ----------------------------------------------------------------------------

void RecordingPanel::DrawDialogs(const View& view, Outbox& out) {
    if (view.recorder->active) {
        notes_draft_.reset();  // They describe the dive that has already started.
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        notes_draft_.reset();
        folder_draft_.reset();
    }
    if (notes_draft_) {
        DrawDiveSetup(view, out);
    }
    if (folder_draft_) {
        DrawFolder(view, out);
    }
}

void RecordingPanel::DrawDiveSetup(const View& view, Outbox& out) {
    constexpr int kLimit = 200;
    bool open = true;
    const ui::Dialog dialog("Dive setup", {.open = &open});
    ui::Text("PowerRay  /  Forward camera only", {.color = ui::kSea});
    ui::Text("Optional. Reuse a dive group across restarts or repeat passes.", ui::kCaption);
    ui::TextField("Site / feature", "Pool • lane 1 or reef • bend A", notes_draft_->site, kLimit);
    ui::TextField("Dive group", "Defaults to the recording folder name", notes_draft_->group, kLimit);
    ui::TextField("Conditions", "Visibility, current, trim, changes to the camera", notes_draft_->notes, kLimit);
    ImGui::Separator();
    ui::Paragraph("Start and finish with a marked sync movement against a fixed feature. Use the number keys to mark "
                  "passes and recoveries.");
    ui::Paragraph("Only recorded Mac stick writes qualify. Markers never steer the vehicle.", ui::kCaption);
    if (ui::Button("Save setup")) {
        out.recording.Publish({view.now, SetDiveNotes{*notes_draft_}});
        open = false;
    }
    if (!open) {
        notes_draft_.reset();
    }
}

void RecordingPanel::DrawFolder(const View& view, Outbox& out) {
    constexpr int kLimit = 1000;
    const ui::Dialog dialog("Recording folder");
    ui::TextField("Local directory for new captures", "", *folder_draft_, kLimit);
    const std::filesystem::path folder = Trimmed(*folder_draft_);
    if (ui::Button("Done", folder.is_absolute())) {
        out.recording.Publish({view.now, SetRecordingFolder{folder}});
        folder_draft_.reset();
    }
}

}  // namespace xiaobots::powerray
