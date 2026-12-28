#include "platform/powerray/cockpit/dialogs.hpp"

#include <algorithm>
#include <array>
#include <stop_token>
#include <utility>

#include "platform/powerray/cockpit/assessment.hpp"
#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/net/network_check.hpp"
#include "platform/powerray/recording/capture_check.hpp"

namespace xiaobots::powerray {
namespace {

bool AnyPressed(std::span<const ImGuiKey> keys) {
    return std::ranges::any_of(keys, [](ImGuiKey key) { return ImGui::IsKeyPressed(key, false); });
}
bool EscapePressed() { return ImGui::IsKeyPressed(ImGuiKey_Escape, false); }

ui::ButtonLook Main() { return {.tone = ui::Colors().chosen}; }

/// The two buttons at the end of a dialog. The second does what the dialog is about.
enum class Answer : std::uint8_t { kNone, kNo, kYes };
Answer AskWith(const char* no, const char* yes, bool yes_enabled = true, const ui::ButtonLook& no_look = {},
               const ui::ButtonLook& yes_look = Main()) {
    ui::Dialog::AlignButtons({ui::ButtonSize(no, no_look), ui::ButtonSize(yes, yes_look)});
    const bool said_no = ui::Button(no, true, no_look);
    ImGui::SameLine();
    const bool said_yes = ui::Button(yes, yes_enabled, yes_look);
    return said_no ? Answer::kNo : said_yes ? Answer::kYes : Answer::kNone;
}

std::string Trimmed(const std::string& text) {
    const std::size_t first = text.find_first_not_of(' ');
    return first == std::string::npos ? "" : text.substr(first, text.find_last_not_of(' ') - first + 1);
}

}  // namespace

void Dialogs::Draw(const View& view, Outbox& out) {
    if (auto result = job_.TakeResult()) {
        if (auto* report = std::get_if<CheckReport>(&dialog_)) {
            report->text = *std::move(result);
        }
    }
    const bool stays = std::visit([&](auto& dialog) { return DrawOne(dialog, view, out); }, dialog_);
    if (!stays) {
        dialog_ = std::monostate();
    }
}

// ---- Starting and leaving ------------------------------------------------------------------

void Dialogs::AskToStart(const View& view, Outbox& out) {
    dialog_ = StartQuestion{.generation = view.helm->generation};
    out.events.Publish({view.now, UnlockIntent{.generation = view.helm->generation}});
}

bool Dialogs::DrawOne(StartQuestion& question, const View& view, Outbox& out) {
    // Only something deliberate starts the motors: a click, or holding a button of the
    // controller. So these keys say no.
    constexpr std::array kNo = {ImGuiKey_Escape, ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space};
    if (AnyPressed(kNo) || view.controller.pressed.contains(PadButton::kCircle) || !view.helm->can_start ||
        question.generation != view.helm->generation) {
        return false;
    }
    const bool just_asked = std::exchange(question.just_asked, false);
    const ui::Dialog dialog("Start the motors?");
    ui::Paragraph("Is the rover under water, and is everyone clear of the propellers?");
    if (view.rover_info->simulated) {
        ui::Paragraph("This is a simulation. Nothing real will move.", ui::Quiet());
    }
    if (view.recorder && !view.recorder->error.empty()) {
        ui::Paragraph("This dive may not be recorded. " + view.recorder->error, {.color = ui::Colors().caution.ink});
    }
    ui::ButtonLook no;
    ui::ButtonLook yes = Main();
    if (view.controller.in_use) {
        ui::Paragraph(view.focused ? "On the controller, hold the cross for one second to start."
                                   : "Click this window first to use the controller here.",
                      ui::Quiet());
        no.symbol = ui::Symbol::kRing;
        yes.symbol = ui::Symbol::kCross;
    }
    // Behind another window, nobody may see the question.
    const bool held = question.yes.Update(view.controller, PadButton::kCross, view.focused && view.controller.in_use,
                                          view.now) == Press::kLong;
    yes.progress = question.yes.progress();
    const Answer answer = AskWith("Not yet", "Yes, start the motors", !just_asked, no, yes);
    if (answer == Answer::kYes || (held && answer == Answer::kNone)) {
        out.commands.Publish(StartDive{.generation = question.generation});
    }
    return answer == Answer::kNone && !held;
}

void Dialogs::AskToLeave() {
    if (!std::holds_alternative<LeaveQuestion>(dialog_)) {
        dialog_ = LeaveQuestion();
    }
}

bool Dialogs::DrawOne(LeaveQuestion& question, const View& view, Outbox& out) {
    const HelmState& helm = *view.helm;
    const Situation situation = SituationOf(view);
    if (situation == Situation::kMotorsOff) {
        may_leave_ = true;
        return true;
    }
    // While the lock is on its way, or the rover is silent, there is nothing to decide first.
    question.ending |= situation == Situation::kEnding || situation == Situation::kNotConnected;
    if (!question.ending && situation == Situation::kMotorsOn) {
        const ui::Dialog dialog("Close with the motors on?");
        ui::Paragraph("The laptop does not steer, but the motors are on. Close the window only if the handset steers.");
        const Answer answer = AskWith("Keep the window open", "Close anyway");
        may_leave_ = answer == Answer::kYes;
        return answer != Answer::kNo && !EscapePressed();
    }
    if (!question.ending) {
        const ui::Dialog dialog("End the dive and close?");
        ui::Paragraph("The motors are on. They have to be switched off before the window closes.");
        const Answer answer = AskWith("Go on driving", "End the dive and close");
        if (answer == Answer::kYes) {
            out.commands.Publish(EndDive{});
            question.ending = true;
        }
        return answer != Answer::kNo && !EscapePressed();
    }
    if (helm.steering || helm.motor_request != MotorRequest::kNone) {
        const ui::Dialog dialog("Ending the dive…");
        ui::Paragraph("Waiting until the rover reports that its motors are off.");
        return true;
    }
    const ui::Dialog dialog("The motors may still be on");
    ui::Paragraph(helm.problem.empty() ? "The rover does not report that its motors are off." : helm.problem);
    const Answer answer = AskWith("Keep the window open", "Close anyway");
    may_leave_ = answer == Answer::kYes;
    return answer != Answer::kNo;
}

// ---- Forms -----------------------------------------------------------------------------------

bool Dialogs::DrawOne(NotesForm& form, const View& view, Outbox& out) {
    constexpr int kLimit = 200;
    if (EscapePressed() || view.recorder->active) {
        return false;  // The notes describe a dive that has not started yet.
    }
    const ui::Dialog dialog("Notes for the next dives");
    ui::Paragraph("All of this is optional. It goes into every recording from now on.", ui::Quiet());
    ui::TextField("Place", "Pool, lane 1", form.draft.site, kLimit);
    ui::TextField("Group", "The same word for dives that belong together", form.draft.group, kLimit);
    ui::TextField("Conditions", "Visibility, current, changes to the camera", form.draft.notes, kLimit);
    const Answer answer = AskWith("Cancel", "Save");
    if (answer == Answer::kYes) {
        out.recording.Publish({view.now, SetDiveNotes{form.draft}});
    }
    return answer == Answer::kNone;
}

bool Dialogs::DrawOne(FolderForm& form, const View& view, Outbox& out) {
    constexpr int kLimit = 1000;
    if (EscapePressed()) {
        return false;
    }
    const ui::Dialog dialog("Where recordings go");
    ui::TextField("Folder", "/", form.draft, kLimit);
    const std::filesystem::path folder = Trimmed(form.draft);
    const Answer answer = AskWith("Cancel", "Use this folder", folder.is_absolute());
    if (answer == Answer::kYes) {
        out.recording.Publish({view.now, SetRecordingFolder{folder}});
    }
    return answer == Answer::kNone;
}

// ---- Checks that take a few seconds --------------------------------------------------------

void Dialogs::CheckNetwork() {
    StartCheck("Network check", [](std::stop_token stop) { return powerray::CheckNetwork(std::move(stop)); });
}

void Dialogs::CheckFiles(const std::filesystem::path& dive, bool simulated) {
    StartCheck("File check",
               [dive, simulated](std::stop_token stop) { return CheckCapture(dive, simulated, std::move(stop)); });
}

void Dialogs::StartCheck(const char* title, BackgroundJob<std::string>::Work work) {
    if (!job_.running()) {
        job_.Start(std::move(work));
        dialog_ = CheckReport{.title = title, .text = "Checking…"};
    }
}

bool Dialogs::DrawOne(CheckReport& report, const View&, Outbox&) {
    const ui::Dialog dialog(report.title, 480.0F);
    ui::Paragraph(report.text);
    ui::Dialog::AlignButtons({ui::ButtonSize("Close")});
    return !ui::Button("Close") && !EscapePressed();
}

}  // namespace xiaobots::powerray
