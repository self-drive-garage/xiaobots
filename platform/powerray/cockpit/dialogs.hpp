#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <variant>

#include "platform/powerray/cockpit/background_job.hpp"
#include "platform/powerray/cockpit/long_press.hpp"
#include "platform/powerray/cockpit/outbox.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// The questions and forms in front of the window. Only one of them is open at a time, and
/// nothing moves the rover meanwhile.
class Dialogs {
public:
    bool open() const { return !std::holds_alternative<std::monostate>(dialog_); }

    /// Is it safe to switch the motors on?
    void AskToStart(const View& view, Outbox& out);
    /// The operator closes the window while the laptop has the sticks.
    void AskToLeave();
    void EditNotes(const DiveNotes& notes) { dialog_ = NotesForm{notes}; }
    void ChooseFolder(const std::filesystem::path& folder) { dialog_ = FolderForm{folder.string()}; }
    /// Can this computer talk to the rover and to the internet?
    void CheckNetwork();
    /// Is this recording complete?
    void CheckFiles(const std::filesystem::path& dive, bool simulated);
    /// Only one check runs at a time, also when nobody waits for its result.
    bool checking() const { return job_.running(); }

    void Draw(const View& view, Outbox& out);
    /// The motors are off, or the operator wants to leave all the same.
    bool may_leave() const { return may_leave_; }

private:
    struct StartQuestion {
        std::uint64_t generation = 0;  // the question belongs to one connection
        bool just_asked = true;
        LongPress yes = {};
    };
    struct LeaveQuestion {
        bool ending = false;
    };
    struct NotesForm {
        DiveNotes draft;
    };
    struct FolderForm {
        std::string draft;
    };
    struct CheckReport {
        const char* title = "";
        std::string text;
    };

    // These return false when the dialog has to close.
    bool DrawOne(std::monostate&, const View&, Outbox&) { return true; }
    bool DrawOne(StartQuestion& question, const View& view, Outbox& out);
    bool DrawOne(LeaveQuestion& question, const View& view, Outbox& out);
    bool DrawOne(NotesForm& form, const View& view, Outbox& out);
    bool DrawOne(FolderForm& form, const View& view, Outbox& out);
    bool DrawOne(CheckReport& report, const View& view, Outbox& out);

    void StartCheck(const char* title, BackgroundJob<std::string>::Work work);

    std::variant<std::monostate, StartQuestion, LeaveQuestion, NotesForm, FolderForm, CheckReport> dialog_;
    BackgroundJob<std::string> job_;
    bool may_leave_ = false;
};

}  // namespace xiaobots::powerray
