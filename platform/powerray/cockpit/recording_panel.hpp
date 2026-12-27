#pragma once

#include <optional>
#include <string>

#include "platform/powerray/cockpit/background_job.hpp"
#include "platform/powerray/cockpit/checks.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// Recording a dive, marking moments in it, and what is written down about it.
class RecordingPanel {
public:
    /// `asking` is true while the question about the motors is open.
    void Draw(const View& view, Outbox& out, Checks& checks, bool asking);
    /// The dialogs for the dive's description and for the folder, if one is open.
    void DrawDialogs(const View& view, Outbox& out);

    void OpenDiveSetup(const RecorderState& recorder) { notes_draft_ = recorder.notes; }
    /// The operator is typing. The keyboard must not steer then.
    bool editing() const { return notes_draft_ || folder_draft_; }

private:
    struct Marked {
        Time at{};
        const char* label = "";
    };

    void DrawActive(const View& view, const RecorderState::Active& dive, Outbox& out, bool asking);
    void DrawMarks(const View& view, const RecorderState::Active& dive, Outbox& out, bool usable);
    void DrawIdle(const View& view, Outbox& out, Checks& checks);
    void DrawDiveSetup(const View& view, Outbox& out);
    void DrawFolder(const View& view, Outbox& out);

    std::optional<DiveNotes> notes_draft_;
    std::optional<std::string> folder_draft_;
    std::optional<Marked> last_mark_;
    BackgroundJob<std::string> opening_;  // shows a recording in the Finder
    std::string notice_;
};

}  // namespace xiaobots::powerray
