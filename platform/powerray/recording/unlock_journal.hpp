#pragma once

#include <deque>
#include <filesystem>
#include <map>
#include <optional>

#include "nlohmann/json.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/system/output_file.hpp"

namespace xiaobots::powerray {

/// A small log of every attempt to unlock the motors and what the rover answered. It also
/// works when no dive is being recorded, so a rover that refuses to unlock can be looked
/// into afterwards. Nothing is written until the first attempt.
///
/// Setting: "folder", where the logs go.
class UnlockJournal final : public runtime::Component {
public:
    explicit UnlockJournal(runtime::Setup& setup);

    void Step(Time now) override;
    void Stop(Time now) override { Step(now); }

private:
    void Handle(const Event& event);
    /// Writes and empties `rows_`.
    void Save();

    runtime::Queue<Event> events_;
    runtime::Queue<RecorderCommand> commands_;
    runtime::Output<JournalState> state_;

    const runtime::Clock& clock_;
    std::filesystem::path chosen_folder_;
    std::optional<std::filesystem::path> folder_;  // of the last attempt
    std::deque<nlohmann::json> rows_;              // not written yet
    std::map<std::filesystem::path, system::OutputFile> files_;
};

}  // namespace xiaobots::powerray
