#include "platform/powerray/recording/unlock_journal.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include "platform/powerray/recording/files.hpp"
#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {
namespace {

constexpr std::size_t kEventCapacity = 1024;
constexpr std::size_t kCommandCapacity = 64;
constexpr std::size_t kRowsBeforeAttempt = 32;

bool IsAttempt(const Event& event) {
    const auto* requested = std::get_if<MotorRequested>(&event.what);
    const auto* rejected = std::get_if<MotorRequestRejected>(&event.what);
    return std::holds_alternative<UnlockIntent>(event.what) || (requested != nullptr && !requested->locked) ||
           (rejected != nullptr && !rejected->locked);
}

system::OutputFile OpenJournal(const std::filesystem::path& folder, runtime::UtcTime now) {
    if (!folder.is_absolute()) {
        throw std::invalid_argument("choose an absolute folder");
    }
    std::filesystem::create_directories(folder);
    const std::string name = "unlock-" + FileStamp(now);
    std::filesystem::path path = folder / (name + ".jsonl");
    for (int suffix = 1; std::filesystem::exists(path); ++suffix) {
        path = folder / std::format("{}-{}.jsonl", name, suffix);
    }
    system::OutputFile file(path);
    WriteRow(file, {{"event", "journal_opened"},
                    {"app_version", kAppVersion},
                    {"clock", "host_us is monotonic since app start. unix_us_at_log is the same moment in UTC."}});
    return file;
}

}  // namespace

UnlockJournal::UnlockJournal(runtime::Setup& setup)
    : events_(setup.ports, "events", kEventCapacity),
      commands_(setup.ports, "commands", kCommandCapacity, runtime::Need::Optional),
      state_(setup.ports, "state"),
      clock_(setup.clock),
      chosen_folder_(system::UserPath(setup.settings.Require<std::string>("folder"))) {}

void UnlockJournal::Step(Time) {
    while (const auto command = commands_.Pop()) {
        if (const auto* chosen = std::get_if<SetRecordingFolder>(&command->what)) {
            chosen_folder_ = chosen->folder;
        }
    }
    if (const std::uint64_t dropped = events_.TakeDropped(); dropped > 0) {
        rows_.push_back({{"event", "journal_overflow"}, {"dropped", dropped}});
    }
    while (const auto event = events_.Pop()) {
        Handle(*event);
    }
    Save();
}

void UnlockJournal::Handle(const Event& event) {
    if (!IsOneOf<UnlockIntent, MotorRequested, MotorRequestRejected, MotorWritten, MotorRequestFailed, PilotReleased,
                 BoardMotorStatus, BoardStatus, TelemetryConnected, TelemetryStale, TelemetryConnectionError,
                 ControlTransportError, RecordingPath>(event)) {
        return;
    }
    if (IsAttempt(event) && folder_ != chosen_folder_) {
        Save();  // Earlier rows belong to the folder that was chosen then.
        folder_ = chosen_folder_;
    }
    nlohmann::json row = ToJson(event);
    row["unix_us_at_log"] = clock_.UtcAt(event.at).time_since_epoch().count();
    rows_.push_back(std::move(row));
}

void UnlockJournal::Save() {
    if (!folder_) {
        while (rows_.size() > kRowsBeforeAttempt) {
            rows_.pop_front();
        }
        return;
    }
    if (rows_.empty()) {
        return;
    }
    try {
        auto file = files_.find(*folder_);
        if (file == files_.end()) {
            file = files_.emplace(*folder_, OpenJournal(*folder_, clock_.Utc())).first;
        }
        for (const nlohmann::json& row : std::exchange(rows_, {})) {
            WriteRow(file->second, row);
        }
        file->second.Flush();
    } catch (const std::exception& error) {
        rows_.clear();
        state_.Publish({std::format("Unlock journal in {}: {}", folder_->string(), error.what())});
    }
}

}  // namespace xiaobots::powerray
