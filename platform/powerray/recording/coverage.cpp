#include "platform/powerray/recording/coverage.hpp"

#include <algorithm>
#include <format>
#include <iterator>
#include <variant>

#include "platform/powerray/recording/media_clock.hpp"

namespace xiaobots::powerray {
namespace {

using nlohmann::json;
using namespace std::chrono_literals;

constexpr Time kHistory = 2s;
constexpr Time kFuture = 6s;
constexpr Time kWindow = kHistory + kFuture;
constexpr Time kWindowPeriod = 1s;

constexpr std::uint64_t kLongestBoardGapUs = 250'000;
// Between two pictures, in ticks of the camera's clock: 10 to 100 pictures per second.
constexpr std::uint64_t kShortestPicture = 900;
constexpr std::uint64_t kLongestPicture = 9000;

/// Hardly anybody pushes a controller's stick exactly straight. Less than this, in thousandths
/// of its travel, does not count as a turn.
constexpr int kClearly = 100;

json ToJson(const Motion& motion) { return {motion.forward, motion.right, motion.up}; }

}  // namespace

std::optional<Time> Coverage::Stretch::Add(Time at, bool restart) {
    const std::optional<Time> last = std::exchange(last_, at);
    if (last && !restart && at >= *last && at - *last <= longest_gap_) {
        return at - *last;
    }
    gaps_ += last ? 1 : 0;
    first_ = at;
    return std::nullopt;
}

void Coverage::AddVideo(Time at, std::optional<std::uint64_t> presentation_time, bool new_file) {
    ++pictures_;
    const std::optional<std::uint64_t> last = std::exchange(last_picture_, presentation_time);
    if (!presentation_time) {
        ++pictures_without_time_;
        video_.End();
        return;
    }
    bool jumped = false;
    if (last) {
        const std::uint64_t step = (*presentation_time - *last) % kMediaClockRange;
        jumped = step < kShortestPicture || step > kLongestPicture;
    }
    video_.Add(at, jumped || new_file);
}

void Coverage::AddImu(Time at, std::uint64_t connection, std::uint64_t source_us) {
    const std::optional<BoardTime> last = std::exchange(last_board_time_, BoardTime{connection, source_us});
    const bool jumped = last && (last->connection != connection || source_us <= last->source_us ||
                                 source_us - last->source_us > kLongestBoardGapUs);
    imu_.Add(at, jumped);
}

void Coverage::AddSpeedGear(SpeedGear gear) {
    if (std::exchange(speed_gear_, gear) != gear) {
        sticks_.End();
    }
}

void Coverage::AddEvent(const Event& event) {
    if (const auto* written = std::get_if<StickWritten>(&event.what)) {
        AddWrite(*written, event.at);
    } else if (const auto* mark = std::get_if<CollectionMark>(&event.what)) {
        ++marks_;
        if (mark->kind == "sync") {
            ++sync_marks_;
        } else if (mark->kind == "issue") {
            sticks_.End();
        }
    } else if (std::holds_alternative<VideoWarning>(event.what)) {
        ++video_warnings_;
        video_.End();
    } else if (const auto* overflow = std::get_if<ControlLogOverflow>(&event.what)) {
        lost_events_ += overflow->dropped;
        sticks_.End();
    } else if (IsOneOf<PilotEnabled, PilotPaused, PilotReleased, MotorRequested, TelemetryStale,
                       TelemetryConnectionError, ControlTransportError>(event)) {
        sticks_.End();
    }
}

void Coverage::AddWrite(const StickWritten& written, Time at) {
    ++stick_writes_;
    if (!written.motion_enabled) {
        sticks_.End();
        return;
    }
    ++steering_writes_;
    const PilotSession session{.id = written.pilot_session, .generation = written.generation};
    const bool new_session = std::exchange(pilot_, session) != session;
    if (const auto elapsed = sticks_.Add(at, new_session); !elapsed) {
        writes_.clear();
    } else if (const Motion& before = writes_.back().motion; before.forward >= kClearly) {
        (before.right <= -kClearly ? left_ : before.right >= kClearly ? right_ : straight_) += *elapsed;
    }
    writes_.push_back({.at = at,
                       .motion = {.forward = static_cast<std::int16_t>(written.wire_axes.z),
                                  .right = static_cast<std::int16_t>(written.wire_axes.y),
                                  .up = static_cast<std::int16_t>(written.wire_axes.x)}});
    while (writes_.size() > 1 && at - writes_[1].at > kWindow + kWindowPeriod) {
        writes_.pop_front();
    }
}

std::optional<std::pair<Time, Time>> Coverage::Overlap() const {
    if (!video_.last() || !imu_.last() || !sticks_.last()) {
        return std::nullopt;
    }
    const Time start = std::max({video_.first(), imu_.first(), sticks_.first()});
    const Time end = std::min({*video_.last(), *imu_.last(), *sticks_.last()});
    return end >= start ? std::optional(std::pair(start, end)) : std::nullopt;
}

std::optional<json> Coverage::NextWindow(const std::string& video_file, bool simulated) {
    const auto overlap = Overlap();
    if (lost_events_ > 0 || !overlap) {
        return std::nullopt;
    }
    // The slowest stream has reached `end`, so nothing inside the window can still change.
    const auto [start, end] = *overlap;
    if (end - start < kWindow || (last_window_end_ && end - *last_window_end_ < kWindowPeriod)) {
        return std::nullopt;
    }
    const Time decision = end - kFuture;
    auto next = std::ranges::find_if(writes_, [&](const Write& write) { return write.at > decision; });
    if (next == writes_.begin()) {
        return std::nullopt;
    }
    Motion motion = std::prev(next)->motion;
    bool active = motion != Motion{};
    json changes = json::array({json::array({0, ToJson(motion)})});
    for (; next != writes_.end() && next->at < end; ++next) {
        if (next->motion != motion) {
            motion = next->motion;
            active |= motion != Motion{};
            changes.push_back(json::array({(next->at - decision).count(), ToJson(motion)}));
        }
    }
    last_window_end_ = end;
    ++windows_;
    active_windows_ += active ? 1 : 0;
    return json{{"start_host_us", (decision - kHistory).count()},
                {"decision_host_us", decision.count()},
                {"end_host_us", end.count()},
                {"video", video_file},
                {"connection", last_board_time_->connection},
                {"pilot_session", pilot_->id},
                {"generation", pilot_->generation},
                {"speed_gear", speed_gear_.transform([](SpeedGear gear) { return Name(gear); })},
                {"simulated", simulated},
                {"alignment", "unverified"},
                {"active", active},
                {"future_changes_us", std::move(changes)}};
}

CoverageView Coverage::View(Time now) const {
    CoverageView view{
        .windows = windows_,
        .active_windows = active_windows_,
        .marks = marks_,
        .syncs = sync_marks_,
        .forward = straight_,
        .left = left_,
        .right = right_,
        .alerts = Gaps() + pictures_without_time_ + video_warnings_ + lost_events_,
        .alert_detail = std::format("{} gaps in time, {} pictures without a time, {} warnings about the video, {} lost "
                                    "events",
                                    Gaps(), pictures_without_time_, video_warnings_, lost_events_)};
    if (lost_events_ > 0) {
        view.waiting = "Some events were lost, so this recording gets no more training windows.";
    } else if (!video_.IsFresh(now)) {
        view.waiting = "No training windows now: there is no video.";
    } else if (!imu_.IsFresh(now)) {
        view.waiting = "No training windows now: the motion sensors are silent.";
    } else if (!sticks_.IsFresh(now)) {
        view.waiting = "No training windows now: the laptop does not steer.";
    }
    if (const auto overlap = Overlap()) {
        view.continuous = overlap->second - overlap->first;
    }
    return view;
}

json Coverage::Summary() const {
    return {
        {"candidate_windows", windows_},
        {"active_windows", active_windows_},
        {"video_units", pictures_},
        {"missing_pts", pictures_without_time_},
        {"video_warnings", video_warnings_},
        {"stick_writes", stick_writes_},
        {"motion_enabled_writes", steering_writes_},
        {"mark_count", marks_},
        {"sync_marks", sync_marks_},
        {"breaks", {{"video", video_.gaps()}, {"imu", imu_.gaps()}, {"command", sticks_.gaps()}}},
        {"forward_command_us", {{"straight", straight_.count()}, {"left", left_.count()}, {"right", right_.count()}}}};
}

json Coverage::Rules() {
    return {{"history_us", kHistory.count()},
            {"future_us", kFuture.count()},
            {"min_stride_us", kWindowPeriod.count()},
            {"max_gap_us",
             {{"video", kLongestVideoGap.count()},
              {"imu", kLongestImuGap.count()},
              {"imu_source", kLongestBoardGapUs},
              {"stick", kLongestStickGap.count()}}},
            {"video_pts_delta_90khz", {kShortestPicture, kLongestPicture}}};
}

}  // namespace xiaobots::powerray
