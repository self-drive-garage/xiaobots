#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <utility>

#include "nlohmann/json.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// Follows, during a dive, how much of it can be used to train a model.
///
/// A usable piece, called a window, has 2 seconds of history and 6 seconds of future in
/// which video, inertial data and the laptop's stick commands all arrived without a gap.
/// That is judged by when things arrived at this computer. It says nothing about picture
/// quality, or about how the rover really moved.
class Coverage {
public:
    void AddVideo(Time at, std::optional<std::uint64_t> presentation_time, bool new_file);
    /// A measurement of the rover's board with six fresh axes, at the board's own time.
    void AddImu(Time at, std::uint64_t connection, std::uint64_t source_us);
    /// The same command moves the rover at another speed in each gear, so a window has only one.
    void AddSpeedGear(SpeedGear gear);
    void AddEvent(const Event& event);

    /// The next complete window as a row for the recording, at most one per second.
    std::optional<nlohmann::json> NextWindow(const std::string& video_file, bool simulated);

    CoverageView View(Time now) const;
    /// The totals for the end of a recording.
    nlohmann::json Summary() const;
    /// The limits that define a window, for whoever uses the recording later.
    static nlohmann::json Rules();

private:
    /// The current part of a stream that has no gap.
    class Stretch {
    public:
        explicit Stretch(Time longest_gap) : longest_gap_(longest_gap) {}

        /// Returns the time since the message before, or nullopt if a new stretch begins.
        std::optional<Time> Add(Time at, bool restart);
        /// The next message begins a new stretch.
        void End() { last_.reset(); }

        bool IsFresh(Time now) const { return last_ && now - *last_ <= longest_gap_; }
        Time first() const { return first_; }
        std::optional<Time> last() const { return last_; }
        std::uint64_t gaps() const { return gaps_; }

    private:
        Time longest_gap_;
        Time first_{};
        std::optional<Time> last_;
        std::uint64_t gaps_ = 0;
    };

    struct Write {
        Time at{};
        Motion motion;
    };
    /// Commands belong together only within one session on one connection.
    struct PilotSession {
        std::uint64_t id = 0;
        std::uint64_t generation = 0;
        bool operator==(const PilotSession&) const = default;
    };
    struct BoardTime {
        std::uint64_t connection = 0;
        std::uint64_t source_us = 0;
    };

    void AddWrite(const StickWritten& written, Time at);
    /// From when until when all three streams were good at the same time.
    std::optional<std::pair<Time, Time>> Overlap() const;
    std::uint64_t Gaps() const { return video_.gaps() + imu_.gaps() + sticks_.gaps(); }

    static constexpr Time kLongestVideoGap = std::chrono::milliseconds(250);
    static constexpr Time kLongestImuGap = std::chrono::milliseconds(350);
    static constexpr Time kLongestStickGap = std::chrono::milliseconds(150);
    Stretch video_{kLongestVideoGap};
    Stretch imu_{kLongestImuGap};
    Stretch sticks_{kLongestStickGap};

    std::optional<std::uint64_t> last_picture_;
    std::optional<BoardTime> last_board_time_;
    std::optional<SpeedGear> speed_gear_;
    std::optional<PilotSession> pilot_;
    std::deque<Write> writes_;
    std::optional<Time> last_window_end_;

    std::uint64_t pictures_ = 0;
    std::uint64_t pictures_without_time_ = 0;
    std::uint64_t video_warnings_ = 0;
    std::uint64_t stick_writes_ = 0;
    std::uint64_t steering_writes_ = 0;  // while the motors could turn
    std::uint64_t lost_events_ = 0;
    std::uint64_t marks_ = 0;
    std::uint64_t sync_marks_ = 0;
    std::uint64_t windows_ = 0;
    std::uint64_t active_windows_ = 0;  // with at least one command that is not "centered"
    // For how long the laptop asked for forward motion, and in which direction.
    Time straight_{};
    Time left_{};
    Time right_{};
};

}  // namespace xiaobots::powerray
