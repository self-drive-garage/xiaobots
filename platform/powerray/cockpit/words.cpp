#include "platform/powerray/cockpit/words.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <numbers>

namespace xiaobots::powerray {
namespace {

using Minutes = std::chrono::duration<double, std::ratio<60>>;

constexpr double kThousandthsPerPercent = 10.0;

// The video goes to the disk twice, once for Lichtblick. Six dives with the rover took
// between 0.3 and 0.5 MB/s without that.
constexpr double kBytesPerMinute = 60 * 0.9e6;
constexpr Minutes kLowSpace(40);

Minutes RoomIn(std::uint64_t free_bytes) { return Minutes(static_cast<double>(free_bytes) / kBytesPerMinute); }

std::string DescribeAngle(float radians, const char* positive, const char* negative) {
    const auto degrees = static_cast<int>(std::lround(Degrees(radians)));
    return degrees == 0 ? "0°" : std::format("{}° {}", std::abs(degrees), degrees > 0 ? positive : negative);
}

}  // namespace

std::string MinutesAndSeconds(Time duration) {
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(duration).count();
    return std::format("{:02}:{:02}", seconds / 60, seconds % 60);
}

PolicyText DescribePolicy(const std::string& policy) {
    if (policy == "heading_hold") {
        return {.name = "Hold heading",
                .explanation = "Turns the rover back to where it looked when you let go of the controls. Touching one "
                               "takes over. It cannot stop the rover from drifting."};
    }
    return {.name = policy, .explanation = "Steers while you touch no control. Touching one takes over."};
}

double SecondsSince(Time then, Time now) {
    return std::chrono::duration<double>(std::max(Time::zero(), now - then)).count();
}

std::string Describe(const Motion& motion) {
    std::string text;
    const auto add = [&text](int travel, const char* positive, const char* negative) {
        if (travel != 0) {
            const long percent = std::max(1L, std::lround(std::abs(travel) / kThousandthsPerPercent));
            text += std::format("{}{} {}%", text.empty() ? "" : " + ", travel > 0 ? positive : negative, percent);
        }
    };
    add(motion.forward, "Forward", "Back");
    add(motion.right, "Right", "Left");
    add(motion.up, "Rise", "Dive");
    return text.empty() ? "Centered" : text;
}

float Degrees(float radians) { return radians * 180.0F / std::numbers::pi_v<float>; }

std::string DescribeRoll(const Attitude& attitude) { return DescribeAngle(attitude.roll_rad, "right", "left"); }
std::string DescribePitch(const Attitude& attitude) { return DescribeAngle(attitude.pitch_rad, "up", "down"); }

std::string RoomFor(std::uint64_t free_bytes) {
    const Minutes room = RoomIn(free_bytes);
    const auto hours = std::chrono::duration<double, std::ratio<3600>>(room).count();
    return hours >= 2.0 ? std::format("about {:.0f} hours", std::floor(hours))
                        : std::format("about {:.0f} minutes", std::floor(room.count()));
}

bool LowSpace(std::uint64_t free_bytes) { return RoomIn(free_bytes) < kLowSpace; }

}  // namespace xiaobots::powerray
