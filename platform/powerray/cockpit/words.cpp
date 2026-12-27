#include "platform/powerray/cockpit/words.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>

namespace xiaobots::powerray {
namespace {

constexpr int kFullTravel = 1000;

struct Axis {
    int value;
    const char* name;
    const char* plus;
    const char* minus;
};

}  // namespace

std::string MinutesAndSeconds(Time duration) {
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(duration).count();
    return std::format("{:02}:{:02}", seconds / 60, seconds % 60);
}

double SecondsSince(Time then, Time now) {
    return std::chrono::duration<double>(std::max(Time::zero(), now - then)).count();
}

std::string Describe(const StickReport& sticks) {
    if (sticks.centered()) {
        return "Neutral";
    }
    const auto& [up, right, forward, spare] = sticks.axes;
    std::string text;
    const auto add = [&text](const std::string& part) { text += (text.empty() ? "" : " + ") + part; };
    for (const Axis& axis : {Axis{forward, "z", "Forward", "Reverse"}, Axis{right, "y", "Turn right", "Turn left"},
                             Axis{up, "x", "Rise", "Dive"}}) {
        const int travel = std::abs(axis.value);
        if (travel > kFullTravel) {
            add(std::format("{} {}", axis.name, axis.value));
        } else if (travel > 0) {
            add(std::format("{} {}%", axis.value > 0 ? axis.plus : axis.minus, static_cast<float>(travel) / 10.0F));
        }
    }
    if (spare != 0) {
        add(std::format("r {}", spare));
    }
    if (sticks.buttons != 0) {
        add(std::format("Buttons {:#x}", sticks.buttons));
    }
    return text;
}

std::string DescribeMotion(const Motion& motion) {
    return Describe({.axes = {motion.up, motion.right, motion.forward, 0}});
}

std::string DescribeRaw(const StickReport& sticks) {
    if (sticks.centered()) {
        return "Neutral";
    }
    const auto& [x, y, z, r] = sticks.axes;
    const std::string buttons = sticks.buttons == 0 ? "" : std::format(" buttons={:#x}", sticks.buttons);
    return std::format("x={} y={} z={} r={}{}", x, y, z, r, buttons);
}

std::optional<std::string> CompareSticks(const std::optional<StickReport>& sent, const std::optional<StickReport>& echo,
                                         Time now) {
    if (!sent || !echo || now - sent->at > kStickFresh || now - echo->at > kStickFresh) {
        return std::nullopt;
    }
    return sent->axes == echo->axes ? "Latest axes agree" : "Latest axes differ";
}

}  // namespace xiaobots::powerray
