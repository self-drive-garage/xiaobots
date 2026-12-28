#pragma once

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/level.hpp"

// The colors of the window. palette_test.cpp checks that every text on them can be read.

namespace xiaobots::powerray::ui {

constexpr ImVec4 Rgb(int red, int green, int blue) {
    return {static_cast<float>(red) / 255.0F, static_cast<float>(green) / 255.0F, static_cast<float>(blue) / 255.0F,
            1.0F};
}

/// A color that always means the same.
struct Tone {
    ImVec4 fill;  // of a button or a message
    ImVec4 text;  // on that fill
    ImVec4 ink;   // of a symbol or a text directly on a panel
};

struct Palette {
    ImVec4 panel;  // the bars, cards and dialogs
    ImVec4 text;
    ImVec4 quiet;  // of texts that are less important
    ImVec4 line;   // of borders
    ImVec4 button;
    ImVec4 hovered;
    ImVec4 pressed;
    Tone chosen;  // what is switched on, and the next step
    Tone ending;  // ends something: easy to find, but not an alarm
    Tone good;
    Tone caution;
    Tone danger;

    /// kNeutral looks like a button.
    constexpr Tone Of(Level level) const {
        switch (level) {
            case Level::kGood:
                return good;
            case Level::kCaution:
                return caution;
            case Level::kDanger:
                return danger;
            case Level::kNeutral:
                break;
        }
        return {.fill = button, .text = text, .ink = quiet};
    }
};

inline constexpr ImVec4 kWhite = Rgb(255, 255, 255);
inline constexpr ImVec4 kInk = Rgb(12, 19, 26);

/// Dark on light, for a screen in the sun.
inline constexpr Palette kDay = {
    .panel = Rgb(246, 248, 250),
    .text = kInk,
    .quiet = Rgb(66, 78, 89),
    .line = Rgb(186, 196, 205),
    .button = Rgb(222, 228, 234),
    .hovered = Rgb(207, 215, 223),
    .pressed = Rgb(188, 199, 209),
    .chosen = {.fill = Rgb(10, 82, 156), .text = kWhite, .ink = Rgb(10, 82, 156)},
    .ending = {.fill = kInk, .text = kWhite, .ink = kInk},
    .good = {.fill = Rgb(12, 104, 60), .text = kWhite, .ink = Rgb(12, 104, 60)},
    .caution = {.fill = Rgb(255, 190, 61), .text = kInk, .ink = Rgb(135, 77, 0)},
    .danger = {.fill = Rgb(184, 26, 26), .text = kWhite, .ink = Rgb(178, 24, 24)},
};

/// Light on dark, which does not blind at night.
inline constexpr Palette kNight = {
    .panel = Rgb(18, 24, 30),
    .text = Rgb(232, 238, 243),
    .quiet = Rgb(163, 177, 188),
    .line = Rgb(58, 70, 80),
    .button = Rgb(43, 54, 64),
    .hovered = Rgb(56, 69, 81),
    .pressed = Rgb(70, 86, 100),
    .chosen = {.fill = Rgb(134, 196, 255), .text = kInk, .ink = Rgb(134, 196, 255)},
    .ending = {.fill = Rgb(80, 96, 110), .text = kWhite, .ink = Rgb(163, 177, 188)},
    .good = {.fill = Rgb(109, 211, 155), .text = kInk, .ink = Rgb(109, 211, 155)},
    .caution = {.fill = Rgb(250, 189, 72), .text = kInk, .ink = Rgb(250, 189, 72)},
    .danger = {.fill = Rgb(255, 138, 128), .text = kInk, .ink = Rgb(255, 138, 128)},
};

/// On the picture, which can have any color: white on a dark plate, by day and by night.
inline constexpr ImVec4 kPlate = {0.0F, 0.0F, 0.0F, 0.70F};
inline constexpr ImVec4 kPlateButton = {1.0F, 1.0F, 1.0F, 0.14F};  // on that plate
inline constexpr ImVec4 kOnPlate = kWhite;

}  // namespace xiaobots::powerray::ui
