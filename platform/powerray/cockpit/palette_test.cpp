#include "platform/powerray/cockpit/palette.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <string>

#include "gtest/gtest.h"

// Whether every text can be read: https://www.w3.org/TR/WCAG22/ defines the contrast between
// two colors, from 1 for the same one to 21 for black and white, and says how much is enough.

namespace xiaobots::powerray::ui {
namespace {

constexpr double kEnough = 4.5;  // for normal texts
constexpr double kPlenty = 7.0;  // for people who see badly, or for everybody in the sun
constexpr double kForSymbols = 3.0;

double Linear(double channel) {
    return channel <= 0.04045 ? channel / 12.92 : std::pow((channel + 0.055) / 1.055, 2.4);
}

double Luminance(const ImVec4& color) {
    return 0.2126 * Linear(color.x) + 0.7152 * Linear(color.y) + 0.0722 * Linear(color.z);
}

double Contrast(const ImVec4& one, const ImVec4& other) {
    const double first = Luminance(one);
    const double second = Luminance(other);
    return (std::max(first, second) + 0.05) / (std::min(first, second) + 0.05);
}

/// What one sees when a translucent color lies on another one.
ImVec4 Over(const ImVec4& top, const ImVec4& below) {
    const ImVec4 mixed = below + (top - below) * ImVec4(top.w, top.w, top.w, 0.0F);
    return {mixed.x, mixed.y, mixed.z, 1.0F};
}

TEST(PaletteTest, KnowsWhatContrastIs) {
    EXPECT_NEAR(Contrast(Rgb(0, 0, 0), kWhite), 21.0, 0.01);
    EXPECT_NEAR(Contrast(Rgb(119, 119, 119), kWhite), 4.48, 0.01);
}

class PaletteTest : public ::testing::TestWithParam<bool> {
protected:
    const Palette& colors = GetParam() ? kNight : kDay;
};

TEST_P(PaletteTest, TextsCanBeReadOnPanelsAndButtons) {
    EXPECT_GE(Contrast(colors.text, colors.panel), kPlenty);
    EXPECT_GE(Contrast(colors.text, colors.button), kPlenty);
    EXPECT_GE(Contrast(colors.text, colors.hovered), kPlenty);
    EXPECT_GE(Contrast(colors.text, colors.pressed), kEnough);
    EXPECT_GE(Contrast(colors.quiet, colors.panel), kPlenty);
    EXPECT_GE(Contrast(colors.quiet, colors.button), kEnough);
}

TEST_P(PaletteTest, ColoredTextsAndSymbolsCanBeRead) {
    for (const Tone& tone : {colors.chosen, colors.ending, colors.good, colors.caution, colors.danger}) {
        EXPECT_GE(Contrast(tone.text, tone.fill), kEnough);
        EXPECT_GE(Contrast(tone.ink, colors.panel), kEnough);
        EXPECT_GE(Contrast(tone.ink, colors.button), kForSymbols);
    }
}

INSTANTIATE_TEST_SUITE_P(Palettes, PaletteTest, ::testing::Bool(),
                         [](const auto& info) { return std::string(info.param ? "Night" : "Day"); });

TEST(PlateTest, TextsOnThePictureCanBeReadHoweverBrightItIs) {
    const ImVec4 plate = Over(kPlate, kWhite);
    EXPECT_GE(Contrast(kOnPlate, plate), kPlenty);
    EXPECT_GE(Contrast(kOnPlate, Over(kPlateButton, plate)), kEnough);
}

}  // namespace
}  // namespace xiaobots::powerray::ui
