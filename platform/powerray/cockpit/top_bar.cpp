#include "platform/powerray/cockpit/top_bar.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <string>

#include "platform/powerray/cockpit/instruments.hpp"
#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

constexpr float kMargin = 12.0F;
constexpr float kGap = 8.0F;
constexpr float kButton = 34.0F;
constexpr float kSmallWidth = 1000.0F;

ImDrawList& Canvas() { return *ImGui::GetWindowDrawList(); }
ImU32 Packed(const ImVec4& color) { return ImGui::GetColorU32(color); }

ui::Symbol SymbolOf(Situation situation) {
    switch (situation) {
        case Situation::kNotConnected:
            return ui::Symbol::kCross;
        case Situation::kMotorsOff:
            return ui::Symbol::kRing;
        case Situation::kStarting:
        case Situation::kEnding:
            return ui::Symbol::kDots;
        case Situation::kDriving:
            return ui::Symbol::kPlay;
        case Situation::kPaused:
            return ui::Symbol::kPause;
        case Situation::kMotorsOn:
            break;
    }
    return ui::Symbol::kWarning;
}

/// Says that this is not a real dive. It has no color, because nothing is wrong. Returns its
/// right edge.
float DrawMode(ImVec2 left, std::string_view text) {
    constexpr float kHeight = 32.0F;
    constexpr float kPadding = 14.0F;
    const ui::Look look{.size = 16.0F};
    const ImVec2 corner(left.x, left.y - kHeight / 2.0F);
    const ImVec2 size(ui::SizeOf(text, look).x + 2.0F * kPadding, kHeight);
    Canvas().AddRect(corner, corner + size, Packed(ui::Colors().text), kHeight / 2.0F, 1.5F);
    ui::TextAt({corner.x + kPadding, left.y}, {0.0F, 0.5F}, text, look);
    return corner.x + size.x;
}

/// A text in a colored field. Returns its right edge.
float DrawBadge(ImVec2 left, std::string_view text, ui::Symbol symbol, const ui::Tone& tone) {
    constexpr float kHeight = 32.0F;
    constexpr float kSymbol = 16.0F;
    const ui::Look look{.size = 16.0F, .color = tone.text};
    const float text_width = ui::SizeOf(text, look).x;
    const float before = 12.0F + kSymbol + 8.0F;
    const ImVec2 corner(left.x, left.y - kHeight / 2.0F);
    const ImVec2 size(before + text_width + 14.0F, kHeight);
    Canvas().AddRectFilled(corner, corner + size, Packed(tone.fill), kHeight / 2.0F);
    ui::Draw(symbol, {corner.x + 12.0F + kSymbol / 2.0F, left.y}, kSymbol, tone.text);
    ui::TextAt({corner.x + before, left.y}, {0.0F, 0.5F}, text, look);
    return corner.x + size.x;
}

/// Returns its left edge.
float DrawBattery(const View& view, ImVec2 right, bool small) {
    constexpr ImVec2 kCase = {30.0F, 15.0F};
    constexpr float kWall = 2.0F;
    const std::optional<Battery> battery = Current(view.rover->board.battery, view.now);
    const std::optional<int> percent = battery ? battery->percent : std::nullopt;
    if (!small && battery && battery->amps) {
        const std::string amps = std::format("{:.0f} A", *battery->amps);
        ui::TextAt(right, {1.0F, 0.5F}, amps, ui::Quiet());
        right.x -= ui::SizeOf("00 A", ui::Quiet()).x + kGap;  // as wide for every number
    }
    const std::string text = percent ? std::format("{}%", *percent) : "–";
    const ImVec2 needed = ui::SizeOf(text);
    ui::TextAt(right, {1.0F, 0.5F}, text);

    const ui::Palette& palette = ui::Colors();
    const ImVec4 ink = !percent         ? palette.quiet
                       : *percent <= 15 ? palette.danger.ink
                       : *percent <= 30 ? palette.caution.ink
                                        : palette.text;
    const ImVec2 corner(std::floor(right.x - needed.x - kCase.x - 8.0F), std::floor(right.y - kCase.y / 2.0F));
    Canvas().AddRect(corner, corner + kCase, Packed(ink), 3.0F, kWall);
    Canvas().AddRectFilled({corner.x + kCase.x + 1.0F, right.y - 3.5F}, {corner.x + kCase.x + 3.5F, right.y + 3.5F},
                           Packed(ink), 1.0F);
    const float full = kCase.x - 2.0F * (kWall + 1.5F);
    const ImVec2 inside = corner + ImVec2(kWall + 1.5F, kWall + 1.5F);
    Canvas().AddRectFilled(inside,
                           inside + ImVec2(full * static_cast<float>(std::clamp(percent.value_or(0), 0, 100)) / 100.0F,
                                           kCase.y - 2.0F * (kWall + 1.5F)),
                           Packed(ink), 1.0F);
    return corner.x;
}

void DrawRecording(const View& view, Outbox& out, ImVec2 corner, const std::string& label, bool active) {
    // Dear ImGui knows a button by its label, and this one changes every second.
    const std::string button = label + "###record";
    ui::PlaceAt(corner);
    const ui::ButtonLook look{.size = {0.0F, kButton},
                              .symbol = active ? ui::Symbol::kStop : ui::Symbol::kRecord,
                              .symbol_color = ui::Colors().danger.ink};
    if (ui::Button(button.c_str(), true, look)) {
        out.recording.Publish(active ? RecorderCommand{view.now, StopRecording{}}
                                     : RecorderCommand{view.now, StartRecording{}});
    }
    ui::Hint(active ? "Recording. Click to stop. It stops by itself when the motors go off."
                    : "Every dive is recorded by itself, from the moment the motors go on. Click to record now.");
}

}  // namespace

void DrawTopBar(const View& view, Outbox& out, Appearance& appearance) {
    const ImVec2 corner = ImGui::GetWindowPos();
    const float width = ImGui::GetWindowWidth();
    const float middle = corner.y + kTopBarHeight / 2.0F;
    const float top = middle - kButton / 2.0F;
    const bool small = width < kSmallWidth;
    const ui::Palette& palette = ui::Colors();
    Canvas().AddLineH(corner.x, corner.x + width, corner.y + kTopBarHeight - 1.0F, Packed(palette.line));

    // ---- On the left: what is going on.
    float left = corner.x + kMargin;
    if (view.replay) {
        left = kGap + DrawMode({left, middle}, "Replay " + MinutesAndSeconds(view.now));
    } else if (view.rover_info->simulated) {
        left = kGap + DrawMode({left, middle}, "Simulation");
    }
    const Situation situation = SituationOf(view);
    left = DrawBadge({left, middle}, Name(situation), SymbolOf(situation), palette.Of(LevelOf(situation)));

    // ---- On the right, from the edge to the middle.
    float right = corner.x + width - kMargin;
    constexpr const char* kDetails = "Details";
    const ui::ButtonLook details{.size = {0.0F, kButton}, .chosen = appearance.details};
    right -= ui::ButtonSize(kDetails, details).x;
    ui::PlaceAt({right, top});
    if (ui::Button(kDetails, true, details)) {
        appearance.details = !appearance.details;
    }
    right -= kGap + kButton;
    ui::PlaceAt({right, top});
    const ui::ButtonLook light{.size = {kButton, kButton},
                               .symbol = appearance.night ? ui::Symbol::kSun : ui::Symbol::kMoon};
    if (ui::Button(appearance.night ? "##Day" : "##Night", true, light)) {
        appearance.night = !appearance.night;
    }
    ui::Hint(appearance.night ? "Bright colors, for the sun." : "Dark colors, for the night.");
    if (view.recorder) {
        const auto& active = view.recorder->active;
        // As wide in both cases, so that nothing else moves.
        const std::string label = active ? MinutesAndSeconds(view.now - active->start) : "Record";
        const ui::ButtonLook look{.size = {0.0F, kButton}, .symbol = ui::Symbol::kRecord};
        const float wide = ui::ButtonSize("Record", look).x;
        right -= kGap + wide;
        DrawRecording(view, out, {right, top}, label, active.has_value());
    }
    right = DrawBattery(view, {right - 2.0F * kGap, middle}, small) - kGap;

    // ---- In the middle, as wide as there is room on both sides.
    const float center = corner.x + width / 2.0F;
    const float half = std::floor(std::min({center - left - kGap, right - center, 190.0F}));
    if (half > 60.0F) {
        DrawHeading(view, {center - half, corner.y + 4.0F}, {2.0F * half, kTopBarHeight - 8.0F});
    }
}

}  // namespace xiaobots::powerray
