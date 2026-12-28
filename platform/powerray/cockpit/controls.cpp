#include "platform/powerray/cockpit/controls.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <format>
#include <iterator>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/words.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr float kMargin = 12.0F;
constexpr float kRow = 42.0F;    // the height of a key or a button
constexpr float kRowGap = 4.0F;  // between two of them
constexpr float kSmallWidth = 1000.0F;

/// macOS repeats a key that is held. After another window was in front, such a repetition looks
/// like a new press, so wait until it must have come.
constexpr Time kUntilHeldKeysShow = 500ms;

struct Direction {
    ImGuiKey key;
    const char* letter;
    const char* meaning;
    float column;
    int row;
};
// Left and right turn the rover, because it cannot move sideways.
constexpr std::array<Direction, 6> kDirections = {{{ImGuiKey_W, "W", "Forward", 1.0F, 0},
                                                   {ImGuiKey_A, "A", "Left", 0.0F, 1},
                                                   {ImGuiKey_S, "S", "Back", 1.0F, 1},
                                                   {ImGuiKey_D, "D", "Right", 2.0F, 1},
                                                   {ImGuiKey_R, "R", "Rise", 3.2F, 0},
                                                   {ImGuiKey_F, "F", "Dive", 3.2F, 1}}};
constexpr float kKeyWidth = 52.0F;
constexpr float kKeysWidth = 4.2F * (kKeyWidth + kRowGap) - kRowGap;

Axes ToAxes(const std::array<bool, kDirections.size()>& held) {
    const auto [forward, left, back, right, rise, dive] = held;
    return {.forward = int{forward} - int{back}, .right = int{right} - int{left}, .up = int{rise} - int{dive}};
}

std::array<bool, kDirections.size()> ToKeys(const Axes& axes) {
    return {axes.forward > 0, axes.right < 0, axes.forward < 0, axes.right > 0, axes.up > 0, axes.up < 0};
}

bool AnyDown(ImGuiKey one, ImGuiKey other) { return ImGui::IsKeyDown(one) || ImGui::IsKeyDown(other); }
bool AnyPressed(ImGuiKey one, ImGuiKey other) {
    return ImGui::IsKeyPressed(one, false) || ImGui::IsKeyPressed(other, false);
}

/// Whether the rover drives in the gear that was chosen, next to its name.
ui::Symbol SymbolOf(const GearView& gear, std::optional<SpeedGear> reported) {
    return gear.waiting              ? ui::Symbol::kDots
           : gear.ignored            ? ui::Symbol::kWarning
           : reported == gear.chosen ? ui::Symbol::kCheck
                                     : ui::Symbol::kNone;
}

}  // namespace

bool Controls::pushed_in_vain(Time now) const { return pushed_at_ && now - *pushed_at_ < 4s; }

void Controls::Draw(const View& view, Outbox& out, Dialogs& dialogs) {
    const ImVec2 corner = ImGui::GetWindowPos() + ImVec2(kMargin, (kHeight - 2.0F * kRow - kRowGap) / 2.0F);
    const float width = ImGui::GetWindowWidth() - 2.0F * kMargin;
    const bool small = ImGui::GetWindowWidth() < kSmallWidth;
    const float gap = small ? 11.0F : 32.0F;
    const float strength_width = small ? 228.0F : 290.0F;
    const float switches_width = 152.0F;
    const float main_width = small ? 128.0F : 190.0F;

    const std::string paused = view.replay ? "" : WhyPaused(view, dialogs);
    float x = corner.x;
    DrawKeys(view, {x, corner.y});
    x += kKeysWidth + gap;
    DrawStrength(view, out, {x, corner.y}, strength_width);
    x += strength_width + gap;
    DrawSwitches(view, out, {x, corner.y}, switches_width);
    if (view.replay) {
        return;
    }
    DrawMainButton(view, out, dialogs, {corner.x + width - main_width, corner.y}, {main_width, 2.0F * kRow + kRowGap});
    SendInput(view, out, paused);
}

// ---- The keys --------------------------------------------------------------------------------

std::string Controls::WhyPaused(const View& view, const Dialogs& dialogs) {
    if (!view.focused) {
        away_at_ = view.now;
    }
    if (dialogs.open()) {
        return "a question is open";
    }
    if (away_at_ && view.now - *away_at_ < kUntilHeldKeysShow) {
        return "another window is in front. Click this one to go on";
    }
    const ImGuiKeyChord shortcut = ImGui::GetIO().KeyMods & (ImGuiMod_Ctrl | ImGuiMod_Super | ImGuiMod_Alt);
    return shortcut != 0 ? "Cmd, Ctrl or Option is held" : "";
}

void Controls::DrawKeys(const View& view, ImVec2 corner) {
    const bool usable = !view.replay && SituationOf(view) == Situation::kDriving;
    const auto place = [&](float column, int row) {
        ui::PlaceAt(corner + ImVec2(column * (kKeyWidth + kRowGap), static_cast<float>(row) * (kRow + kRowGap)));
    };
    const std::array<bool, kDirections.size()> commanded = ToKeys(view.helm->axes);
    std::optional<std::size_t> held;
    for (std::size_t i = 0; i < kDirections.size(); ++i) {
        const Direction& direction = kDirections.at(i);
        place(direction.column, direction.row);
        ui::KeyCap(direction.letter, direction.meaning, commanded.at(i), {kKeyWidth, kRow}, usable);
        // Moving away from the key lets it go, and coming back does not press it again.
        const bool pressed = ImGui::IsItemActivated() || (ImGui::IsItemActive() && held_button_ == i);
        if (usable && pressed && ImGui::IsItemHovered()) {
            held = i;
        }
    }
    held_button_ = held;
    mouse_steers_ = usable && ImGui::IsMouseDown(ImGuiMouseButton_Left) && (mouse_steers_ || held);
    if (!view.replay) {
        place(0.0F, 0);
        ui::KeyCap("Space", "Stop", usable && (stop_held_ || ImGui::IsKeyDown(ImGuiKey_Space)), {kKeyWidth, kRow},
                   usable);
        stop_held_ = usable && ImGui::IsItemActive();
        ui::Hint("Centers the sticks and switches the policy off. Esc does the same. Letting go of a key stops too.");
    }
}

void Controls::SendInput(const View& view, Outbox& out, const std::string& paused) {
    const HelmState& helm = *view.helm;
    std::array<bool, kDirections.size()> held{};
    std::ranges::transform(kDirections, held.begin(), [](const Direction& to) { return ImGui::IsKeyDown(to.key); });
    const bool keys_up = std::ranges::none_of(held, [](bool down) { return down; });
    if (!helm.steering) {
        const bool pushed = paused.empty() && std::ranges::any_of(kDirections, [](const Direction& to) {
                                return ImGui::IsKeyPressed(to.key, false);
                            });
        if (pushed) {
            pushed_at_ = view.now;
        }
        return;
    }
    pushed_at_.reset();
    if (held_button_) {
        held.at(*held_button_) = true;
    }
    const bool stop = stop_held_ || (paused.empty() && AnyDown(ImGuiKey_Space, ImGuiKey_Escape));
    if (stop) {
        out.commands.Publish(StopMoving{});
    }
    out.commands.Publish(PilotInput{.at = view.now,
                                    .generation = helm.generation,
                                    .axes = stop ? Axes{} : ToAxes(held),
                                    .all_released = keys_up && !mouse_steers_,
                                    .paused = paused});
}

// ---- How strongly they move the rover ---------------------------------------------------------

void Controls::DrawStrength(const View& view, Outbox& out, ImVec2 corner, float width) const {
    constexpr float kNames = 54.0F;
    constexpr float kGap = 2.0F;
    const HelmState& helm = *view.helm;
    const bool usable = !view.replay;
    const auto each = [&](std::size_t count) {
        return ImVec2((width - kNames + kGap) / static_cast<float>(count) - kGap, kRow);
    };

    ui::TextAt(corner + ImVec2(0.0F, kRow / 2.0F), {0.0F, 0.5F}, "Power");
    std::vector<std::string> percents;
    std::ranges::transform(kStickStrengths, std::back_inserter(percents),
                           [](int percent) { return std::format("{}%", percent); });
    const auto current =
        static_cast<std::size_t>(std::ranges::find(kStickStrengths, helm.strength_percent) - kStickStrengths.begin());
    ui::PlaceAt(corner + ImVec2(kNames, 0.0F));
    std::optional<std::size_t> strength = ui::Choices("power", percents, current, each(percents.size()), usable);
    ui::Hint("How far a key moves the stick. The keys - and = change it too, also while you drive.");
    if (usable && view.focused && !ImGui::GetIO().WantTextInput) {
        if (AnyPressed(ImGuiKey_Minus, ImGuiKey_KeypadSubtract) && current > 0) {
            strength = current - 1;
        } else if (AnyPressed(ImGuiKey_Equal, ImGuiKey_KeypadAdd) && current + 1 < kStickStrengths.size()) {
            strength = current + 1;
        }
    }
    if (strength) {
        out.commands.Publish(SetStickStrength{.percent = kStickStrengths.at(*strength)});
    }

    const ImVec2 second = corner + ImVec2(0.0F, kRow + kRowGap);
    const std::optional<SpeedGear> reported = Current(view.rover->board.speed_gear, view.now);
    // Older recordings do not say which gear was wanted.
    const std::optional<SpeedGear> chosen = view.replay ? reported : helm.gear.chosen;
    const ui::Symbol symbol = view.replay ? ui::Symbol::kNone : SymbolOf(helm.gear, reported);
    ui::TextAt(second + ImVec2(0.0F, kRow / 2.0F), {0.0F, 0.5F}, "Gear");
    ui::Draw(symbol, second + ImVec2(43.0F, kRow / 2.0F), 14.0F,
             symbol == ui::Symbol::kCheck     ? ui::Colors().good.ink
             : symbol == ui::Symbol::kWarning ? ui::Colors().caution.ink
                                              : ui::Colors().quiet);
    static const std::vector<std::string> kGears = {"Low", "Medium", "High"};
    ui::PlaceAt(second + ImVec2(kNames, 0.0F));
    const auto gear =
        ui::Choices("gear", kGears, chosen.transform([](SpeedGear at) { return static_cast<std::size_t>(at); }),
                    each(kGears.size()), usable);
    ui::Hint(std::format("The rover's own speed gear: 1, 2 or 4 knots, says its maker. Without a command it stays in "
                         "Low. In High, others found it hard to steer. The rover reports: {}.",
                         reported ? kGears.at(static_cast<std::size_t>(*reported)) : "nothing yet"));
    if (gear) {
        out.commands.Publish(SetSpeedGear{.gear = kSpeedGears.at(*gear)});
    }
}

// ---- What can be switched on --------------------------------------------------------------------

void Controls::DrawSwitches(const View& view, Outbox& out, ImVec2 corner, float width) const {
    const HelmState& helm = *view.helm;
    const bool keys = !view.replay && view.focused && !ImGui::GetIO().WantTextInput;
    const auto flipped = [&](const char* label, const char* letter, ImGuiKey key, bool on, bool usable) {
        const bool clicked = ui::Switch(label, letter, on, {width, kRow}, usable);
        return clicked || (keys && usable && ImGui::IsKeyPressed(key, false));
    };
    // Older recordings do not say what was asked for before they began.
    const bool light = view.replay ? Current(view.rover->board.light_percent, view.now).value_or(0) > 0 : helm.light.on;
    ui::PlaceAt(corner);
    if (flipped("Lights", "L", ImGuiKey_L, light, !view.replay && helm.light.available)) {
        out.commands.Publish(RequestLight{.generation = helm.generation, .on = !helm.light.on});
    }
    ui::Hint("The lights at the front of the rover. " + helm.light.status + ".");
    if (helm.policy.empty()) {
        return;
    }
    ui::PlaceAt(corner + ImVec2(0.0F, kRow + kRowGap));
    const auto [name, explanation] = DescribePolicy(helm.policy);
    if (flipped(name.c_str(), "H", ImGuiKey_H, helm.assist_on, !view.replay && (helm.can_assist || helm.assist_on))) {
        out.commands.Publish(SetAssist{.generation = helm.generation, .on = !helm.assist_on});
    }
    ui::Hint(explanation + " " + helm.assist_status + ".");
}

// ---- Starting and ending a dive ------------------------------------------------------------------

void Controls::DrawMainButton(const View& view, Outbox& out, Dialogs& dialogs, ImVec2 corner, ImVec2 size) const {
    const HelmState& helm = *view.helm;
    const Situation situation = SituationOf(view);
    const float text = size.x < 150.0F ? 16.0F : 19.0F;
    const ui::Palette& palette = ui::Colors();
    const ui::ButtonLook start{.size = size, .tone = palette.chosen, .symbol = ui::Symbol::kPlay, .text = text};
    ui::ButtonLook end = start;
    end.tone = palette.ending;
    end.symbol = ui::Symbol::kStop;

    ui::PlaceAt(corner);
    const bool may_be_on = situation == Situation::kNotConnected && helm.motors_may_be_on;
    if (helm.steering || may_be_on) {
        if (ui::Button("End dive", true, end)) {
            out.commands.Publish(EndDive{});
        }
        ui::Hint(may_be_on ? "The rover is silent. The laptop tries to switch its motors off all the same."
                           : "Centers the sticks and switches the motors off.");
        return;
    }
    if (situation == Situation::kMotorsOn) {
        ui::ButtonLook take_over = start;
        take_over.size.y = end.size.y = kRow;
        if (ui::Button("Take over", helm.can_start && !dialogs.open(), take_over)) {
            out.commands.Publish(StartDive{.generation = helm.generation});
        }
        ui::Hint("The motors are on already. From now on the laptop steers, and not the handset.");
        ui::PlaceAt(corner + ImVec2(0.0F, kRow + kRowGap));
        if (ui::Button("End dive", true, end)) {
            out.commands.Publish(EndDive{});
        }
        ui::Hint("Switches the motors off.");
        return;
    }
    if (ui::Button("Start dive", helm.can_start && !dialogs.open(), start)) {
        dialogs.AskToStart(view, out);
    }
    if (!helm.can_start) {
        ui::Hint(situation == Situation::kEnding ? "Waiting until the motors are off." : "The rover is not connected.");
    }
}

}  // namespace xiaobots::powerray
