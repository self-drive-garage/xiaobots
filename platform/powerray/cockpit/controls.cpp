#include "platform/powerray/cockpit/controls.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <functional>
#include <initializer_list>
#include <iterator>

#include "platform/powerray/cockpit/sticks.hpp"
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
    const auto between = [](bool one, bool other) { return static_cast<double>(one) - static_cast<double>(other); };
    return {.forward = between(forward, back), .right = between(right, left), .up = between(rise, dive)};
}

std::array<bool, kDirections.size()> ToKeys(const Axes& axes) {
    return {axes.forward > 0, axes.right < 0, axes.forward < 0, axes.right > 0, axes.up > 0, axes.up < 0};
}

bool IsPressed(ImGuiKey key) { return ImGui::IsKeyPressed(key, /*repeat=*/false); }

/// The keyboard belongs to the window in front, and to a field in which somebody types.
bool Pressed(const View& view, std::initializer_list<ImGuiKey> keys) {
    return !view.replay && view.focused && !ImGui::GetIO().WantTextInput && std::ranges::any_of(keys, IsPressed);
}
/// The controller belongs to the rover: while the laptop steers, any window may be in front.
bool Pressed(const View& view, PadButton button) {
    return (view.focused || view.helm->steering) && view.controller.pressed.contains(button);
}

/// One of a few steps, after a button for less or for more was pressed.
std::optional<std::size_t> Moved(std::size_t from, std::size_t count, bool less, bool more) {
    return less && from > 0           ? std::optional(from - 1)
           : more && from + 1 < count ? std::optional(from + 1)
                                      : std::nullopt;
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

const ControllerView& Controls::Read(const std::optional<Gamepad>& gamepad, Outbox& out, Time now) {
    const auto among_keys = [](bool (*test)(ImGuiKey)) {
        return !ImGui::GetIO().WantTextInput && std::ranges::any_of(kDirections, test, &Direction::key);
    };
    const ControllerView before = controller_.view();
    controller_.Update(gamepad, among_keys(ImGui::IsKeyDown));
    const ControllerView& view = controller_.view();
    key_took_over_ = before.in_use && !view.in_use && among_keys(IsPressed);
    if (view.connected && !before.connected) {
        out.events.Publish({now, ControllerConnected{.name = view.name}});
    } else if (before.connected && !view.connected) {
        out.events.Publish({now, ControllerLost{.name = before.name}});
        if (before.in_use) {
            out.commands.Publish(StopMoving{});  // The pilot could not switch off the policy any more.
        }
    }
    return view;
}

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
    if (view.controller.in_use) {
        DrawController(view, {x, corner.y});
    } else {
        DrawKeys(view, {x, corner.y});
    }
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

// ---- Moving the rover ------------------------------------------------------------------------

std::string Controls::WhyPaused(const View& view, const Dialogs& dialogs) {
    if (!view.focused) {
        away_at_ = view.now;
    }
    if (dialogs.open()) {
        return "a question is open";
    }
    if (view.controller.in_use) {
        return view.controller.counts ? "" : "let go of the controls first";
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

void Controls::DrawController(const View& view, ImVec2 corner) {
    constexpr float kStop = 27.0F;
    constexpr float kSticks = 2.0F * kRow - kStop;
    const bool usable = SituationOf(view) == Situation::kDriving;
    held_button_.reset();
    mouse_steers_ = false;
    DrawSticks(view, corner, {kKeysWidth, kSticks}, usable);
    ui::PlaceAt(corner + ImVec2(0.0F, kSticks + kRowGap));
    ui::Button("Stop", usable,
               {.size = {kKeysWidth, kStop},
                .symbol = ui::Symbol::kRing,
                .chosen = usable && (stop_held_ || view.controller.held.contains(PadButton::kCircle))});
    stop_held_ = usable && ImGui::IsItemActive();
    ui::Hint(
        "Centers the rover's sticks and switches the policy off. Letting go of the controller's sticks stops too.");
}

void Controls::SendInput(const View& view, Outbox& out, const std::string& paused) {
    const HelmState& helm = *view.helm;
    const ControllerView& controller = view.controller;
    std::array<bool, kDirections.size()> held{};
    std::ranges::transform(kDirections, held.begin(), ImGui::IsKeyDown, &Direction::key);
    const bool all_released = std::ranges::none_of(held, std::identity()) && !mouse_steers_ && !controller.pushed;
    if (!helm.steering) {
        if (paused.empty() && (controller.pushed || std::ranges::any_of(kDirections, IsPressed, &Direction::key))) {
            pushed_at_ = view.now;
        }
        return;
    }
    pushed_at_.reset();
    if (held_button_) {
        held.at(*held_button_) = true;
    }
    const bool circle = controller.pressed.contains(PadButton::kCircle) ||
                        (controller.in_use && controller.held.contains(PadButton::kCircle));
    const bool stop = stop_held_ || (paused.empty() &&
                                     (circle || ImGui::IsKeyDown(ImGuiKey_Space) || ImGui::IsKeyDown(ImGuiKey_Escape)));
    if (stop) {
        out.commands.Publish(StopMoving{});
    } else if (key_took_over_) {
        // Whatever the controller still does, this key has only just been pressed. So it counts.
        out.commands.Publish(PilotInput{
            .at = view.now, .generation = helm.generation, .axes = {}, .all_released = true, .paused = paused});
    }
    out.commands.Publish(PilotInput{.at = view.now,
                                    .generation = helm.generation,
                                    .axes = stop                ? Axes{}
                                            : controller.in_use ? controller.axes
                                                                : ToAxes(held),
                                    .all_released = all_released,
                                    .paused = paused});
}

// ---- How strongly they move the rover ---------------------------------------------------------

void Controls::DrawStrength(const View& view, Outbox& out, ImVec2 corner, float width) const {
    constexpr float kNames = 54.0F;
    constexpr float kGap = 2.0F;
    constexpr float kCapGap = 3.0F;
    const HelmState& helm = *view.helm;
    const bool usable = !view.replay;
    const auto each = [&](std::size_t count) {
        return ImVec2((width - kNames + kGap) / static_cast<float>(count) - kGap, kRow);
    };
    /// Returns the middle of its line. The controller's buttons come below it.
    const auto name = [&](ImVec2 row, const char* text, std::initializer_list<ui::Cap> caps) {
        float middle = row.y + kRow / 2.0F;
        if (view.controller.in_use) {
            float x = row.x;
            for (const ui::Cap& cap : caps) {
                x += ui::Draw(cap, {x, middle + kCapGap}) + kCapGap;
            }
            middle -= ui::kCapSize / 2.0F;
        }
        ui::TextAt({row.x, middle}, {0.0F, 0.5F}, text);
        return middle;
    };

    name(corner, "Power", {{.name = "Up and down", .symbol = ui::Symbol::kUpDown}});
    std::vector<std::string> percents;
    std::ranges::transform(kStickStrengths, std::back_inserter(percents),
                           [](int percent) { return std::format("{}%", percent); });
    const auto current =
        static_cast<std::size_t>(std::ranges::find(kStickStrengths, helm.strength_percent) - kStickStrengths.begin());
    ui::PlaceAt(corner + ImVec2(kNames, 0.0F));
    std::optional<std::size_t> strength = ui::Choices("power", percents, current, each(percents.size()), usable);
    ui::Hint("How far a key moves the rover's stick, or a controller's stick that is pushed all the way. The keys - "
             "and = change it too, also while you drive.");
    if (!strength) {
        strength = Moved(current, kStickStrengths.size(),
                         Pressed(view, {ImGuiKey_Minus, ImGuiKey_KeypadSubtract}) || Pressed(view, PadButton::kDown),
                         Pressed(view, {ImGuiKey_Equal, ImGuiKey_KeypadAdd}) || Pressed(view, PadButton::kUp));
    }
    if (strength) {
        out.commands.Publish(SetStickStrength{.percent = kStickStrengths.at(*strength)});
    }

    const ImVec2 second = corner + ImVec2(0.0F, kRow + kRowGap);
    const std::optional<SpeedGear> reported = Current(view.rover->board.speed_gear, view.now);
    // Older recordings do not say which gear was wanted.
    const std::optional<SpeedGear> chosen = view.replay ? reported : helm.gear.chosen;
    const ui::Symbol symbol = view.replay ? ui::Symbol::kNone : SymbolOf(helm.gear, reported);
    const float line = name(second, "Gear", {{.name = "L1"}, {.name = "R1"}});
    ui::Draw(symbol, {second.x + 43.0F, line}, 14.0F,
             symbol == ui::Symbol::kCheck     ? ui::Colors().good.ink
             : symbol == ui::Symbol::kWarning ? ui::Colors().caution.ink
                                              : ui::Colors().quiet);
    static const std::vector<std::string> kGears = {"Low", "Medium", "High"};
    ui::PlaceAt(second + ImVec2(kNames, 0.0F));
    std::optional<std::size_t> gear =
        ui::Choices("gear", kGears, chosen.transform([](SpeedGear at) { return static_cast<std::size_t>(at); }),
                    each(kGears.size()), usable);
    ui::Hint(std::format("The rover's own speed gear: 1, 2 or 4 knots, says its maker. Without a command it stays in "
                         "Low. In High, others found it hard to steer. The rover reports: {}.",
                         reported ? kGears.at(static_cast<std::size_t>(*reported)) : "nothing yet"));
    if (!gear) {
        gear = Moved(static_cast<std::size_t>(helm.gear.chosen), kGears.size(), Pressed(view, PadButton::kL1),
                     Pressed(view, PadButton::kR1));
    }
    if (gear) {
        out.commands.Publish(SetSpeedGear{.gear = kSpeedGears.at(*gear)});
    }
}

// ---- What can be switched on --------------------------------------------------------------------

void Controls::DrawSwitches(const View& view, Outbox& out, ImVec2 corner, float width) const {
    struct Shortcuts {
        ImGuiKey key;
        ui::Cap key_cap;
        PadButton button;
        ui::Cap button_cap;
    };
    constexpr Shortcuts kLights = {.key = ImGuiKey_L,
                                   .key_cap = {.name = "L"},
                                   .button = PadButton::kTriangle,
                                   .button_cap = {.name = "Triangle", .symbol = ui::Symbol::kTriangle}};
    constexpr Shortcuts kPolicy = {.key = ImGuiKey_H,
                                   .key_cap = {.name = "H"},
                                   .button = PadButton::kSquare,
                                   .button_cap = {.name = "Square", .symbol = ui::Symbol::kSquare}};
    const HelmState& helm = *view.helm;
    const auto flipped = [&](const char* label, const Shortcuts& shortcuts, bool on, bool usable) {
        const ui::Cap& cap = view.controller.in_use ? shortcuts.button_cap : shortcuts.key_cap;
        const bool clicked = ui::Switch(label, cap, on, {width, kRow}, usable);
        return clicked || (usable && (Pressed(view, {shortcuts.key}) || Pressed(view, shortcuts.button)));
    };
    // Older recordings do not say what was asked for before they began.
    const bool light = view.replay ? Current(view.rover->board.light_percent, view.now).value_or(0) > 0 : helm.light.on;
    ui::PlaceAt(corner);
    if (flipped("Lights", kLights, light, !view.replay && helm.light.available)) {
        out.commands.Publish(RequestLight{.generation = helm.generation, .on = !helm.light.on});
    }
    ui::Hint("The lights at the front of the rover. " + helm.light.status + ".");
    if (helm.policy.empty()) {
        return;
    }
    ui::PlaceAt(corner + ImVec2(0.0F, kRow + kRowGap));
    const auto [name, explanation] = DescribePolicy(helm.policy);
    if (flipped(name.c_str(), kPolicy, helm.assist_on, !view.replay && (helm.can_assist || helm.assist_on))) {
        out.commands.Publish(SetAssist{.generation = helm.generation, .on = !helm.assist_on});
    }
    ui::Hint(explanation + " " + helm.assist_status + ".");
}

// ---- Starting and ending a dive ------------------------------------------------------------------

void Controls::DrawMainButton(const View& view, Outbox& out, Dialogs& dialogs, ImVec2 corner, ImVec2 size) {
    const HelmState& helm = *view.helm;
    const Situation situation = SituationOf(view);
    const bool motors_on = situation == Situation::kMotorsOn;
    const bool can_start = helm.can_start && !dialogs.open();

    // A button of the controller ends a dive whenever the motors may be on, whoever steers, and
    // whichever window is in front. It starts something only in the window that the pilot sees.
    const bool can_end = helm.steering || MotorsMayBeOn(view);
    const Press end_press = end_press_.Update(view.controller, PadButton::kOptions, can_end, view.now);
    const Press take_over_press =
        take_over_press_.Update(view.controller, PadButton::kOptions, motors_on && can_start && view.focused, view.now);

    const bool prompts = view.controller.in_use;
    const float text = size.x < 150.0F ? 16.0F : 19.0F;
    ui::ButtonLook start{.size = size,
                         .tone = ui::Colors().chosen,
                         .symbol = ui::Symbol::kPlay,
                         .text = text,
                         .note = prompts && view.focused ? "Press OPTIONS" : ""};
    ui::ButtonLook end{.size = size,
                       .tone = ui::Colors().ending,
                       .symbol = ui::Symbol::kStop,
                       .text = text,
                       .note = prompts ? "Hold OPTIONS" : "",
                       .progress = end_press_.progress()};
    bool ends = end_press == Press::kLong;
    ui::PlaceAt(corner);
    if (motors_on) {
        start.size.y = end.size.y = kRow;
        if (ui::Button("Take over", can_start, start) || take_over_press == Press::kShort) {
            out.commands.Publish(TakeOver{.generation = helm.generation});
        }
        ui::Hint("The motors are on already. From now on the laptop steers, and not the handset.");
        ui::PlaceAt(corner + ImVec2(0.0F, kRow + kRowGap));
        ends |= ui::Button("End dive", true, end);
        ui::Hint("Switches the motors off.");
    } else if (can_end && situation != Situation::kEnding) {
        ends |= ui::Button("End dive", true, end);
        ui::Hint(situation == Situation::kNotConnected
                     ? "The rover is silent. The laptop tries to switch its motors off all the same."
                     : "Centers the sticks and switches the motors off.");
    } else {
        const bool pressed = view.focused && view.controller.pressed.contains(PadButton::kOptions);
        if (ui::Button("Start dive", can_start, start) || (can_start && pressed)) {
            dialogs.AskToStart(view, out);
        }
        if (!helm.can_start) {
            ui::Hint(situation == Situation::kEnding ? "Waiting until the motors are off."
                                                     : "The rover is not connected.");
        }
    }
    if (ends) {
        out.commands.Publish(EndDive{});
    }
}

}  // namespace xiaobots::powerray
