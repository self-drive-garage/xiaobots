#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/palette.hpp"

// The few pieces that the window is made of. They are drawn with Dear ImGui, which builds the
// whole window anew for every frame.

namespace xiaobots::powerray::ui {

struct Extras;
struct Shown;
using Transcript = std::vector<Shown>;

/// Owns Dear ImGui's state, with our font. Every kind of window needs one.
class Style {
public:
    Style();
    ~Style();
    Style(const Style&) = delete;
    Style& operator=(const Style&) = delete;

private:
    struct Destroy {
        void operator()(ImGuiContext* context) const { ImGui::DestroyContext(context); }
    };
    std::unique_ptr<Extras> extras_;
    std::unique_ptr<ImGuiContext, Destroy> context_;
};

/// The colors of everything that is drawn from now on.
void Use(const Palette& palette);
const Palette& Colors();

// ---- Symbols ----------------------------------------------------------------------------

enum class Symbol : std::uint8_t {
    kNone,
    kCheck,
    kCross,
    kWarning,
    kDots,
    kRing,
    kPlay,
    kPause,
    kRecord,
    kStop,
    kSun,
    kMoon,
    // On the buttons of a PlayStation controller, together with kCross and kRing.
    kTriangle,
    kSquare,
    kUpDown,  // its direction buttons
};
Symbol SymbolOf(Level level);
/// Draws it at a fixed place, `size` high and wide.
void Draw(Symbol symbol, ImVec2 middle, float size, const ImVec4& color);

// ---- Texts ------------------------------------------------------------------------------

struct Look {
    float size = 15.0F;
    std::optional<ImVec4> color = {};  // or the usual one
};
/// For what is less important.
Look Quiet(float size = 13.0F);
inline constexpr float kTitleSize = 18.0F;

void Text(std::string_view text, const Look& look = {});
/// The same, but a text that is too long continues on the next line.
void Paragraph(std::string_view text, const Look& look = {});
/// The same at a fixed place, which does not move the place where the next widget goes.
/// `anchor` says which part of the text comes there: {0, 0} is its corner at the top left,
/// {0.5, 0.5} its middle. It is broken into lines of `width`, unless that is 0.
void TextAt(ImVec2 place, ImVec2 anchor, std::string_view text, const Look& look = {}, float width = 0.0F);
ImVec2 SizeOf(std::string_view text, const Look& look = {}, float width = 0.0F);
/// Cuts `text` so that it is not wider than `width`.
std::string Shortened(std::string text, float width, const Look& look = {});

// ---- Widgets ----------------------------------------------------------------------------
//
// A label's part after "##" is not shown.

/// What to press for something: a key of the keyboard, or a button of a controller.
struct Cap {
    std::string_view name;          // "L", or "Triangle" if it shows a symbol
    Symbol symbol = Symbol::kNone;  // in a round cap, instead of the name
};
/// Draws it at a fixed place, and returns how wide it is.
float Draw(const Cap& cap, ImVec2 corner);
inline constexpr float kCapSize = 18.0F;

struct ButtonLook {
    ImVec2 size = {};               // 0 fits the label
    std::optional<Tone> tone = {};  // a button that stands out
    Symbol symbol = Symbol::kNone;
    std::optional<ImVec4> symbol_color = {};
    float text = 15.0F;
    bool chosen = false;         // it is lit, also while it cannot be used
    std::string_view note = {};  // a small second line, such as what to press on the controller
    float progress = 0.0F;       // from 0 to 1, of something that has to be held
};
/// Returns true when it was clicked. A double click is one click here, because the first half may
/// have changed what the button does.
bool Button(const char* label, bool enabled = true, const ButtonLook& look = {});
ImVec2 ButtonSize(std::string_view label, const ButtonLook& look = {});
/// Several buttons side by side, one of which is chosen. Returns the one that was clicked.
std::optional<std::size_t> Choices(const char* id, std::span<const std::string> labels,
                                   std::optional<std::size_t> chosen, ImVec2 each, bool enabled = true);
/// Something that is on or off, and what else switches it. Returns true when it was clicked.
bool Switch(const char* label, const Cap& cap, bool on, ImVec2 size, bool enabled = true);
/// A key of the keyboard, and what it does. It is lit while it is pressed. ImGui::IsItemActive()
/// tells whether the mouse holds it.
void KeyCap(const char* key, const char* meaning, bool lit, ImVec2 size, bool enabled);
/// A small word that is lit while something happens.
void Lamp(const char* text, bool lit, ImVec2 corner, ImVec2 size);
/// A field for one line of at most `limit` characters, as wide as the dialog.
void TextField(const char* label, const char* hint, std::string& text, int limit);
/// A line that opens and closes a part of a panel. Returns true while it is open.
bool Section(const char* title, bool open_at_first);
/// Explains the last widget when the mouse rests on it, also while it is disabled.
void Hint(std::string_view text);

// ---- Placing them -----------------------------------------------------------------------

/// The next widget goes to a fixed place of the window.
inline void PlaceAt(ImVec2 corner) { ImGui::SetCursorScreenPos(corner); }

/// A fixed part of the window, from here to the end of the scope. One that is drawn first
/// lies in front of those that follow.
class Panel {
public:
    struct Place {
        ImVec2 position = {};
        ImVec2 anchor = {};  // which part of the panel comes there, as for TextAt
        ImVec2 size = {};    // a height of 0 fits the content
        ImVec2 padding = {};
        float rounding = 0.0F;
        std::optional<ImVec4> fill = {};  // or the usual one
        bool scrolls = false;
    };
    Panel(const char* name, const Place& place);
    ~Panel();
    Panel(const Panel&) = delete;
    Panel& operator=(const Panel&) = delete;
};

/// A small window in the middle and in front of everything, until the end of the scope.
class Dialog {
public:
    explicit Dialog(const char* title, float width = 420.0F);
    ~Dialog();
    Dialog(const Dialog&) = delete;
    Dialog& operator=(const Dialog&) = delete;

    /// Moves to the place for buttons of these sizes, at the end on the right.
    static void AlignButtons(std::initializer_list<ImVec2> sizes);
};

// ---- For tests --------------------------------------------------------------------------

/// A text that is on the screen, and where. A test finds the widgets to click with it.
struct Shown {
    std::string text;
    ImVec2 min;
    ImVec2 max;
    ImVec2 visible_min;  // the part of the panel that can be seen
    ImVec2 visible_max;
    const void* panel = nullptr;  // the same for everything in one panel
    bool fits = true;             // the text is not wider than its button
    bool lit = false;             // chosen, pressed or switched on
    std::string press = {};       // what else does the same as a click

    bool whole_line() const { return min.x >= visible_min.x && max.x <= visible_max.x; }
    bool whole() const { return whole_line() && min.y >= visible_min.y && max.y <= visible_max.y; }
};

/// From now on, every widget adds its text to `transcript`.
void WriteTo(Transcript& transcript);

}  // namespace xiaobots::powerray::ui
