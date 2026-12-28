#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "imgui/imgui.h"

// The look of the cockpit: its colors, its fonts, and the few widgets that it is made of.
// They are drawn with Dear ImGui, which builds the whole window anew for every frame.

namespace xiaobots::powerray::ui {

constexpr ImVec4 Rgb(int red, int green, int blue) {
    return {static_cast<float>(red) / 255.0F, static_cast<float>(green) / 255.0F, static_cast<float>(blue) / 255.0F,
            1.0F};
}

inline constexpr ImVec4 kBase = Rgb(17, 23, 29);
inline constexpr ImVec4 kPanel = Rgb(27, 35, 43);
inline constexpr ImVec4 kEdge = Rgb(53, 65, 75);
inline constexpr ImVec4 kText = Rgb(227, 235, 239);
inline constexpr ImVec4 kMuted = Rgb(156, 175, 185);
inline constexpr ImVec4 kSea = Rgb(110, 223, 201);    // all is well
inline constexpr ImVec4 kAmber = Rgb(243, 191, 106);  // needs attention
inline constexpr ImVec4 kRed = Rgb(243, 138, 130);    // recording, or running out of space

/// Owns Dear ImGui's state, with our fonts and colors. Every kind of window needs one.
class Style {
public:
    Style();

private:
    struct Destroy {
        void operator()(ImGuiContext* context) const { ImGui::DestroyContext(context); }
    };
    std::unique_ptr<ImGuiContext, Destroy> context_;
};

// ---- Texts ------------------------------------------------------------------------------

struct Look {
    ImVec4 color = kText;
    float size = 14.0F;
    bool mono = false;  // digits of equal width, so that changing numbers do not jump
};
inline constexpr Look kBody;
inline constexpr Look kCaption{.color = kMuted, .size = 13.0F};
inline constexpr Look kHeading{.size = 20.0F};

void Text(std::string_view text, const Look& look = kBody);
/// The same, but a text that is too long continues on the next line.
void Paragraph(std::string_view text, const Look& look = kBody);
/// The same, in the middle of an area on the screen. It does not move the place where the next
/// widget goes.
void TextInMiddle(std::string_view text, ImVec2 corner, ImVec2 size, const Look& look = kBody);
/// A colored dot and a short text, at the right end of a line with a heading.
void StatusOnRight(std::string_view text, const ImVec4& color);

float Width(std::string_view text, const Look& look = kBody);
/// Cuts `text` so that it is not wider than `width`.
std::string Shortened(std::string text, float width, const Look& look = kBody);

// ---- Widgets ----------------------------------------------------------------------------

struct ButtonLook {
    ImVec2 size;                 // 0 fits the label
    std::optional<ImVec4> fill;  // a bright button with a dark label
};
/// Returns true when it was clicked. The label's part after "##" is not shown.
bool Button(const char* label, bool enabled = true, const ButtonLook& look = {});
float ButtonWidth(const char* label);
/// A small button for one of several choices. The current one stands out.
bool Choice(const char* label, bool current, bool enabled = true);
bool Checkbox(const char* label, bool& on, bool enabled = true);
/// A field for one line of at most `limit` characters, as wide as the dialog.
void TextField(const char* label, const char* hint, std::string& text, int limit);
/// A line that opens and closes a part of the panel. Returns true while it is open. `id` stays
/// the same when the title changes.
bool Section(const std::string& title, const std::string& id);
/// Explains the last widget when the mouse rests on it, also while it is disabled.
void Hint(std::string_view text);

// ---- Placing them -----------------------------------------------------------------------

/// Continues on the same line. If something in it is higher than a button, `line` is that
/// height, and the next text or button is centered in it.
void Beside(float line = 0.0F);
/// Continues at the right end of the same line, with something `width` wide.
void BesideRight(float width, float line = 0.0F);

/// A fixed part of the window, from here to the end of the scope.
class Panel {
public:
    struct Place {
        ImVec2 corner;  // top left, or bottom left if `from_bottom`
        ImVec2 size;    // a height of 0 fits the content
        bool from_bottom = false;
        ImVec2 padding = {16.0F, 14.0F};
        ImVec4 fill = kPanel;
    };
    Panel(const char* name, const Place& place);
    ~Panel() { ImGui::End(); }
    Panel(const Panel&) = delete;
    Panel& operator=(const Panel&) = delete;

    float height() const { return ImGui::GetWindowHeight(); }
};

struct DialogOptions {
    float width = 400.0F;  // of what is in it
    bool* open = nullptr;  // adds a button that sets this to false
    bool movable = false;
};
/// A small window in front of everything else, until the end of the scope. It appears in the
/// middle, and is as high as what is in it.
class Dialog {
public:
    explicit Dialog(const char* title, const DialogOptions& options = {});
    ~Dialog() { ImGui::End(); }
    Dialog(const Dialog&) = delete;
    Dialog& operator=(const Dialog&) = delete;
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

    bool whole_line() const { return min.x >= visible_min.x && max.x <= visible_max.x; }
    bool whole() const { return whole_line() && min.y >= visible_min.y && max.y <= visible_max.y; }
};
using Transcript = std::vector<Shown>;

/// From now on, every widget adds its text to `transcript`.
void WriteTo(Transcript& transcript);

}  // namespace xiaobots::powerray::ui
