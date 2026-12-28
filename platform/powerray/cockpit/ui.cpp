#include "platform/powerray/cockpit/ui.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "imgui/misc/cpp/imgui_stdlib.h"
#include "robotics/system/data_file.hpp"

namespace xiaobots::powerray::ui {

/// What belongs to one window besides Dear ImGui's own state, which points to it.
struct Extras {
    Palette palette = kDay;
    Transcript* transcript = nullptr;
};

namespace {

constexpr float kButtonHeight = 32.0F;
constexpr float kButtonMargin = 12.0F;
constexpr float kRounding = 6.0F;
constexpr float kSymbolGap = 7.0F;

Extras& Mine() { return *static_cast<Extras*>(ImGui::GetIO().UserData); }

void LoadFont(const std::string& file, bool fill_gaps) {
    const std::string path = system::DataFile("platform/powerray/cockpit/fonts/" + file).string();
    ImFontConfig config;
    config.MergeMode = fill_gaps;
    if (ImGui::GetIO().Fonts->AddFontFromFileTTF(path.c_str(), 0.0F, &config) == nullptr) {
        throw std::runtime_error("Cannot read the font " + path);
    }
}

/// Uses another size of the font until the end of the scope.
class WithSize {
public:
    explicit WithSize(float size) { ImGui::PushFont(nullptr, size); }
    ~WithSize() { ImGui::PopFont(); }
    WithSize(const WithSize&) = delete;
    WithSize& operator=(const WithSize&) = delete;
};

/// While something cannot be used, it is drawn fainter until the end of the scope, unless it
/// still tells something.
class WhileEnabled {
public:
    explicit WhileEnabled(bool enabled, bool always_readable = false) {
        ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, always_readable ? 1.0F : ImGui::GetStyle().DisabledAlpha);
        ImGui::BeginDisabled(!enabled);
    }
    ~WhileEnabled() {
        ImGui::EndDisabled();
        ImGui::PopStyleVar();
    }
    WhileEnabled(const WhileEnabled&) = delete;
    WhileEnabled& operator=(const WhileEnabled&) = delete;
};

ImDrawList& Canvas() { return *ImGui::GetWindowDrawList(); }
ImU32 Packed(const ImVec4& color) { return ImGui::GetColorU32(color); }
ImVec4 ColorOf(const Look& look) { return look.color.value_or(Colors().text); }
ImVec2 Whole(ImVec2 place) { return {std::floor(place.x), std::floor(place.y)}; }
std::string_view Visible(std::string_view label) { return label.substr(0, label.find("##")); }
/// A button that only shows a symbol has a name all the same.
std::string_view NameOf(std::string_view label) { return label.starts_with("##") ? label.substr(2) : Visible(label); }

/// Adds a text to the transcript, if a test wants one.
void Note(std::string_view text, ImVec2 min, ImVec2 max, bool fits = true, bool lit = false) {
    Transcript* transcript = Mine().transcript;
    // A window that has just appeared is only measured in its first frame, and shown after it.
    if (transcript == nullptr || text.empty() || !ImGui::IsRectVisible(min, max) || ImGui::IsWindowAppearing()) {
        return;
    }
    const ImDrawList* panel = ImGui::GetWindowDrawList();
    transcript->push_back({.text = std::string(NameOf(text)),
                           .min = min,
                           .max = max,
                           .visible_min = panel->GetClipRectMin(),
                           .visible_max = panel->GetClipRectMax(),
                           .panel = panel,
                           .fits = fits,
                           .lit = lit});
}

/// Adds the last widget with its label.
void NoteItem(std::string_view label, float text_width = 0.0F, bool lit = false) {
    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    Note(label, min, max, text_width <= max.x - min.x, lit);
}

/// Draws a text without telling the tests about it.
void DrawText(ImVec2 corner, std::string_view text, const Look& look, float width = 0.0F) {
    Canvas().AddText(ImGui::GetFont(), look.size, Whole(corner), Packed(ColorOf(look)), text.data(),
                     text.data() + text.size(), width);
}

ImVec4 FillOf(const Tone& tone) {
    const bool pressed = ImGui::IsItemActive();
    if (!pressed && !ImGui::IsItemHovered()) {
        return tone.fill;
    }
    // A little closer to the color of the text.
    const float part = pressed ? 0.22F : 0.11F;
    return tone.fill + (tone.text - tone.fill) * ImVec4(part, part, part, part);
}

/// Keeps the text of a field within the limit in `UserData`, also when something is pasted.
int LimitLength(ImGuiInputTextCallbackData* data) {
    int left = *static_cast<const int*>(data->UserData);
    int end = 0;
    while (end < data->BufTextLen) {
        const auto byte = static_cast<unsigned char>(data->Buf[end]);
        const bool starts_character = (byte & 0xC0U) != 0x80U;
        if (starts_character && left-- == 0) {
            data->DeleteChars(end, data->BufTextLen - end);
            break;
        }
        ++end;
    }
    return 0;
}

}  // namespace

Style::Style() : extras_(std::make_unique<Extras>()), context_(ImGui::CreateContext()) {
    ImGui::SetCurrentContext(context_.get());
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // Do not leave files with window positions behind.
    io.UserData = extras_.get();
    io.MouseDoubleClickTime = 0.4F;
    LoadFont("Roboto-Medium.ttf", /*fill_gaps=*/false);
    LoadFont("Hack-Regular.ttf", /*fill_gaps=*/true);  // For characters that Roboto lacks.

    ImGuiStyle& style = ImGui::GetStyle();
    style.FontSizeBase = Look().size;
    style.ItemSpacing = {8.0F, 7.0F};
    style.FramePadding = {9.0F, 7.0F};
    style.FrameRounding = kRounding;
    style.DisabledAlpha = 0.5F;
    style.ScrollbarSize = 8.0F;
    Use(kDay);
}

Style::~Style() = default;

void Use(const Palette& palette) {
    Mine().palette = palette;
    ImVec4* colors = ImGui::GetStyle().Colors;
    colors[ImGuiCol_Text] = palette.text;
    colors[ImGuiCol_TextDisabled] = palette.quiet;
    colors[ImGuiCol_WindowBg] = palette.panel;
    colors[ImGuiCol_PopupBg] = palette.panel;
    colors[ImGuiCol_Border] = palette.line;
    colors[ImGuiCol_Separator] = palette.line;
    colors[ImGuiCol_FrameBg] = palette.button;
    colors[ImGuiCol_FrameBgHovered] = palette.hovered;
    colors[ImGuiCol_FrameBgActive] = palette.hovered;
    colors[ImGuiCol_TextSelectedBg] = palette.pressed;
    colors[ImGuiCol_InputTextCursor] = palette.text;
    colors[ImGuiCol_Header] = palette.panel;
    colors[ImGuiCol_HeaderHovered] = palette.button;
    colors[ImGuiCol_HeaderActive] = palette.hovered;
    colors[ImGuiCol_ScrollbarBg] = palette.panel;
    colors[ImGuiCol_ScrollbarGrab] = palette.pressed;
}

const Palette& Colors() { return Mine().palette; }

// ---- Symbols ----------------------------------------------------------------------------

Symbol SymbolOf(Level level) {
    switch (level) {
        case Level::kGood:
            return Symbol::kCheck;
        case Level::kCaution:
        case Level::kDanger:
            return Symbol::kWarning;
        case Level::kNeutral:
            break;
    }
    return Symbol::kDots;
}

void Draw(Symbol symbol, ImVec2 middle, float size, const ImVec4& color) {
    ImDrawList& canvas = Canvas();
    const ImU32 ink = Packed(color);
    const float line = std::max(1.5F, size * 0.13F);
    /// From the middle, in parts of the size.
    const auto at = [&](float x, float y) { return middle + ImVec2(x, y) * size; };
    const auto stroke = [&](std::initializer_list<ImVec2> points, ImDrawFlags flags = 0) {
        for (const ImVec2& point : points) {
            canvas.PathLineTo(point);
        }
        canvas.PathStroke(ink, line, flags);
    };
    switch (symbol) {
        case Symbol::kNone:
            break;
        case Symbol::kCheck:
            stroke({at(-0.38F, 0.04F), at(-0.12F, 0.30F), at(0.40F, -0.28F)});
            break;
        case Symbol::kCross:
            stroke({at(-0.32F, -0.32F), at(0.32F, 0.32F)});
            stroke({at(-0.32F, 0.32F), at(0.32F, -0.32F)});
            break;
        case Symbol::kWarning:
            stroke({at(0.0F, -0.42F), at(0.48F, 0.40F), at(-0.48F, 0.40F)}, ImDrawFlags_Closed);
            stroke({at(0.0F, -0.12F), at(0.0F, 0.12F)});
            canvas.AddCircleFilled(at(0.0F, 0.26F), line * 0.6F, ink);
            break;
        case Symbol::kDots:
            for (const float x : {-0.32F, 0.0F, 0.32F}) {
                canvas.AddCircleFilled(at(x, 0.0F), size * 0.10F, ink);
            }
            break;
        case Symbol::kRing:
            canvas.AddCircle(middle, size * 0.34F, ink, 0, line);
            break;
        case Symbol::kPlay:
            canvas.AddTriangleFilled(at(-0.28F, -0.38F), at(0.42F, 0.0F), at(-0.28F, 0.38F), ink);
            break;
        case Symbol::kPause:
            canvas.AddRectFilled(at(-0.32F, -0.36F), at(-0.08F, 0.36F), ink);
            canvas.AddRectFilled(at(0.08F, -0.36F), at(0.32F, 0.36F), ink);
            break;
        case Symbol::kRecord:
            canvas.AddCircleFilled(middle, size * 0.40F, ink);
            break;
        case Symbol::kStop:
            canvas.AddRectFilled(at(-0.34F, -0.34F), at(0.34F, 0.34F), ink, size * 0.08F);
            break;
        case Symbol::kSun:
            canvas.AddCircleFilled(middle, size * 0.22F, ink);
            for (int ray = 0; ray < 8; ++ray) {
                const float angle = static_cast<float>(ray) * std::numbers::pi_v<float> / 4.0F;
                const ImVec2 outward(std::cos(angle), std::sin(angle));
                canvas.AddLine(middle + outward * (size * 0.34F), middle + outward * (size * 0.48F), ink, line);
            }
            break;
        case Symbol::kMoon: {
            // A disk without the part that a second one covers, which lies at the top right.
            constexpr float kTurn = 2.0F * std::numbers::pi_v<float>;
            constexpr float kTowards = -kTurn / 8.0F;
            constexpr float kHalfGap = kTurn / 7.5F;  // half of the arc that the second one takes away
            constexpr float kApart = 0.1F;            // two points at the same place cannot be filled
            const float radius = size * 0.45F;
            const float distance = radius * 0.55F;
            const ImVec2 other = middle + ImVec2(std::cos(kTowards), std::sin(kTowards)) * distance;
            const float along = std::cos(kHalfGap) * radius - distance;
            const float across = std::sin(kHalfGap) * radius;
            const float other_half = std::atan2(across, along) + kApart;
            canvas.PathArcTo(middle, radius, kTowards + kHalfGap, kTowards + kTurn - kHalfGap);
            canvas.PathArcTo(other, std::hypot(along, across), kTowards + kTurn - other_half, kTowards + other_half);
            canvas.PathFillConcave(ink);
            break;
        }
    }
}

// ---- Texts ------------------------------------------------------------------------------

Look Quiet(float size) { return {.size = size, .color = Colors().quiet}; }

void Text(std::string_view text, const Look& look) {
    const WithSize size(look.size);
    ImGui::PushStyleColor(ImGuiCol_Text, ColorOf(look));
    ImGui::TextUnformatted(text.data(), text.data() + text.size());
    ImGui::PopStyleColor();
    NoteItem(text);
}

void Paragraph(std::string_view text, const Look& look) {
    ImGui::PushTextWrapPos(0.0F);
    Text(text, look);
    ImGui::PopTextWrapPos();
}

void TextAt(ImVec2 place, ImVec2 anchor, std::string_view text, const Look& look, float width) {
    const ImVec2 size = SizeOf(text, look, width);
    const ImVec2 corner = Whole(place - size * anchor);
    DrawText(corner, text, look, width);
    Note(text, corner, corner + size);
}

ImVec2 SizeOf(std::string_view text, const Look& look, float width) {
    return ImGui::GetFont()->CalcTextSizeA(look.size, FLT_MAX, width, text.data(), text.data() + text.size());
}

std::string Shortened(std::string text, float width, const Look& look) {
    if (SizeOf(text, look).x <= width) {
        return text;
    }
    while (!text.empty() && SizeOf(text + "…", look).x > width) {
        while (text.size() > 1 && (static_cast<unsigned char>(text.back()) & 0xC0U) == 0x80U) {
            text.pop_back();  // The rest of a character that takes several bytes.
        }
        text.pop_back();
    }
    return text + "…";
}

// ---- Widgets ----------------------------------------------------------------------------

namespace {

/// A widget that is drawn by whoever calls this. Returns true when it was clicked.
bool Clickable(const char* label, ImVec2 size) {
    const bool clicked = ImGui::InvisibleButton(label, size);
    const bool second_half = ImGui::GetIO().MouseClickedLastCount[ImGuiMouseButton_Left] > 1;
    return clicked && !second_half;
}

}  // namespace

ImVec2 ButtonSize(std::string_view label, const ButtonLook& look) {
    const std::string_view text = Visible(label);
    float width = 2.0F * kButtonMargin + SizeOf(text, {.size = look.text}).x;
    if (look.symbol != Symbol::kNone) {
        width += look.text + (text.empty() ? 0.0F : kSymbolGap);
    }
    return {look.size.x > 0.0F ? look.size.x : std::ceil(width), look.size.y > 0.0F ? look.size.y : kButtonHeight};
}

bool Button(const char* label, bool enabled, const ButtonLook& look) {
    const std::string_view text = Visible(label);
    const Tone tone = look.chosen ? Colors().chosen : look.tone.value_or(Colors().Of(Level::kNeutral));
    const Look words{.size = look.text, .color = tone.text};
    const float text_width = SizeOf(text, words).x;
    const WhileEnabled scope(enabled, /*always_readable=*/look.chosen);
    const bool clicked = Clickable(label, ButtonSize(label, look));
    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    const ImVec2 middle = (min + max) / 2.0F;
    Canvas().AddRectFilled(min, max, Packed(FillOf(tone)), kRounding);

    float width = text_width;
    float x = middle.x - width / 2.0F;
    if (look.symbol != Symbol::kNone) {
        const float gap = text.empty() ? 0.0F : kSymbolGap;
        width += look.text + gap;
        x = middle.x - width / 2.0F;
        Draw(look.symbol, {x + look.text / 2.0F, middle.y}, look.text, look.symbol_color.value_or(tone.text));
        x += look.text + gap;
    }
    DrawText({x, middle.y - look.text / 2.0F}, text, words);
    NoteItem(label, width, look.chosen);
    return clicked;
}

std::optional<std::size_t> Choices(const char* id, std::span<const std::string> labels,
                                   std::optional<std::size_t> chosen, ImVec2 each, bool enabled) {
    constexpr float kGap = 2.0F;
    std::optional<std::size_t> clicked;
    ImGui::PushID(id);
    ImGui::BeginGroup();
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (i > 0) {
            ImGui::SameLine(0.0F, kGap);
        }
        if (Button(labels[i].c_str(), enabled, {.size = each, .chosen = chosen == i})) {
            clicked = i;
        }
    }
    ImGui::EndGroup();
    ImGui::PopID();
    return clicked;
}

bool Switch(const char* label, const char* key, bool on, ImVec2 size, bool enabled) {
    constexpr ImVec2 kTrack = {32.0F, 18.0F};
    constexpr float kKnob = 6.0F;
    constexpr float kGap = 8.0F;
    const Palette& palette = Colors();
    const WhileEnabled scope(enabled, /*always_readable=*/on);
    const bool clicked = Clickable(label, size);
    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    const float middle = (min.y + max.y) / 2.0F;
    ImDrawList& canvas = Canvas();
    if (ImGui::IsItemHovered()) {
        canvas.AddRectFilled(min, max, Packed(palette.button), kRounding);
    }

    const ImVec2 track(min.x + kGap / 2.0F, middle - kTrack.y / 2.0F);
    const float round = kTrack.y / 2.0F;
    if (on) {
        canvas.AddRectFilled(track, track + kTrack, Packed(palette.chosen.fill), round);
        canvas.AddCircleFilled(track + ImVec2(kTrack.x - round, round), kKnob, Packed(palette.chosen.text));
    } else {
        canvas.AddRect(track, track + kTrack, Packed(palette.quiet), round, 1.5F);
        canvas.AddCircleFilled(track + ImVec2(round, round), kKnob - 1.0F, Packed(palette.quiet));
    }
    const Look words{.size = 14.0F};
    const Look hint = Quiet(12.0F);
    const ImVec2 text = SizeOf(label, words);
    const float x = track.x + kTrack.x + kGap;
    DrawText({x, middle - text.y / 2.0F}, label, words);
    // The key, as a small copy of those that steer.
    constexpr ImVec2 kCap = {18.0F, 18.0F};
    const ImVec2 cap = Whole({x + text.x + kGap - 1.0F, middle - kCap.y / 2.0F});
    canvas.AddRect(cap, cap + kCap, Packed(palette.line), 4.0F, 1.5F);
    DrawText(cap + (kCap - SizeOf(key, hint)) / 2.0F, key, hint);
    NoteItem(label, cap.x + kCap.x - min.x, on);
    return clicked;
}

void KeyCap(const char* key, const char* meaning, bool lit, ImVec2 size, bool enabled) {
    constexpr float kKeySize = 15.0F;
    constexpr float kMeaningSize = 12.0F;
    const Palette& palette = Colors();
    const Tone tone = lit ? palette.chosen : palette.Of(Level::kNeutral);
    // A key that does nothing yet is only an outline. It is not faint, so that a pilot can
    // learn the keys before the dive.
    const WhileEnabled scope(enabled, /*always_readable=*/true);
    ImGui::InvisibleButton(meaning, size);
    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    ImDrawList& canvas = Canvas();
    if (enabled || lit) {
        canvas.AddRectFilled(min, max, Packed(FillOf(tone)), kRounding);
        canvas.AddLineH(min.x + kRounding, max.x - kRounding, max.y - 1.0F, Packed(palette.line), 2.0F);
    } else {
        canvas.AddRect(min, max, Packed(palette.line), kRounding, 1.5F);
    }

    const Look letter{.size = kKeySize, .color = tone.text};
    const Look words{.size = kMeaningSize, .color = lit ? tone.text : palette.quiet};
    const float middle = (min.x + max.x) / 2.0F;
    const float width = SizeOf(meaning, words).x;
    const float top = (min.y + max.y - kKeySize - kMeaningSize) / 2.0F - 1.0F;
    DrawText({middle - SizeOf(key, letter).x / 2.0F, top}, key, letter);
    DrawText({middle - width / 2.0F, top + kKeySize}, meaning, words);
    NoteItem(meaning, width, lit);
}

void TextField(const char* label, const char* hint, std::string& text, int limit) {
    Text(label);
    ImGui::PushID(label);
    ImGui::SetNextItemWidth(-FLT_MIN);  // As wide as possible.
    ImGui::InputTextWithHint("##field", hint, &text, ImGuiInputTextFlags_CallbackEdit, LimitLength, &limit);
    ImGui::PopID();
    NoteItem(text.empty() ? hint : text);
}

bool Section(const char* title, bool open_at_first) {
    constexpr ImGuiTreeNodeFlags kFlags = ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
    ImGui::PushStyleVarX(ImGuiStyleVar_FramePadding, 0.0F);
    const bool open = ImGui::TreeNodeEx(title, kFlags | (open_at_first ? ImGuiTreeNodeFlags_DefaultOpen : 0));
    ImGui::PopStyleVar();
    NoteItem(title);
    return open;
}

void Hint(std::string_view text) {
    constexpr float kWidth = 300.0F;
    if (text.empty() || !ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled)) {
        return;
    }
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {12.0F, 10.0F});
    if (ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(kWidth);
        Text(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
    ImGui::PopStyleVar();
}

// ---- Placing them -----------------------------------------------------------------------

Panel::Panel(const char* name, const Place& place) {
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                             ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoBringToFrontOnFocus;
    if (!place.scrolls) {
        flags |= ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    }
    ImGui::SetNextWindowPos(place.position, ImGuiCond_Always, place.anchor);
    ImGui::SetNextWindowSize(place.size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, place.padding);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, place.rounding);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, place.rounding > 0.0F ? 1.0F : 0.0F);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, place.fill.value_or(Colors().panel));
    ImGui::Begin(name, nullptr, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
}

Panel::~Panel() { ImGui::End(); }

Dialog::Dialog(const char* title, float width) {
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, {0.5F, 0.5F});
    // Without a fixed width, a long text would not know in the first frame where to break.
    ImGui::SetNextWindowContentSize({width, 0.0F});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {22.0F, 18.0F});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 12.0F);
    ImGui::Begin(title, nullptr, kFlags);
    ImGui::PopStyleVar(2);
    Text(Visible(title), {.size = kTitleSize});
}

Dialog::~Dialog() { ImGui::End(); }

void Dialog::AlignButtons(std::span<const std::string_view> labels) {
    float width = -ImGui::GetStyle().ItemSpacing.x;
    for (const std::string_view label : labels) {
        width += ButtonSize(label).x + ImGui::GetStyle().ItemSpacing.x;
    }
    ImGui::Spacing();
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0F, ImGui::GetContentRegionAvail().x - width));
}

void WriteTo(Transcript& transcript) { Mine().transcript = &transcript; }

}  // namespace xiaobots::powerray::ui
