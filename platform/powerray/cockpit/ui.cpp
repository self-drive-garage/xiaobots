#include "platform/powerray/cockpit/ui.hpp"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

#include "imgui/misc/cpp/imgui_stdlib.h"
#include "robotics/system/data_file.hpp"

namespace xiaobots::powerray::ui {
namespace {

constexpr ImVec4 kButton = Rgb(47, 59, 69);
constexpr ImVec4 kButtonHovered = Rgb(60, 75, 87);
constexpr ImVec4 kButtonPressed = Rgb(74, 92, 106);
constexpr ImVec4 kButtonSelected = Rgb(37, 88, 84);

ImFont* LoadFont(const std::string& file, bool fill_gaps = false) {
    const std::string path = system::DataFile("platform/powerray/cockpit/fonts/" + file).string();
    ImFontConfig config;
    config.MergeMode = fill_gaps;
    ImFont* font = ImGui::GetIO().Fonts->AddFontFromFileTTF(path.c_str(), 0.0F, &config);
    if (font == nullptr) {
        throw std::runtime_error("Cannot read the font " + path);
    }
    return font;
}

/// Uses the font of `look` until the end of the scope.
class WithFont {
public:
    explicit WithFont(const Look& look) {
        const auto& fonts = ImGui::GetIO().Fonts->Fonts;
        ImGui::PushFont(look.mono ? fonts[1] : fonts[0], look.size);
    }
    ~WithFont() { ImGui::PopFont(); }
    WithFont(const WithFont&) = delete;
    WithFont& operator=(const WithFont&) = delete;
};

void Show(std::string_view text) { ImGui::TextUnformatted(text.data(), text.data() + text.size()); }

/// Adds the last widget to the transcript, if a test wants one.
void Note(std::string_view label) {
    auto* transcript = static_cast<Transcript*>(ImGui::GetIO().UserData);
    // A window that has just appeared is only measured in its first frame, and shown after it.
    if (transcript == nullptr || !ImGui::IsItemVisible() || ImGui::IsWindowAppearing()) {
        return;
    }
    const ImDrawList* panel = ImGui::GetWindowDrawList();
    transcript->push_back({.text = std::string(label.substr(0, label.find("##"))),
                           .min = ImGui::GetItemRectMin(),
                           .max = ImGui::GetItemRectMax(),
                           .visible_min = panel->GetClipRectMin(),
                           .visible_max = panel->GetClipRectMax(),
                           .panel = panel});
}

bool DrawButton(const char* label, bool enabled, ImVec2 size = {}) {
    ImGui::BeginDisabled(!enabled);
    const bool clicked = ImGui::Button(label, size);
    ImGui::EndDisabled();
    Note(label);
    return clicked;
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

Style::Style() : context_(ImGui::CreateContext()) {
    ImGui::SetCurrentContext(context_.get());
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // Do not leave files with window positions behind.
    LoadFont("Ubuntu-Light.ttf");
    LoadFont("Hack-Regular.ttf", /*fill_gaps=*/true);  // It has the symbols that Ubuntu lacks.
    LoadFont("Hack-Regular.ttf");

    ImGuiStyle& style = ImGui::GetStyle();
    style.FontSizeBase = kBody.size;
    style.ItemSpacing = {8.0F, 6.0F};
    style.FramePadding = {7.0F, 3.0F};
    style.FrameRounding = 3.0F;
    style.WindowRounding = 0.0F;
    style.WindowTitleAlign = {0.5F, 0.5F};
    style.DisabledAlpha = 0.45F;
    style.ScrollbarSize = 6.0F;
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text] = kText;
    colors[ImGuiCol_WindowBg] = kPanel;
    colors[ImGuiCol_PopupBg] = kBase;
    colors[ImGuiCol_Border] = kEdge;
    colors[ImGuiCol_Separator] = kEdge;
    colors[ImGuiCol_TitleBg] = kEdge;
    colors[ImGuiCol_TitleBgActive] = kEdge;
    colors[ImGuiCol_FrameBg] = kBase;
    colors[ImGuiCol_FrameBgHovered] = kEdge;
    colors[ImGuiCol_FrameBgActive] = kEdge;
    colors[ImGuiCol_CheckMark] = kSea;
    colors[ImGuiCol_Button] = kButton;
    colors[ImGuiCol_ButtonHovered] = kButtonHovered;
    colors[ImGuiCol_ButtonActive] = kButtonPressed;
    colors[ImGuiCol_Header] = kPanel;
    colors[ImGuiCol_HeaderHovered] = kButtonHovered;
    colors[ImGuiCol_HeaderActive] = kButtonPressed;
}

// ---- Texts ------------------------------------------------------------------------------

void Text(std::string_view text, const Look& look) {
    const WithFont font(look);
    ImGui::PushStyleColor(ImGuiCol_Text, look.color);
    Show(text);
    ImGui::PopStyleColor();
    Note(text);
}

void Paragraph(std::string_view text, const Look& look) {
    ImGui::PushTextWrapPos(0.0F);
    Text(text, look);
    ImGui::PopTextWrapPos();
}

void TextInMiddle(std::string_view text, ImVec2 corner, ImVec2 size, const Look& look) {
    constexpr float kMargin = 22.0F;
    const float width = size.x - 2.0F * kMargin;
    const WithFont font(look);
    const ImVec2 needed = ImGui::CalcTextSize(text.data(), text.data() + text.size(), false, width);
    const ImVec2 before = ImGui::GetCursorScreenPos();
    ImGui::SetCursorScreenPos(corner + (size - needed) / 2.0F);
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + needed.x + 1.0F);
    Text(text, look);
    ImGui::PopTextWrapPos();
    ImGui::SetCursorScreenPos(before);
}

void StatusOnRight(std::string_view text, const ImVec4& color) {
    constexpr float kRadius = 3.5F;
    constexpr float kSpace = 15.0F;
    BesideRight(kSpace + Width(text), kHeading.size);
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddCircleFilled({corner.x + kRadius, corner.y + ImGui::GetFrameHeight() / 2.0F},
                                                kRadius, ImGui::GetColorU32(color));
    ImGui::SetCursorScreenPos({corner.x + kSpace, corner.y});
    Text(text, {.color = color});
}

float Width(std::string_view text, const Look& look) {
    const WithFont font(look);
    return ImGui::CalcTextSize(text.data(), text.data() + text.size()).x;
}

std::string Shortened(std::string text, float width, const Look& look) {
    if (Width(text, look) <= width) {
        return text;
    }
    while (!text.empty() && Width(text + "…", look) > width) {
        while (text.size() > 1 && (static_cast<unsigned char>(text.back()) & 0xC0U) == 0x80U) {
            text.pop_back();  // The rest of a character that takes several bytes.
        }
        text.pop_back();
    }
    return text + "…";
}

// ---- Widgets ----------------------------------------------------------------------------

bool Button(const char* label, bool enabled, const ButtonLook& look) {
    if (!look.fill) {
        return DrawButton(label, enabled, look.size);
    }
    ImGui::PushStyleColor(ImGuiCol_Text, kBase);
    ImGui::PushStyleColor(ImGuiCol_Button, *look.fill);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, *look.fill);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, *look.fill);
    const bool clicked = DrawButton(label, enabled, look.size);
    ImGui::PopStyleColor(4);
    return clicked;
}

float ButtonWidth(const char* label) {
    return ImGui::CalcTextSize(label, nullptr, /*hide_text_after_double_hash=*/true).x +
           2.0F * ImGui::GetStyle().FramePadding.x;
}

bool Choice(const char* label, bool current, bool enabled) {
    const WithFont font(kCaption);
    ImGui::PushStyleVarX(ImGuiStyleVar_FramePadding, 4.0F);
    ImGui::PushStyleColor(ImGuiCol_Button, current ? kButtonSelected : kButton);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, current ? kButtonSelected : kButtonHovered);
    const bool clicked = DrawButton(label, enabled);
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar();
    return clicked;
}

bool Checkbox(const char* label, bool& on, bool enabled) {
    ImGui::BeginDisabled(!enabled);
    const bool changed = ImGui::Checkbox(label, &on);
    ImGui::EndDisabled();
    Note(label);
    return changed;
}

void TextField(const char* label, const char* hint, std::string& text, int limit) {
    Text(label);
    ImGui::PushID(label);
    ImGui::SetNextItemWidth(-FLT_MIN);  // As wide as possible.
    ImGui::InputTextWithHint("##field", hint, &text, ImGuiInputTextFlags_CallbackEdit, LimitLength, &limit);
    ImGui::PopID();
    Note(text.empty() ? hint : text);
}

bool Section(const std::string& title, const std::string& id) {
    const std::string label = title + "###" + id;
    const bool open = ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_NoTreePushOnOpen);
    Note(label);
    return open;
}

void Hint(std::string_view text) {
    if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled)) {
        return;
    }
    constexpr float kTooltipWidth = 320.0F;
    if (ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(kTooltipWidth);
        Text(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

// ---- Placing them -----------------------------------------------------------------------

void Beside(float line) {
    ImGui::SameLine();
    if (line > 0.0F) {
        ImGui::AlignTextToFramePadding();  // Now a text is as high as a button.
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (line - ImGui::GetFrameHeight()) / 2.0F);
    }
}

void BesideRight(float width, float line) {
    Beside(line);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0F, ImGui::GetContentRegionAvail().x - width));
}

Panel::Panel(const char* name, const Place& place) {
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::SetNextWindowPos(place.corner, ImGuiCond_Always, {0.0F, place.from_bottom ? 1.0F : 0.0F});
    ImGui::SetNextWindowSize(place.size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, place.padding);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, place.fill);
    ImGui::Begin(name, nullptr, kFlags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
}

Dialog::Dialog(const char* title, const DialogOptions& options) {
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                             ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings;
    if (!options.movable) {
        flags |= ImGuiWindowFlags_NoMove;
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(),
                            options.movable ? ImGuiCond_Appearing : ImGuiCond_Always, {0.5F, 0.5F});
    // Without a fixed width, a long text would not know in the first frame where to break.
    ImGui::SetNextWindowContentSize({options.width, 0.0F});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {16.0F, 14.0F});
    ImGui::Begin(title, options.open, flags);
    ImGui::PopStyleVar();
}

void WriteTo(Transcript& transcript) { ImGui::GetIO().UserData = &transcript; }

}  // namespace xiaobots::powerray::ui
