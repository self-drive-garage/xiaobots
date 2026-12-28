#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "imgui/imgui.h"
#include "imgui/imgui_impl_null.h"
#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/cockpit/window.hpp"

namespace xiaobots::powerray::testing {

inline constexpr ImVec2 kSmallestWindow = {790.0F, 525.0F};

/// A window without a screen, in the smallest size that the real one can have.
class PretendWindow final : public Window {
public:
    explicit PretendWindow(std::string title) : title_(std::move(title)) {
        ImGui_ImplNull_Init();
        ui::WriteTo(transcript_);
    }
    ~PretendWindow() override { ImGui_ImplNull_Shutdown(); }

    Input BeginFrame(Time now) override {
        ImGui_ImplNull_NewFrame();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = size;
        io.DeltaTime = std::max(0.001F, std::chrono::duration<float>(now - last_frame_).count());
        last_frame_ = now;
        if (std::exchange(focused_, input.focused) != input.focused) {
            io.AddFocusEvent(input.focused);  // Without the focus, Dear ImGui forgets every held key.
        }
        transcript_.clear();
        ImGui::NewFrame();
        return std::exchange(input, {.focused = input.focused, .gamepad = input.gamepad});
    }

    void EndFrame() override {
        ImGui::Render();
        ImGui_ImplNullRender_RenderDrawData(ImGui::GetDrawData());
    }

    ImTextureID Upload(const VideoFrame& picture) override {
        picture_id = picture.id;
        return 1;
    }

    /// Everything that the last frame showed.
    const ui::Transcript& shown() const { return transcript_; }
    const std::string& title() const { return title_; }

    Input input;  // What the next frame reports. The focus and the controller stay as they are after that.
    ImVec2 size = kSmallestWindow;
    std::uint64_t picture_id = 0;

private:
    const std::string title_;
    ui::Style style_;
    ui::Transcript transcript_;
    Time last_frame_{};
    bool focused_ = true;
};

/// Uses a PretendWindow like a person: reads what is on it, clicks and presses keys.
class Person {
public:
    /// `next_frame` lets the app draw once more.
    Person(const PretendWindow& window, std::function<void()> next_frame)
        : window_(window), next_frame_(std::move(next_frame)) {}

    /// True if a text on the screen starts with `text`.
    bool Sees(std::string_view text) const {
        return std::ranges::any_of(window_.shown(), [&](const auto& shown) { return shown.text.starts_with(text); });
    }

    /// Everything on the screen that is chosen, pressed or switched on.
    std::vector<std::string> Lit() const {
        std::vector<std::string> texts;
        for (const ui::Shown& shown : window_.shown()) {
            if (shown.lit) {
                texts.push_back(shown.text);
            }
        }
        return texts;
    }

    /// Everything on the screen, to explain a failure.
    std::string Screen() const {
        std::string texts;
        for (const ui::Shown& shown : window_.shown()) {
            texts += "  " + shown.text + "\n";
        }
        return texts;
    }

    /// The middle of a widget. If several have this label, `skip` that many. Throws if it is
    /// missing or partly outside of its panel.
    ImVec2 Find(std::string_view label, int skip = 0) {
        next_frame_();  // A dialog that has just opened is not visible yet.
        next_frame_();
        for (const ui::Shown& shown : window_.shown()) {
            if (shown.text == label && shown.whole() && skip-- == 0) {
                return (shown.min + shown.max) / 2.0F;
            }
        }
        throw std::runtime_error("cannot see '" + std::string(label) + "' in:\n" + Screen());
    }

    void MoveTo(ImVec2 place) { ImGui::GetIO().AddMousePosEvent(place.x, place.y); }
    void HoldMouse() { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true); }
    void ReleaseMouse() { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false); }

    void Click(std::string_view label, int skip = 0) {
        MoveTo(Find(label, skip));
        HoldMouse();
        next_frame_();
        ReleaseMouse();
        next_frame_();
        next_frame_();  // A dialog that this opens is only measured in its first frame.
        next_frame_();
    }

    void Hold(ImGuiKey key) { ImGui::GetIO().AddKeyEvent(key, true); }
    void Release(ImGuiKey key) { ImGui::GetIO().AddKeyEvent(key, false); }
    void Press(ImGuiKey key) {
        Hold(key);
        next_frame_();
        Release(key);
        next_frame_();
    }
    void Type(const std::string& text) {
        ImGui::GetIO().AddInputCharactersUTF8(text.c_str());
        next_frame_();
    }

private:
    const PretendWindow& window_;
    std::function<void()> next_frame_;
};

/// The characters of a text in UTF-8.
inline std::u32string Characters(std::string_view text) {
    std::u32string characters;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if (byte < 0x80U) {
            characters.push_back(byte);
        } else if (byte >= 0xC0U) {
            const unsigned value_bits = 0x1FU >> unsigned{byte >= 0xE0U} >> unsigned{byte >= 0xF0U};
            characters.push_back(byte & value_bits);
        } else {
            characters.back() = (characters.back() << 6U) | (byte & 0x3FU);
        }
    }
    return characters;
}

/// What a person could not read in the last frame: texts that are cut off at the side, are too
/// wide for their button or lie on top of each other, and characters that the font lacks.
inline std::vector<std::string> UnreadableTexts(const PretendWindow& window) {
    static std::set<char32_t> known;  // Looking them up again in every frame would be slow.
    std::vector<std::string> problems;
    const ui::Transcript& shown = window.shown();
    for (auto text = shown.begin(); text != shown.end(); ++text) {
        if (!text->whole_line()) {
            problems.push_back(std::format("'{}' is cut off", text->text));
        }
        if (!text->fits) {
            problems.push_back(std::format("'{}' does not fit into its button", text->text));
        }
        for (auto other = std::next(text); other != shown.end(); ++other) {
            const ImVec2 overlap = ImVec2(std::min(text->max.x, other->max.x), std::min(text->max.y, other->max.y)) -
                                   ImVec2(std::max(text->min.x, other->min.x), std::max(text->min.y, other->min.y));
            if (text->panel == other->panel && overlap.x > 0.0F && overlap.y > 0.0F) {
                problems.push_back(std::format("'{}' and '{}' overlap", text->text, other->text));
            }
        }
        for (const char32_t character : Characters(text->text)) {
            if (character == U'\n' || !known.insert(character).second) {
                continue;
            }
            if (!ImGui::GetIO().Fonts->Fonts[0]->IsGlyphInFont(static_cast<ImWchar>(character))) {
                problems.push_back(std::format("the font lacks a character of '{}'", text->text));
            }
        }
    }
    return problems;
}

}  // namespace xiaobots::powerray::testing
