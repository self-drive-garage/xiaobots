#include "platform/powerray/cockpit/marks.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>

#include "platform/powerray/cockpit/ui.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

struct Mark {
    ImGuiKey key;
    ImGuiKey keypad;
    const char* label;
    const char* kind;  // its name in the recording
};
constexpr const char* kTitle = "Mark";
constexpr std::array<Mark, 7> kMarks = {{{ImGuiKey_1, ImGuiKey_Keypad1, "1 Sync", "sync"},
                                         {ImGuiKey_2, ImGuiKey_Keypad2, "2 Pass", "pass"},
                                         {ImGuiKey_3, ImGuiKey_Keypad3, "3 Depart", "depart"},
                                         {ImGuiKey_4, ImGuiKey_Keypad4, "4 Recover", "recover"},
                                         {ImGuiKey_5, ImGuiKey_Keypad5, "5 Edge lost", "edge_lost"},
                                         {ImGuiKey_6, ImGuiKey_Keypad6, "6 Edge found", "edge_found"},
                                         {ImGuiKey_7, ImGuiKey_Keypad7, "7 Issue", "issue"}}};

}  // namespace

void Marks::Draw(const View& view, Outbox& out, ImVec2 bottom_left, float width, bool usable) {
    constexpr float kHeight = 28.0F;
    constexpr float kGap = 4.0F;
    constexpr ImVec2 kPadding = {6.0F, 6.0F};
    constexpr float kRounding = 8.0F;
    constexpr Time kShown = 1500ms;
    constexpr ui::Look kTitleLook{.size = 13.0F, .color = ui::kOnPlate};
    const ui::ButtonLook usual{.size = {0.0F, kHeight},
                               .tone = ui::Tone{.fill = ui::kPlateButton, .text = ui::kOnPlate, .ink = ui::kOnPlate},
                               .text = 13.0F};
    // The buttons follow the title, and those that do not fit go to the next line.
    const float first = ui::SizeOf(kTitle, kTitleLook).x + 16.0F;
    const float widest = width - 2.0F * kPadding.x;
    std::array<ImVec2, kMarks.size()> places;
    ImVec2 next(first, 0.0F);
    float right = 0.0F;
    for (std::size_t i = 0; i < kMarks.size(); ++i) {
        const float wide = ui::ButtonSize(kMarks.at(i).label, usual).x;
        if (next.x > first && next.x + wide > widest) {
            next = {first, next.y + kHeight + kGap};
        }
        places.at(i) = next;
        right = std::max(right, next.x + wide);
        next.x += wide + kGap;
    }
    const ImVec2 size = ImVec2(right, next.y + kHeight) + kPadding * 2.0F;
    const ImVec2 plate = bottom_left - ImVec2(0.0F, size.y);
    const ImVec2 corner = plate + kPadding;
    ImGui::GetWindowDrawList()->AddRectFilled(plate, plate + size, ImGui::GetColorU32(ui::kPlate), kRounding);
    ui::TextAt(corner + ImVec2(6.0F, kHeight / 2.0F), {0.0F, 0.5F}, kTitle, kTitleLook);

    const bool keys = usable && view.focused && !ImGui::GetIO().WantTextInput;
    for (std::size_t i = 0; i < kMarks.size(); ++i) {
        const Mark& mark = kMarks.at(i);
        ui::ButtonLook look = usual;
        look.chosen = last_ == mark.kind && view.now - last_at_ < kShown;
        ui::PlaceAt(corner + places.at(i));
        const bool pressed = keys && (ImGui::IsKeyPressed(mark.key, false) || ImGui::IsKeyPressed(mark.keypad, false));
        if (ui::Button(mark.label, usable, look) || pressed) {
            out.recording.Publish({view.now, AddMark{.dive_start = view.recorder->active->start, .kind = mark.kind}});
            last_ = mark.kind;
            last_at_ = view.now;
        }
        ui::Hint("Writes this moment into the recording. The number key does the same.");
    }
}

}  // namespace xiaobots::powerray
