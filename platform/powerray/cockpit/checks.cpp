#include "platform/powerray/cockpit/checks.hpp"

#include <chrono>
#include <format>
#include <optional>
#include <stop_token>
#include <utility>

#include "platform/powerray/cockpit/ui.hpp"
#include "platform/powerray/net/network_check.hpp"
#include "platform/powerray/recording/capture_check.hpp"

namespace xiaobots::powerray {
namespace {

constexpr const char* kNetworkCheck = "Network check";
constexpr const char* kCaptureCheck = "Capture check";

const char* Freshness(std::optional<Time> at, Time now) {
    return at && now - *at < std::chrono::seconds(1) ? "fresh" : "waiting";
}

}  // namespace

void Checks::DrawNetworkButton() {
    if (ui::Button("Check network", !job_.running())) {
        Start(kNetworkCheck, [](std::stop_token stop) { return CheckNetwork(std::move(stop)); });
    }
}

void Checks::DrawCaptureButton(const std::filesystem::path& dive, bool simulated) {
    if (ui::Button("Check capture", !job_.running())) {
        Start(kCaptureCheck,
              [dive, simulated](std::stop_token stop) { return CheckCapture(dive, simulated, std::move(stop)); });
    }
}

void Checks::Start(const char* title, BackgroundJob<std::string>::Work work) {
    title_ = title;
    text_ = "Checking…";
    open_ = true;
    job_.Start(std::move(work));
}

void Checks::DrawReport(const View& view) {
    if (auto report = job_.TakeResult()) {
        text_ = *std::move(report);
        if (title_ == kNetworkCheck) {
            const std::optional<Time> picture = view.picture ? std::optional(view.picture->at) : std::nullopt;
            text_ += std::format("\nCollector preview {} · IMU {}", Freshness(picture, view.now),
                                 Freshness(view.rover->imu.at, view.now));
        }
    }
    if (!open_) {
        return;
    }
    const ui::Dialog dialog(title_, {.width = 490.0F, .open = &open_, .movable = true});
    ui::Paragraph(text_);
    ui::Paragraph("This check is a snapshot. Run it again after changing connections or recordings.", ui::kCaption);
}

}  // namespace xiaobots::powerray
