#include "platform/powerray/rover/imu_timing.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kWindow = 3s;
constexpr Time kShortestWindow = 500ms;
constexpr std::size_t kPeriods = 32;

}  // namespace

std::optional<double> ImuTiming::MedianPeriod() const {
    if (source_periods_.size() < 3) {
        return std::nullopt;
    }
    std::vector<std::uint64_t> sorted(source_periods_.begin(), source_periods_.end());
    std::ranges::sort(sorted);
    const std::size_t middle = sorted.size() / 2;
    return (static_cast<double>(sorted[(sorted.size() - 1) / 2]) + static_cast<double>(sorted[middle])) / 2.0;
}

void ImuTiming::Add(Time arrival, std::uint64_t source_us, bool fresh, ImuReadout& readout) {
    if (last_source_us_) {
        const bool backwards = source_us < *last_source_us_;
        const std::uint64_t period = backwards ? 0 : source_us - *last_source_us_;
        const double longest = std::max(MedianPeriod().value_or(0.0) * 8.0, 1e6);
        if (backwards || static_cast<double>(period) > longest) {
            source_periods_.clear();
            ++readout.source_gaps;
        } else if (period > 0) {
            source_periods_.push_back(period);
            if (source_periods_.size() > kPeriods) {
                source_periods_.pop_front();
            }
        }
    }
    last_source_us_ = source_us;
    readout.source_hz = MedianPeriod().transform([](double period) { return 1e6 / period; });

    arrivals_.push_back({arrival, fresh});
    while (arrival - arrivals_.front().at > kWindow) {
        arrivals_.pop_front();
    }
    const Time span = arrival - arrivals_.front().at;
    readout.arrival_hz.reset();
    readout.fresh_hz.reset();
    if (span >= kShortestWindow) {
        const double seconds = std::chrono::duration<double>(span).count();
        const auto fresh_count = std::ranges::count(arrivals_.begin() + 1, arrivals_.end(), true, &Arrival::fresh);
        readout.arrival_hz = static_cast<double>(arrivals_.size() - 1) / seconds;
        readout.fresh_hz = static_cast<double>(fresh_count) / seconds;
    }
}

}  // namespace xiaobots::powerray
