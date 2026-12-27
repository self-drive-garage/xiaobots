#include "platform/powerray/control/heading.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr std::size_t kImuCapacity = 1024;
constexpr unsigned kSixAxes = 0x3f;
constexpr unsigned kCompassXY = 0xc0;

constexpr std::uint64_t kLongestSourceGapUs = 250'000;
constexpr Time kLongestGap = 350ms;
constexpr int kSamplesUntilValid = 3;

bool Between(float value, float low, float high) { return value >= low && value <= high; }

float Degrees(float radians) { return radians * static_cast<float>(180.0 / std::numbers::pi); }

}  // namespace

std::optional<HeadingTracker::Rates> HeadingTracker::StillCheck::Add(const ImuSample& sample, const Rates& rates,
                                                                     float field_x, float field_y) {
    const bool plausible = std::ranges::all_of(rates, [](float rate) { return std::abs(rate) <= 5.0F; }) &&
                           Between(std::hypot(field_x, field_y), 0.1F, 0.8F);
    if (!plausible) {
        *this = {};
        return std::nullopt;
    }
    // A rover that turns steadily also has a steady gyro. The compass gives that away.
    const bool steady =
        count_ > 0 &&
        std::ranges::equal(rates, mean_, [](float rate, float mean) { return std::abs(rate - mean) <= 0.5F; }) &&
        std::hypot(field_[0] - field_x, field_[1] - field_y) <= 0.009F;
    if (!steady) {
        start_source_us_ = sample.source_us;
        start_ = sample.at;
        count_ = 1;
        mean_ = rates;
        field_ = {field_x, field_y};
        return std::nullopt;
    }
    ++count_;
    for (std::size_t axis = 0; axis < mean_.size(); ++axis) {
        mean_[axis] += (rates[axis] - mean_[axis]) / static_cast<float>(count_);
    }
    const bool long_enough =
        count_ >= 16 && sample.source_us - start_source_us_ >= 2'000'000 && sample.at - start_ >= 1800ms;
    return long_enough ? std::optional(mean_) : std::nullopt;
}

HeadingEstimate HeadingTracker::Observe(const ImuSample& sample) {
    Update(sample);
    const Motion motion = motion_.value_or(Motion{});
    return {.at = sample.at,
            .calibrated = gyro_error_.has_value(),
            .valid = motion_.has_value() && good_samples_ >= kSamplesUntilValid,
            .epoch = epoch_,
            .yaw_deg = motion.yaw,
            .rate_deg_s = motion.rate};
}

void HeadingTracker::Reset() {
    const std::uint64_t next_epoch = epoch_ + 1;
    *this = {};
    epoch_ = next_epoch;
}

void HeadingTracker::Interrupt() {
    still_ = {};
    last_.reset();
    motion_.reset();
    good_samples_ = 0;
    ++epoch_;
}

void HeadingTracker::Update(const ImuSample& sample) {
    const auto complete = [](const Vector3& vector) {
        return std::ranges::all_of(vector, [](const auto& value) { return value && std::isfinite(*value); });
    };
    if ((sample.fields_updated & kSixAxes) != kSixAxes || !complete(sample.acceleration) ||
        !complete(sample.angular_velocity)) {
        Interrupt();
        return;
    }
    const float ax = *sample.acceleration[0];
    const float ay = *sample.acceleration[1];
    const float az = *sample.acceleration[2];
    const float gravity = std::hypot(std::hypot(ax, ay), az);
    const Rates rates = {Degrees(*sample.angular_velocity[0]), Degrees(*sample.angular_velocity[1]),
                         Degrees(*sample.angular_velocity[2])};
    // Turning a body rate into a heading rate needs to know which way is down. That does
    // not work when the rover is tilted by more than 30 degrees or pushed around hard.
    if (!Between(gravity, 8.0F, 11.6F) || -az / gravity < 0.866F ||
        std::ranges::any_of(rates, [](float rate) { return std::abs(rate) > 100.0F; })) {
        Interrupt();
        return;
    }

    float seconds = 0.0F;
    if (last_) {
        if (sample.source_us <= last_->source_us) {
            Reset();  // The rover's clock started again, so the rover may have too.
            return;
        }
        const std::uint64_t source_gap = sample.source_us - last_->source_us;
        if (source_gap > kLongestSourceGapUs || sample.at < last_->at || sample.at - last_->at > kLongestGap) {
            Interrupt();
        } else {
            seconds = static_cast<float>(source_gap) * 1e-6F;
        }
    }
    last_ = sample;

    if (!gyro_error_) {
        const auto& field = sample.magnetic_field;
        if ((sample.fields_updated & kCompassXY) != kCompassXY || !field[0] || !field[1]) {
            Interrupt();
            return;
        }
        gyro_error_ = still_.Add(sample, rates, *field[0], *field[1]);
        if (!gyro_error_) {
            return;
        }
    }
    const float pitch_rate = rates[1] - (*gyro_error_)[1];
    const float yaw_rate = rates[2] - (*gyro_error_)[2];
    const float rate = (-pitch_rate * ay - yaw_rate * az) * gravity / (ay * ay + az * az);
    const float yaw = motion_ ? motion_->yaw + 0.5F * (motion_->rate + rate) * seconds : 0.0F;
    good_samples_ = std::min(good_samples_ + 1, kSamplesUntilValid);
    motion_ = {yaw, rate};
}

Heading::Heading(runtime::Setup& setup) : imu_(setup.ports, "imu", kImuCapacity), estimate_(setup.ports, "estimate") {}

void Heading::Step(Time) {
    while (const auto sample = imu_.Pop()) {
        if (std::exchange(generation_, sample->generation) != sample->generation) {
            tracker_.Reset();
        }
        estimate_.Publish(tracker_.Observe(*sample));
    }
}

}  // namespace xiaobots::powerray
