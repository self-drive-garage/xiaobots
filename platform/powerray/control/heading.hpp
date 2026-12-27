#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Follows the rover's heading with the gyro. Good for minutes, not for a whole dive.
///
/// The gyro reports a slow turn even when the rover lies still, so that error is measured
/// first, during two still seconds. The compass only helps to notice that the rover was
/// not still. It is never used to steer, because it is not calibrated.
class HeadingTracker {
public:
    HeadingEstimate Observe(const ImuSample& sample);
    /// Forgets everything, including the measured gyro error.
    void Reset();

private:
    using Rates = std::array<float, 3>;  // degrees per second

    /// Finds out whether the rover lies still, and what the gyro reports meanwhile.
    class StillCheck {
    public:
        std::optional<Rates> Add(const ImuSample& sample, const Rates& rates, float field_x, float field_y);

    private:
        std::uint64_t start_source_us_ = 0;
        Time start_{};
        std::uint32_t count_ = 0;
        Rates mean_{};
        std::array<float, 2> field_{};
    };
    struct Motion {
        float yaw = 0.0F;
        float rate = 0.0F;
    };

    void Interrupt();
    void Update(const ImuSample& sample);

    std::optional<Rates> gyro_error_;
    StillCheck still_;
    std::optional<ImuSample> last_;
    std::uint64_t epoch_ = 0;
    int good_samples_ = 0;
    std::optional<Motion> motion_;
};

/// Publishes a heading for every inertial measurement of the rover's board.
class Heading final : public runtime::Component {
public:
    explicit Heading(runtime::Setup& setup);

    void Step(Time now) override;
    void Stop(Time now) override { Step(now); }

private:
    runtime::Queue<ImuSample> imu_;
    runtime::Output<HeadingEstimate> estimate_;

    HeadingTracker tracker_;
    std::uint64_t generation_ = 0;
};

}  // namespace xiaobots::powerray
