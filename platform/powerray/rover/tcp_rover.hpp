#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/system/file_descriptor.hpp"
#include "robotics/system/tcp.hpp"

namespace xiaobots::powerray {

/// The real rover. It connects over the rover's Wi-Fi, and connects again after every loss and
/// after a long silence.
///
/// Settings: "address" and "interface" (see ResolveInterface).
class TcpRover final : public runtime::Component {
public:
    explicit TcpRover(runtime::Setup& setup);
    ~TcpRover() override;

    void Step(Time now) override;
    std::optional<Time> NextWake() const override;
    bool NeedsRealTime() const override { return true; }

private:
    class Link;

    void Connect(Time now);
    void Read();
    void Lose(const std::string& reason);

    runtime::Output<RoverStream> stream_;
    runtime::Output<RoverWriter> writer_;
    runtime::Output<SourceInfo> info_;

    const runtime::Clock& clock_;
    const system::Endpoint endpoint_;
    std::string interface_;

    Time next_attempt_{};
    Time deadline_{};
    Time last_heard_{};
    system::FileDescriptor connecting_;
    std::shared_ptr<Link> link_;
    std::uint64_t connections_ = 0;
};

}  // namespace xiaobots::powerray
