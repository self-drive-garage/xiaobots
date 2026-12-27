#include "platform/powerray/lichtblick/live_view.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "google/protobuf/json/json.h"
#include "google/protobuf/wrappers.pb.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/lichtblick/lichtblick.hpp"
#include "platform/powerray/lichtblick/testing_viewer.hpp"
#include "platform/powerray/lichtblick/topics.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/little_endian.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/file_descriptor.hpp"
#include "robotics/system/tcp.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using nlohmann::json;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

/// Watches all topics in the same way as Lichtblick, which speaks this protocol:
/// https://github.com/foxglove/ws-protocol/blob/main/docs/spec.md
class Viewer {
public:
    /// A message, and the time at which Lichtblick would show it.
    struct Shown {
        std::string topic;
        std::uint64_t at_ns = 0;
        json fields;
    };

    explicit Viewer(std::uint16_t port) : socket_(system::StartConnecting({"127.0.0.1", port}, "")) {
        EXPECT_TRUE(system::FinishConnecting(socket_, 5s));
        system::SetTimeout(socket_, 5s);
        Send("GET / HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
             "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
             "Sec-WebSocket-Protocol: foxglove.websocket.v1, foxglove.sdk.v1\r\n\r\n");
        std::string answer;
        while (!answer.ends_with("\r\n\r\n")) {
            answer += Take(1);
        }
        EXPECT_TRUE(answer.starts_with("HTTP/1.1 101")) << answer;
    }

    /// Reads until something new can be shown. Fails after 5 seconds without any data.
    Shown Next() {
        while (true) {
            const auto [kind, bytes] = TakeFrame();
            if (kind == Kind::kText) {
                Handle(json::parse(bytes));
            } else if (kind == Kind::kBinary && bytes.at(0) == 2) {
                time_ = Number<std::uint64_t>(bytes, 1);
            } else if (kind == Kind::kBinary && bytes.at(0) == 1) {
                const Topic& topic = topics_.at(Number<std::uint32_t>(bytes, 1));
                return {.topic = topic.name, .at_ns = time_, .fields = topic.type.Fields(bytes.substr(13))};
            }
        }
    }

    /// What the server says about itself.
    json server;

private:
    enum class Kind : std::uint8_t { kText = 1, kBinary = 2 };

    struct Topic {
        std::string name;
        testing::MessageReader type;
    };

    void Handle(const json& message) {
        if (message["op"] == "serverInfo") {
            server = message;
        } else if (message["op"] == "advertise") {
            for (const json& channel : message["channels"]) {
                const std::uint32_t id = channel["id"];
                google::protobuf::BytesValue schema;  // In JSON, its text is base64.
                EXPECT_TRUE(google::protobuf::json::JsonStringToMessage(channel["schema"].dump(), &schema).ok());
                topics_.emplace(id, Topic{channel["topic"], {channel["schemaName"], schema.value()}});
                const json wish = {{"op", "subscribe"},
                                   {"subscriptions", json::array({{{"id", id}, {"channelId", id}}})}};
                const std::string text = wish.dump();
                // A whole text of up to 125 bytes, mixed with a key as the protocol demands. The key
                // 0 changes nothing.
                Send(std::string{'\x81', static_cast<char>(0x80U + text.size()), 0, 0, 0, 0} + text);
            }
        }
    }

    std::pair<Kind, std::string> TakeFrame() {
        const std::string start = Take(2);
        std::uint64_t size = static_cast<std::uint8_t>(start[1]);
        if (size >= 126) {
            const std::string digits = Take(size == 126 ? 2 : 8);
            size = 0;
            for (const char digit : digits) {
                size = size * 256 + static_cast<std::uint8_t>(digit);
            }
        }
        return {static_cast<Kind>(start[0] & 0x0f), Take(size)};
    }

    void Send(std::string_view text) {
        system::SendAll(socket_, {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
    }

    std::string Take(std::size_t count) {
        std::string bytes(count, '\0');
        for (std::size_t done = 0; done < count;) {
            const auto received =
                system::Receive(socket_, {reinterpret_cast<std::uint8_t*>(bytes.data()) + done, count - done});
            if (received.value_or(0) == 0) {
                throw std::runtime_error("The server sends nothing any more.");
            }
            done += *received;
        }
        return bytes;
    }

    template <class T>
    static T Number(std::string_view bytes, std::size_t offset) {
        return ReadLittleEndian<T>({reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()}, offset);
    }

    system::FileDescriptor socket_;
    std::map<std::uint32_t, Topic> topics_;
    std::uint64_t time_ = 0;
};

std::vector<TopicMessage> Heading(Time at, float yaw_deg) {
    Topics topics(runtime::UtcTime{});
    topics.Add(HeadingEstimate{.at = at, .valid = true, .yaw_deg = yaw_deg});
    return topics.Take();
}

constexpr float kStart = -1.0F;

/// Sends headings with this time until the viewer has begun to watch the topic.
void WaitUntilWatched(LiveView& view, Viewer& viewer, Time at) {
    std::jthread sending([&](const std::stop_token& stop) {
        while (!stop.stop_requested()) {
            view.Send(Heading(at, kStart));
            std::this_thread::sleep_for(10ms);
        }
    });
    EXPECT_EQ(viewer.Next().topic, "/heading");
}

/// The next message after the ones from WaitUntilWatched().
Viewer::Shown NextAfterStart(Viewer& viewer) {
    while (true) {
        if (Viewer::Shown shown = viewer.Next(); shown.fields["yaw_deg"] != kStart) {
            return shown;
        }
    }
}

TEST(LiveViewTest, ShowsEverythingWhenItHappened) {
    LiveView view(0);
    Viewer viewer(view.port());
    WaitUntilWatched(view, viewer, 1s);
    EXPECT_EQ(view.viewers(), 1U);
    EXPECT_EQ(viewer.server["name"], "PowerRay");
    EXPECT_THAT(viewer.server["capabilities"], Contains("time"));

    for (int i = 0; i < 100; ++i) {
        const Time at = 2s + i * 10ms;
        view.Send(Heading(at, static_cast<float>(i)));
        const Viewer::Shown shown = NextAfterStart(viewer);
        EXPECT_EQ(shown.fields["yaw_deg"], i);
        // The time travels separately, so it can also be the one from before.
        const auto shown_at = std::chrono::nanoseconds(shown.at_ns);
        EXPECT_TRUE(shown_at == at || shown_at == (i == 0 ? 1s : at - 10ms)) << shown_at << " instead of " << at;
    }
}

TEST(LiveViewTest, AViewerSurvivesMoreThanItCanTake) {
    LiveView view(0);
    Viewer viewer(view.port());
    WaitUntilWatched(view, viewer, 1s);
    std::vector<TopicMessage> messages;
    for (int i = 1; i <= 20'000; ++i) {
        messages.append_range(Heading(1s + i * 1ms, static_cast<float>(i)));
    }
    view.Send(messages);
    int yaw = 0;
    while (yaw < 20'000) {
        const int next = NextAfterStart(viewer).fields["yaw_deg"];
        EXPECT_GT(next, yaw);
        yaw = next;
    }
    EXPECT_EQ(view.viewers(), 1U);
}

TEST(LiveViewTest, TheTimeNeverGoesBack) {
    LiveView view(0);
    Viewer viewer(view.port());
    WaitUntilWatched(view, viewer, 5s);
    // Something that took a while to get here.
    view.Send(Heading(4s, 1.0F));
    EXPECT_EQ(NextAfterStart(viewer).at_ns, 5'000'000'000U);
}

TEST(LiveViewTest, SaysThatThePortIsTaken) {
    const LiveView first(0);
    const std::string expected = "Another program uses port " + std::to_string(first.port());
    EXPECT_THAT([&] { LiveView second(first.port()); }, ThrowsMessage<std::runtime_error>(expected));
}

/// The newest state that the component has published.
LichtblickState Last(runtime::Queue<LichtblickState>& states) { return runtime::testing::TakeAll(states).back(); }

TEST(LichtblickLiveTest, TellsTheOperatorWhereToConnectAndWhoIsWatching) {
    runtime::testing::Bench<Lichtblick> bench({{"port", 0}});
    auto& heading = bench.Sender<HeadingEstimate>("heading");
    auto& states = bench.Receiver<LichtblickState>("state");
    bench.Start();
    const LichtblickState alone = Last(states);
    ASSERT_THAT(alone.address, HasSubstr("ws://localhost:"));
    EXPECT_EQ(alone.viewers, 0U);
    EXPECT_EQ(alone.error, "");

    const std::string port = alone.address.substr(alone.address.rfind(':') + 1);
    std::optional<Viewer> viewer(static_cast<std::uint16_t>(std::stoi(port)));
    std::jthread sending([&](const std::stop_token& stop) {
        while (!stop.stop_requested()) {
            heading.Publish({.at = bench.clock().Now(), .valid = true, .yaw_deg = 7.0F});
            bench.RunFor(10ms);
            std::this_thread::sleep_for(1ms);
        }
    });
    EXPECT_EQ(viewer->Next().fields["yaw_deg"], 7.0);
    sending.request_stop();
    sending.join();
    EXPECT_EQ(Last(states).viewers, 1U);

    viewer.reset();
    std::size_t viewers = 1;
    for (int tries = 0; viewers > 0 && tries < 100; ++tries) {
        std::this_thread::sleep_for(20ms);
        bench.RunFor(1s);
        for (const LichtblickState& state : runtime::testing::TakeAll(states)) {
            viewers = state.viewers;
        }
    }
    EXPECT_EQ(viewers, 0U);
}

TEST(LichtblickLiveTest, WaitsForThePort) {
    std::optional<LiveView> other(0);
    const std::uint16_t port = other->port();
    runtime::testing::Bench<Lichtblick> bench({{"port", port}});
    auto& states = bench.Receiver<LichtblickState>("state");
    bench.Start();
    bench.RunFor(5s);
    const LichtblickState expected{.error = "Another program uses port " + std::to_string(port)};
    EXPECT_EQ(runtime::testing::TakeAll(states), std::vector{expected});

    other.reset();
    std::vector<LichtblickState> after;
    for (int tries = 0; after.empty() && tries < 100; ++tries) {
        std::this_thread::sleep_for(20ms);
        bench.RunFor(1s);
        after = runtime::testing::TakeAll(states);
    }
    EXPECT_EQ(after, std::vector{LichtblickState{.address = "ws://localhost:" + std::to_string(port)}});
}

}  // namespace
}  // namespace xiaobots::powerray
