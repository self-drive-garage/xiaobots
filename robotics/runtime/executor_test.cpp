#include "robotics/runtime/executor.hpp"

#include <chrono>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "robotics/runtime/testing/test_components.hpp"

namespace xiaobots::runtime {
namespace {

using namespace std::chrono_literals;
using ::testing::ElementsAre;
using ::testing::IsSupersetOf;
using ::testing::ThrowsMessage;

/// What happened during a run, in order.
class Log {
public:
    void Add(std::string line) {
        const std::scoped_lock lock(mutex_);
        lines_.push_back(std::move(line));
    }
    std::vector<std::string> lines() const {
        const std::scoped_lock lock(mutex_);
        return lines_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::string> lines_;
};

/// Logs every call and number. Asks for a stop after `stop_after` numbers.
class Logger final : public Component {
public:
    Logger(Setup& setup, Log& log)
        : in_(setup.ports, "in", 100, Need::Optional),
          stop_(setup.stop),
          log_(log),
          name_(setup.settings.Get<std::string>("name", "logger")),
          fail_in_(setup.settings.Get<std::string>("fail_in", "")),
          stop_after_(setup.settings.Get<int>("stop_after", 0)) {}

    void Start(Time) override { Do("start"); }
    void Step(Time now) override {
        while (const MessagePtr<int> number = in_.Pop()) {
            log_.Add(name_ + " " + std::to_string(*number) + " at " + std::to_string(now / 1ms));
            thread_ = std::this_thread::get_id();
            if (++seen_ == stop_after_) {
                stop_.request_stop();
            }
        }
        if (fail_in_ == "step") {
            throw std::runtime_error("broken step");
        }
    }
    void MakeSafe(Time) override { Do("safe"); }
    void Stop(Time) override { Do("stop"); }

    std::thread::id thread() const { return thread_; }

private:
    void Do(const std::string& what) {
        log_.Add(name_ + " " + what);
        if (fail_in_ == what) {
            throw std::runtime_error("broken " + what);
        }
    }

    Queue<int> in_;
    std::stop_source stop_;
    Log& log_;
    std::string name_;
    std::string fail_in_;
    int stop_after_;
    int seen_ = 0;
    std::thread::id thread_;
};

struct Fixture {
    explicit Fixture(const char* nodes) : dag(ParseDag({{"nodes", nlohmann::json::parse(nodes)}})) {
        registry.Add<testing::Counter>("Counter");
        registry.Add<testing::Doubler>("Doubler");
        registry.Add("Logger", [this](Setup& setup) { return std::make_unique<Logger>(setup, log); });
    }

    Log log;
    Registry registry;
    DagSpec dag;
    std::stop_source stop;
};

constexpr const char* kPipeline = R"({
    "counter": {"type": "Counter", "lane": "count", "config": {"period_ms": 10, "count": 3}},
    "doubler": {"type": "Doubler", "lane": "work", "inputs": {"in": "counter.out"}},
    "logger": {"type": "Logger", "lane": "main", "inputs": {"in": "doubler.out"}, "config": {"stop_after": 3}}
})";

TEST(VirtualTimeTest, JumpsFromEventToEvent) {
    Fixture fixture(kPipeline);
    ManualClock clock;
    Graph graph(fixture.dag, fixture.registry, clock, fixture.stop);
    VirtualTimeRun run(graph, clock, fixture.stop);
    run.RunToEnd(/*speed=*/0);
    EXPECT_THAT(fixture.log.lines(), ElementsAre("logger start", "logger 2 at 0", "logger 4 at 10", "logger 6 at 20",
                                                 "logger safe", "logger stop"));
}

TEST(VirtualTimeTest, RunUntilIncludesTheGivenTime) {
    Fixture fixture(kPipeline);
    ManualClock clock;
    Graph graph(fixture.dag, fixture.registry, clock, fixture.stop);
    VirtualTimeRun run(graph, clock, fixture.stop);
    EXPECT_TRUE(run.RunUntil(10ms));
    EXPECT_EQ(fixture.log.lines().back(), "logger 4 at 10");
    EXPECT_EQ(clock.Now(), 10ms);
    EXPECT_FALSE(run.RunUntil(1h));  // The logger stops the run after the third number.
    EXPECT_NO_THROW(run.Finish());
}

TEST(VirtualTimeTest, CanKeepPaceWithARealClock) {
    Fixture fixture(kPipeline);
    ManualClock clock;
    Graph graph(fixture.dag, fixture.registry, clock, fixture.stop);
    VirtualTimeRun run(graph, clock, fixture.stop);
    const auto start = std::chrono::steady_clock::now();
    run.RunToEnd(/*speed=*/1);
    EXPECT_GE(std::chrono::steady_clock::now() - start, 20ms);
}

TEST(RealTimeTest, LanesPassMessagesAndMainRunsOnTheCallingThread) {
    Fixture fixture(kPipeline);
    const SteadyClock clock;
    Graph graph(fixture.dag, fixture.registry, clock, fixture.stop);
    RunRealTime(graph, clock, fixture.stop);
    EXPECT_EQ(static_cast<Logger&>(*graph.nodes().back()->component).thread(), std::this_thread::get_id());
    EXPECT_EQ(fixture.log.lines().size(), 6u);
    EXPECT_EQ(fixture.log.lines().back(), "logger stop");
}

constexpr const char* kFailing = R"({
    "a": {"type": "Logger", "lane": "one", "config": {"name": "a"}},
    "b": {"type": "Logger", "lane": "two", "config": {"name": "b", "fail_in": "WHERE"}},
    "c": {"type": "Logger", "lane": "two", "config": {"name": "c"}}
})";

std::string Failing(const std::string& where) {
    std::string nodes = kFailing;
    return nodes.replace(nodes.find("WHERE"), 5, where);
}

TEST(ErrorTest, AnErrorStopsEverythingSafely) {
    for (const std::string where : {"step", "safe", "stop"}) {
        Fixture fixture(Failing(where).c_str());
        if (where != "step") {
            fixture.stop.request_stop();
        }
        const SteadyClock clock;
        Graph graph(fixture.dag, fixture.registry, clock, fixture.stop);
        EXPECT_THAT([&] { RunRealTime(graph, clock, fixture.stop); },
                    ThrowsMessage<std::runtime_error>("b: broken " + where));
        EXPECT_THAT(fixture.log.lines(), IsSupersetOf({"a safe", "b safe", "c safe", "a stop", "b stop", "c stop"}))
            << where;
    }
}

TEST(ErrorTest, NothingStartsAfterAFailedStart) {
    Fixture fixture(Failing("start").c_str());
    ManualClock clock;
    Graph graph(fixture.dag, fixture.registry, clock, fixture.stop);
    VirtualTimeRun run(graph, clock, fixture.stop);
    EXPECT_FALSE(run.RunUntil(1s));
    EXPECT_THAT([&] { run.Finish(); }, ThrowsMessage<std::runtime_error>("b: broken start"));
    EXPECT_THAT(fixture.log.lines(), ElementsAre("a start", "b start", "a safe", "a stop"));
}

}  // namespace
}  // namespace xiaobots::runtime
