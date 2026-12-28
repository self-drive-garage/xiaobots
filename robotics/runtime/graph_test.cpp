#include "robotics/runtime/graph.hpp"

#include <stdexcept>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "robotics/runtime/testing/test_components.hpp"

namespace xiaobots::runtime {
namespace {

using ::testing::HasSubstr;

/// Has one port of every kind.
class Everything final : public Component {
public:
    explicit Everything(Setup& setup)
        : needed_(setup.ports, "needed", 4),
          extra_(setup.ports, "extra", Need::Optional),
          text_(setup.ports, "text"),
          number_(setup.ports, "number"),
          single_(setup.ports, "single", Readers::OnlyOne),
          real_time_(setup.settings.Get<bool>("real_time", false)) {}

    void Step(Time) override {}
    bool NeedsRealTime() const override { return real_time_; }

private:
    Queue<int> needed_;
    Latest<int> extra_;
    Output<std::string> text_;
    Output<int> number_;
    Output<int> single_;
    bool real_time_;
};

/// Builds the graph and returns the error, or the node names in running order.
std::string Build(const char* nodes, const char* clock = "real") {
    Registry registry;
    registry.Add<testing::Counter>("Counter");
    registry.Add<testing::Doubler>("Doubler");
    registry.Add<Everything>("Everything");
    const ManualClock manual;
    try {
        const DagSpec dag = ParseDag({{"clock", clock}, {"nodes", nlohmann::json::parse(nodes)}});
        const Graph graph(dag, registry, manual, std::stop_source());
        std::string order;
        for (const auto& node : graph.nodes()) {
            order += (order.empty() ? "" : " ") + node->name;
        }
        return order;
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
}

TEST(GraphTest, RunsEveryNodeAfterItsInputs) {
    EXPECT_EQ(Build(R"({
        "a_last": {"type": "Doubler", "lane": "x", "inputs": {"in": "middle.out"}},
        "middle": {"type": "Doubler", "lane": "x", "inputs": {"in": ["z_first.out", "other.out"]}},
        "other": {"type": "Counter", "lane": "y"},
        "z_first": {"type": "Counter", "lane": "y"}
    })"),
              "z_first other middle a_last");
}

TEST(GraphTest, ALoopIsAnErrorUnlessItIsFeedback) {
    EXPECT_EQ(Build(R"({
        "a": {"type": "Doubler", "lane": "x", "inputs": {"in": "b.out"}},
        "b": {"type": "Doubler", "lane": "x", "inputs": {"in": "a.out"}}
    })"),
              "the inputs form a loop: a needs b needs a. One of them must be listed under \"feedback\"");
    EXPECT_EQ(Build(R"({
        "a": {"type": "Doubler", "lane": "x", "inputs": {"in": "b.out"}},
        "b": {"type": "Doubler", "lane": "x", "feedback": {"in": "a.out"}}
    })"),
              "b a");
}

TEST(GraphTest, ExplainsWhatDoesNotFit) {
    EXPECT_EQ(Build(R"({"a": {"type": "Countr", "lane": "x"}})"), "node 'a' has the unknown type 'Countr'");
    EXPECT_EQ(Build(R"({"a": {"type": "Counter", "lane": "x", "config": {"cuont": 1}}})"),
              "node 'a' has an unknown setting 'cuont'");
    EXPECT_EQ(Build(R"({"a": {"type": "Everything", "lane": "x"}})"), "'a.needed' must be connected");
    EXPECT_EQ(Build(R"({"a": {"type": "Counter", "lane": "x", "inputs": {"in": "a.out"}}})"),
              "'a.in' does not exist: this type of node has no such input");
    EXPECT_EQ(Build(R"({"a": {"type": "Doubler", "lane": "x", "inputs": {"in": "b.out"}}})"),
              "'a.in' reads from the node 'b', which does not exist");
    EXPECT_EQ(Build(R"({
        "a": {"type": "Doubler", "lane": "x", "inputs": {"in": "b.result"}},
        "b": {"type": "Counter", "lane": "x"}
    })"),
              "'a.in' reads 'b.result', which does not exist");
    EXPECT_THAT(Build(R"({
        "a": {"type": "Doubler", "lane": "x", "inputs": {"in": "b.text"}},
        "b": {"type": "Everything", "lane": "x", "inputs": {"needed": "c.out"}},
        "c": {"type": "Counter", "lane": "x"}
    })"),
                HasSubstr("'a.in' expects int, but 'b.text' sends std::"));
}

TEST(GraphTest, AnExclusiveOutputHasOneReader) {
    EXPECT_EQ(Build(R"({
        "a": {"type": "Doubler", "lane": "x", "inputs": {"in": "c.single"}},
        "b": {"type": "Doubler", "lane": "x", "inputs": {"in": "c.single"}},
        "c": {"type": "Everything", "lane": "x", "inputs": {"needed": "d.out"}},
        "d": {"type": "Counter", "lane": "x"}
    })"),
              "'c.single' may have only one reader, but 'a.in' and 'b.in' both read it");
}

TEST(GraphTest, RealDevicesNeedTheRealClock) {
    const char* nodes = R"({
        "a": {"type": "Everything", "lane": "x", "inputs": {"needed": "b.out"}, "config": {"real_time": true}},
        "b": {"type": "Counter", "lane": "x"}
    })";
    EXPECT_EQ(Build(nodes, "real"), "b a");
    EXPECT_THAT(Build(nodes, "virtual"), HasSubstr("cannot run on a virtual clock"));
}

}  // namespace
}  // namespace xiaobots::runtime
