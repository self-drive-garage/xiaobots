#include "robotics/runtime/dag.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace xiaobots::runtime {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

class DagFileTest : public ::testing::Test {
protected:
    std::filesystem::path Write(const std::string& name, const std::string& text) {
        const std::filesystem::path file = std::filesystem::path(::testing::TempDir()) / name;
        std::ofstream(file) << text;
        return file;
    }
};

TEST_F(DagFileTest, ReadsNodesWiresAndComments) {
    const DagSpec dag = ParseDag(ReadDag(Write("plain.jsonc", R"({
        // Comments are fine.
        "description": "test",
        "nodes": {
            "counter": {"type": "Counter", "lane": "a", "config": {"count": 2}},
            "sum": {
                "type": "Sum", "lane": "b",
                "inputs": {"one": "counter.out", "many": ["counter.out", "sum2.out"]},
                "feedback": {"last": "sum.out"}
            }
        }
    })")));
    EXPECT_EQ(dag.clock, ClockKind::Real);
    ASSERT_EQ(dag.nodes.size(), 2u);
    EXPECT_EQ(dag.nodes.at("counter").config["count"], 2);
    const NodeSpec& sum = dag.nodes.at("sum");
    EXPECT_EQ(sum.lane, "b");
    EXPECT_THAT(sum.inputs.at("one"), ElementsAre(Source{"counter", "out"}));
    EXPECT_THAT(sum.inputs.at("many"), ElementsAre(Source{"counter", "out"}, Source{"sum2", "out"}));
    EXPECT_THAT(sum.feedback.at("last"), ElementsAre(Source{"sum", "out"}));
}

TEST_F(DagFileTest, AnExtendingFileListsOnlyTheDifferences) {
    Write("base.jsonc", R"({
        "description": "base",
        "arguments": {"folder": "a", "limit": 1},
        "nodes": {
            "camera": {"type": "LiveCamera", "lane": "camera", "config": {"port": 1}},
            "helm": {"type": "Helm", "lane": "control", "inputs": {"stick": "window.stick", "motor": "window.motor"},
                     "config": {"slow": 1, "fast": 2, "limit": "$limit"}},
            "recorder": {"type": "Recorder", "lane": "disk", "config": {"folder": "$folder"}}
        }
    })");
    const auto child = Write("child.jsonc", R"({
        "extends": "base.jsonc",
        "clock": "virtual",
        "speed": "$speed",
        "arguments": {"limit": 5, "file": null, "speed": 1},
        "nodes": {
            "camera": {"type": "FakeCamera", "lane": "fake", "config": {"file": "$file"}},
            "helm": {"inputs": {"motor": null, "policy": "policy.motion"}, "config": {"fast": 3}},
            "policy": {"type": "Policy", "lane": "policy"},
            "recorder": null
        }
    })");
    // "folder" was only for the recorder.
    EXPECT_EQ(ReadDag(child)["arguments"], (nlohmann::json{{"limit", 5}, {"file", nullptr}, {"speed", 1}}));
    const DagSpec dag = ParseDag(ReadDag(child), {{"file", "x"}, {"speed", "0.5"}});
    EXPECT_EQ(dag.clock, ClockKind::Virtual);
    EXPECT_EQ(dag.speed, 0.5);
    EXPECT_EQ(dag.document["description"], "base");
    EXPECT_FALSE(dag.nodes.contains("recorder"));
    EXPECT_TRUE(dag.nodes.contains("policy"));
    // A new type is a new node: nothing of the old one is left.
    EXPECT_EQ(dag.nodes.at("camera").type, "FakeCamera");
    EXPECT_EQ(dag.nodes.at("camera").config, (nlohmann::json{{"file", "x"}}));
    // Without a type, only the listed parts change.
    const NodeSpec& helm = dag.nodes.at("helm");
    EXPECT_EQ(helm.type, "Helm");
    EXPECT_EQ(helm.config, (nlohmann::json{{"slow", 1}, {"fast", 3}, {"limit", 5}}));
    EXPECT_TRUE(helm.inputs.contains("stick"));
    EXPECT_TRUE(helm.inputs.contains("policy"));
    EXPECT_FALSE(helm.inputs.contains("motor"));
}

TEST_F(DagFileTest, ReportsProblemsWithTheFiles) {
    EXPECT_THAT([] { ReadDag("/does/not/exist.jsonc"); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("cannot read the DAG file")));
    const auto broken = Write("broken.jsonc", "{\"nodes\": ");
    EXPECT_THAT([&] { ReadDag(broken); }, ThrowsMessage<std::invalid_argument>(HasSubstr("broken.jsonc")));
    const auto loop = Write("loop.jsonc", R"({"extends": "loop.jsonc"})");
    EXPECT_THAT([&] { ReadDag(loop); }, ThrowsMessage<std::invalid_argument>(HasSubstr("too many files")));
    Write("small.jsonc", R"({"nodes": {"a": {"type": "A", "lane": "a"}}})");
    const auto removes = Write("removes.jsonc", R"({"extends": "small.jsonc", "nodes": {"b": null}})");
    EXPECT_THAT([&] { ReadDag(removes); }, ThrowsMessage<std::invalid_argument>(HasSubstr("cannot remove node 'b'")));
    const auto typeless = Write("typeless.jsonc", R"({"extends": "small.jsonc", "nodes": {"b": {"lane": "x"}}})");
    EXPECT_THAT([&] { ReadDag(typeless); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("node 'b' needs a \"type\"")));
}

TEST(DagArgumentsTest, FillInTheConfig) {
    const nlohmann::json document = {
        {"arguments", {{"folder", nullptr}, {"rate", 5}, {"name", "x"}}},
        {"nodes",
         {{"a",
           {{"type", "A"},
            {"lane", "a"},
            {"config", {{"folder", "$folder"}, {"rate", "$rate"}, {"list", {"$name", "plain"}}}}}}}}};
    const DagSpec dag = ParseDag(document, {{"folder", "/tmp/$x"}, {"rate", "7"}});
    EXPECT_EQ(dag.nodes.at("a").config, (nlohmann::json{{"folder", "/tmp/$x"}, {"rate", 7}, {"list", {"x", "plain"}}}));
    EXPECT_EQ(dag.document["arguments"]["rate"], 7);

    EXPECT_THAT([&] { ParseDag(document); }, ThrowsMessage<std::invalid_argument>("--folder is needed"));
    EXPECT_THAT([&] { ParseDag(document, {{"folder", "a"}, {"rate", "fast"}}); },
                ThrowsMessage<std::invalid_argument>("--rate must look like 5, not 'fast'"));
    EXPECT_THAT([&] { ParseDag(document, {{"colour", "red"}}); },
                ThrowsMessage<std::invalid_argument>("there is no --colour here"));
}

TEST(DagStructureTest, RejectsMistakes) {
    const auto error = [](const char* text) -> std::string {
        try {
            ParseDag(nlohmann::json::parse(text));
        } catch (const std::invalid_argument& failure) {
            return failure.what();
        }
        return "accepted";
    };
    EXPECT_EQ(error(R"({"nodes": {}})"), "the DAG file has no nodes");
    EXPECT_EQ(error(R"({"nods": {}})"), "the DAG file has an unknown entry 'nods'");
    EXPECT_EQ(error(R"({"clock": "fast", "nodes": {}})"), "\"clock\" must be \"real\" or \"virtual\", not \"fast\"");
    EXPECT_EQ(error(R"({"speed": -1, "nodes": {}})"), "\"speed\" must be a number that is not negative");
    EXPECT_EQ(error(R"({"nodes": {"a": {"lane": "x"}}})"), "node 'a' needs a \"type\"");
    EXPECT_EQ(error(R"({"nodes": {"a": {"type": "A"}}})"), "node 'a' needs a \"lane\"");
    EXPECT_EQ(error(R"({"nodes": {"a.b": {"type": "A", "lane": "x"}}})"),
              "node 'a.b': a node name cannot be empty or contain a dot");
    EXPECT_EQ(error(R"({"nodes": {"a": {"type": "A", "lane": "x", "input": {}}}})"),
              "node 'a' has an unknown entry 'input'");
    EXPECT_EQ(error(R"({"nodes": {"a": {"type": "A", "lane": "x", "inputs": {"p": "b"}}}})"),
              "node 'a', port 'p': a source is written \"node.port\", not \"b\"");
    EXPECT_EQ(error(R"({"nodes": {"a": {"type": "A", "lane": "x", "inputs": {"p": []}}}})"),
              "node 'a', port 'p' has no source");
}

}  // namespace
}  // namespace xiaobots::runtime
