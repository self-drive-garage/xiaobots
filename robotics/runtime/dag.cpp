#include "robotics/runtime/dag.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace xiaobots::runtime {
namespace {

using nlohmann::json;

constexpr int kMaxExtends = 8;

template <class... Args>
[[noreturn]] void Fail(std::format_string<Args...> message, Args&&... args) {
    throw std::invalid_argument(std::format(message, std::forward<Args>(args)...));
}

void CheckKeys(const json& object, const std::string& where, std::initializer_list<std::string_view> allowed) {
    if (!object.is_object()) {
        Fail("{} must be an object", where);
    }
    for (const auto& [key, value] : object.items()) {
        if (std::ranges::find(allowed, key) == allowed.end()) {
            Fail("{} has an unknown entry '{}'", where, key);
        }
    }
}

std::string RequireText(const json& object, const std::string& key, const std::string& where) {
    const auto found = object.find(key);
    if (found == object.end() || !found->is_string() || found->get_ref<const std::string&>().empty()) {
        Fail("{} needs a \"{}\"", where, key);
    }
    return found->get<std::string>();
}

/// Applies the differences in `changes` to `base`.
void Extend(json& base, const json& changes) {
    for (const auto& [key, value] : changes.items()) {
        if (key == "arguments" && base[key].is_object()) {
            base[key].update(value);
            continue;
        }
        if (key != "nodes") {
            base[key] = value;
            continue;
        }
        json& nodes = base["nodes"];
        if (!nodes.is_object()) {
            nodes = json::object();
        }
        for (const auto& [name, node] : value.items()) {
            if (node.is_object() && node.contains("type")) {
                nodes[name] = node;
            } else if (node.is_null()) {
                if (nodes.erase(name) == 0) {
                    Fail("cannot remove node '{}': the file it extends has no such node", name);
                }
            } else if (!nodes.contains(name)) {
                Fail("node '{}' needs a \"type\"", name);
            } else {
                nodes[name].merge_patch(node);
            }
        }
    }
}

json ReadFile(const std::filesystem::path& file, int depth) {
    if (depth > kMaxExtends) {
        Fail("{}: too many files extend each other", file.string());
    }
    std::ifstream stream(file);
    if (!stream) {
        Fail("cannot read the DAG file {}", file.string());
    }
    json document;
    try {
        document = json::parse(stream, nullptr, /*allow_exceptions=*/true, /*ignore_comments=*/true);
    } catch (const json::exception& error) {
        Fail("{}: {}", file.string(), error.what());
    }
    if (!document.is_object()) {
        Fail("{}: a DAG file must be an object", file.string());
    }
    const auto extends = document.find("extends");
    if (extends == document.end()) {
        return document;
    }
    json base = ReadFile(file.parent_path() / extends->get<std::string>(), depth + 1);
    document.erase("extends");
    try {
        Extend(base, document);
    } catch (const std::invalid_argument& error) {
        Fail("{}: {}", file.string(), error.what());
    }
    return base;
}

/// The text of a command line flag as the type of its default value.
json ConvertArgument(const std::string& name, const json& fallback, const std::string& text) {
    if (fallback.is_null() || fallback.is_string()) {
        return text;
    }
    json value = json::parse(text, nullptr, /*allow_exceptions=*/false);
    const bool same_kind = fallback.is_number() ? value.is_number() : value.type() == fallback.type();
    if (!same_kind) {
        Fail("--{} must look like {}, not '{}'", name, fallback.dump(), text);
    }
    return value;
}

/// The name after the "$", or nullopt if this is an ordinary value.
std::optional<std::string> ArgumentIn(const json& value) {
    if (!value.is_string() || !value.get_ref<const std::string&>().starts_with('$')) {
        return std::nullopt;
    }
    return value.get<std::string>().substr(1);
}

void FindArguments(const json& value, std::set<std::string>& names) {
    if (value.is_structured()) {
        for (const json& part : value) {
            FindArguments(part, names);
        }
    } else if (const auto name = ArgumentIn(value)) {
        names.insert(*name);
    }
}

/// Removes the arguments that were only for nodes that an extending file has replaced.
void DropUnusedArguments(json& document) {
    const auto arguments = document.find("arguments");
    if (arguments == document.end() || !arguments->is_object()) {
        return;
    }
    std::set<std::string> used;
    FindArguments(document.value("nodes", json()), used);
    FindArguments(document.value("speed", json()), used);
    json kept = json::object();
    for (const auto& [name, value] : arguments->items()) {
        if (used.contains(name)) {
            kept[name] = value;
        }
    }
    *arguments = std::move(kept);
}

void FillArguments(json& value, const json& arguments, const std::string& where) {
    if (value.is_structured()) {
        for (json& part : value) {
            FillArguments(part, arguments, where);
        }
        return;
    }
    const std::optional<std::string> argument = ArgumentIn(value);
    if (!argument) {
        return;
    }
    const std::string& name = *argument;
    const auto found = arguments.find(name);
    if (found == arguments.end()) {
        Fail("{} uses ${}, which is not in \"arguments\"", where, name);
    }
    if (found->is_null()) {
        Fail("--{} is needed", name);
    }
    value = *found;
}

Source ParseSource(const json& value, const std::string& where) {
    const std::string text = value.is_string() ? value.get<std::string>() : "";
    const std::size_t dot = text.find('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 == text.size() ||
        text.find('.', dot + 1) != std::string::npos) {
        Fail("{}: a source is written \"node.port\", not {}", where, value.dump());
    }
    return {text.substr(0, dot), text.substr(dot + 1)};
}

Wires ParseWires(const json& node, const std::string& key, const std::string& where) {
    Wires wires;
    const json& ports = node.value(key, json::object());
    if (!ports.is_object()) {
        Fail("{}: \"{}\" must be an object", where, key);
    }
    for (const auto& [port, value] : ports.items()) {
        const std::string place = std::format("{}, port '{}'", where, port);
        std::vector<Source>& sources = wires[port];
        for (const json& source : value.is_array() ? value : json::array({value})) {
            sources.push_back(ParseSource(source, place));
        }
        if (sources.empty()) {
            Fail("{} has no source", place);
        }
    }
    return wires;
}

}  // namespace

json ReadDag(const std::filesystem::path& file) {
    json document = ReadFile(file, 0);
    DropUnusedArguments(document);
    return document;
}

DagSpec ParseDag(json document, const std::map<std::string, std::string>& arguments) {
    CheckKeys(document, "the DAG file", {"description", "clock", "speed", "arguments", "nodes"});

    json& values = document["arguments"];
    if (values.is_null()) {
        values = json::object();
    }
    for (const auto& [name, text] : arguments) {
        const auto found = values.find(name);
        if (found == values.end()) {
            Fail("there is no --{} here", name);
        }
        *found = ConvertArgument(name, *found, text);
    }

    DagSpec dag;
    const std::string clock = document.value("clock", "real");
    if (clock != "real" && clock != "virtual") {
        Fail("\"clock\" must be \"real\" or \"virtual\", not \"{}\"", clock);
    }
    dag.clock = clock == "real" ? ClockKind::Real : ClockKind::Virtual;
    json& speed = document["speed"];
    if (speed.is_null()) {
        speed = 1.0;
    }
    FillArguments(speed, values, "\"speed\"");
    if (!speed.is_number() || speed < 0.0) {
        Fail("\"speed\" must be a number that is not negative");
    }
    dag.speed = speed.get<double>();

    if (!document.contains("nodes") || !document["nodes"].is_object() || document["nodes"].empty()) {
        Fail("the DAG file has no nodes");
    }
    for (auto& [name, node] : document["nodes"].items()) {
        const std::string where = std::format("node '{}'", name);
        if (name.empty() || name.contains('.')) {
            Fail("{}: a node name cannot be empty or contain a dot", where);
        }
        CheckKeys(node, where, {"type", "lane", "inputs", "feedback", "config"});
        if (node.contains("config")) {
            FillArguments(node["config"], values, where);
        }
        NodeSpec& spec = dag.nodes[name];
        spec.type = RequireText(node, "type", where);
        spec.lane = RequireText(node, "lane", where);
        spec.inputs = ParseWires(node, "inputs", where);
        spec.feedback = ParseWires(node, "feedback", where);
        spec.config = node.value("config", json::object());
    }
    dag.document = std::move(document);
    return dag;
}

}  // namespace xiaobots::runtime
