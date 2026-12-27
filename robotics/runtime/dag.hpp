#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

// A DAG file says which components run and how they are connected. Changing what the app
// does means loading another file, not other code.
//
//     {
//         "description": "What this mode does.",
//         "extends": "other.jsonc",            // optional: start from another file
//         "clock": "real",                     // or "virtual", for replay and simulation
//         "speed": 1,                          // virtual clock only; 0 is as fast as possible
//         "arguments": {                       // command line flags and their defaults
//             "output": "~/Dives",
//             "recording": null                // no default: this flag must be given
//         },
//         "nodes": {
//             "recorder": {
//                 "type": "Recorder",                       // a name from the Registry
//                 "lane": "disk",                           // nodes in one lane share a thread
//                 "inputs": {"records": "telemetry.records"},   // or a list of sources
//                 "feedback": {"helm": "helm.state"},       // see Graph
//                 "config": {"folder": "$output"}           // "$name" is an argument,
//                                                           // which "speed" can use too
//             }
//         }
//     }
//
// A file that extends another one lists only the differences:
//   - a node with a "type" replaces the whole node of that name, or adds a new one;
//   - a node without a "type" changes only what it lists, and null removes an entry;
//   - a node set to null is removed.
// Arguments that no node uses any more disappear.

namespace xiaobots::runtime {

/// Where a wire starts. DAG files write it as "node.port".
struct Source {
    std::string node;
    std::string port;

    bool operator==(const Source&) const = default;
};

using Wires = std::map<std::string, std::vector<Source>>;

struct NodeSpec {
    std::string type;
    std::string lane;
    Wires inputs;
    Wires feedback;
    nlohmann::json config = nlohmann::json::object();
};

enum class ClockKind { Real, Virtual };

struct DagSpec {
    ClockKind clock = ClockKind::Real;
    double speed = 1.0;
    std::map<std::string, NodeSpec> nodes;
    /// The complete file after "extends" and the arguments are filled in. The app prints
    /// it, and a recording keeps a copy, so it is always clear what was running.
    nlohmann::json document;
};

/// Reads a DAG file and applies the files it extends.
nlohmann::json ReadDag(const std::filesystem::path& file);

/// Fills in the arguments and checks the structure of a document from ReadDag. Throws
/// std::invalid_argument with a message that names the wrong part.
DagSpec ParseDag(nlohmann::json document, const std::map<std::string, std::string>& arguments = {});

}  // namespace xiaobots::runtime
