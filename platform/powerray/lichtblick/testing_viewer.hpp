#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "nlohmann/json.hpp"

// What a viewer such as Lichtblick sees. It knows nothing about this app: it has only the
// messages and the description that comes with them.

namespace xiaobots::powerray::testing {

/// Reads messages of one type.
class MessageReader {
public:
    MessageReader(const std::string& type, std::string_view description);
    MessageReader(MessageReader&& other) noexcept;
    ~MessageReader();

    /// All fields by name. NaN is the text "NaN", and bytes are written in base64.
    nlohmann::json Fields(std::string_view message) const;
    /// True if there is such a number, text or switch. "a.b" is the field b in the field a.
    bool HasField(std::string_view path) const;

private:
    struct Description;
    std::unique_ptr<Description> description_;
};

/// One message of an MCAP file.
struct Saved {
    std::string topic;
    std::string type;
    std::uint64_t utc_ns = 0;
    nlohmann::json fields;
};

/// Everything in an MCAP file, in the order in which it was written. Fails the test if the file
/// is damaged. `complete` files also have an index at the end.
std::vector<Saved> ReadMcap(const std::filesystem::path& file, bool complete = true);

/// The messages of one topic.
std::vector<Saved> Only(const std::vector<Saved>& messages, std::string_view topic);

}  // namespace xiaobots::powerray::testing
