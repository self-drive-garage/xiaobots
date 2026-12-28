#include "platform/powerray/lichtblick/testing_viewer.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <map>
#include <ranges>
#include <stdexcept>

#include "google/protobuf/descriptor.h"
#include "google/protobuf/descriptor.pb.h"
#include "google/protobuf/descriptor_database.h"
#include "google/protobuf/dynamic_message.h"
#include "google/protobuf/json/json.h"
#include "google/protobuf/message.h"
#include "gtest/gtest.h"
// The app does not compress its files. Foxglove's library has these two inside as well, and on Linux
// the linker mixes them up.
#define MCAP_COMPRESSION_NO_LZ4
#define MCAP_COMPRESSION_NO_ZSTD
#define MCAP_IMPLEMENTATION
#include "mcap/reader.hpp"

namespace xiaobots::powerray::testing {

namespace protobuf = google::protobuf;

struct MessageReader::Description {
    protobuf::SimpleDescriptorDatabase files;
    protobuf::DescriptorPool pool{&files};
    protobuf::DynamicMessageFactory factory{&pool};
    const protobuf::Descriptor* type = nullptr;

    std::unique_ptr<protobuf::Message> Read(std::string_view bytes) {
        std::unique_ptr<protobuf::Message> message(factory.GetPrototype(type)->New());
        if (!message->ParseFromString(bytes)) {
            throw std::runtime_error("not a " + std::string(type->full_name()));
        }
        return message;
    }
};

MessageReader::MessageReader(const std::string& type, std::string_view description)
    : description_(std::make_unique<Description>()) {
    protobuf::FileDescriptorSet files;
    if (!files.ParseFromString(description)) {
        throw std::runtime_error("cannot read the description of " + type);
    }
    for (const protobuf::FileDescriptorProto& file : files.file()) {
        description_->files.Add(file);
    }
    description_->type = description_->pool.FindMessageTypeByName(type);
    if (description_->type == nullptr) {
        throw std::runtime_error("the description of " + type + " is not complete");
    }
}

MessageReader::MessageReader(MessageReader&& other) noexcept = default;
MessageReader::~MessageReader() = default;

nlohmann::json MessageReader::Fields(std::string_view message) const {
    protobuf::json::PrintOptions options;
    options.preserve_proto_field_names = true;
    options.always_print_fields_with_no_presence = true;
    std::string text;
    const auto status = protobuf::json::MessageToJsonString(*description_->Read(message), &text, options);
    if (!status.ok()) {
        throw std::runtime_error(std::string(status.message()));
    }
    return nlohmann::json::parse(text);
}

bool MessageReader::HasField(std::string_view path) const {
    const protobuf::Descriptor* type = description_->type;
    const protobuf::FieldDescriptor* field = nullptr;
    for (const auto name : std::views::split(path, '.')) {
        field = type == nullptr ? nullptr : type->FindFieldByName(std::string_view(name));
        if (field == nullptr) {
            return false;
        }
        type = field->message_type();
    }
    return field != nullptr && type == nullptr;
}

std::vector<Saved> ReadMcap(const std::filesystem::path& file, bool complete) {
    mcap::McapReader reader;
    const mcap::Status opened = reader.open(file.string());
    if (!opened.ok()) {
        ADD_FAILURE() << file << ": " << opened.message;
        return {};
    }
    if (complete) {
        const mcap::Status index = reader.readSummary(mcap::ReadSummaryMethod::NoFallbackScan);
        EXPECT_TRUE(index.ok()) << file << ": " << index.message;
    }
    std::vector<Saved> messages;
    std::map<mcap::SchemaId, MessageReader> types;
    mcap::ReadMessageOptions options;
    options.readOrder = mcap::ReadMessageOptions::ReadOrder::FileOrder;
    const auto problem = [&](const mcap::Status& status) { EXPECT_FALSE(complete) << file << ": " << status.message; };
    for (const mcap::MessageView& view : reader.readMessages(problem, options)) {
        const std::string_view bytes(reinterpret_cast<const char*>(view.message.data), view.message.dataSize);
        const mcap::Schema& schema = *view.schema;
        EXPECT_EQ(schema.encoding, "protobuf");
        EXPECT_EQ(view.channel->messageEncoding, "protobuf");
        const std::string_view description(reinterpret_cast<const char*>(schema.data.data()), schema.data.size());
        const MessageReader& type = types.try_emplace(schema.id, schema.name, description).first->second;
        messages.push_back({.topic = view.channel->topic,
                            .type = schema.name,
                            .utc_ns = view.message.logTime,
                            .fields = type.Fields(bytes)});
    }
    if (complete) {
        EXPECT_EQ(reader.statistics().value_or(mcap::Statistics()).messageCount, messages.size()) << file;
    }
    return messages;
}

std::vector<Saved> Only(const std::vector<Saved>& messages, std::string_view topic) {
    std::vector<Saved> found;
    std::ranges::copy_if(messages, std::back_inserter(found),
                         [&](const Saved& message) { return message.topic == topic; });
    return found;
}

}  // namespace xiaobots::powerray::testing
