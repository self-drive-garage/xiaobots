#include "platform/powerray/camera/picture_order.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

// The header is a "sequence parameter set" of the H.264 standard (sections 7.3.2.1.1 and E.1):
// fields of different sizes, bit after bit. The comments give their names in the standard. Most of
// them are only read to find the end, where the order of the pictures belongs.

namespace xiaobots::powerray {
namespace {

using Bits = std::vector<bool>;

constexpr std::array<std::uint8_t, 3> kStartCode = {0, 0, 1};
/// The type of the header among the parts of a picture.
constexpr unsigned kHeader = 7;

/// The profiles with more fields, such as High.
constexpr std::array<unsigned, 13> kHighProfiles = {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135};

/// Without the 3 that follows two zeros wherever they could be taken for a start code.
Bits ToBits(std::span<const std::uint8_t> bytes) {
    Bits bits;
    int zeros = 0;
    for (const std::uint8_t byte : bytes) {
        if (zeros >= 2 && byte == 3) {
            zeros = 0;
            continue;
        }
        zeros = byte == 0 ? zeros + 1 : 0;
        for (int i = 7; i >= 0; --i) {
            bits.push_back((byte >> i & 1) != 0);
        }
    }
    return bits;
}

Bytes ToBytes(Bits bits) {
    bits.push_back(true);  // the end
    bits.resize((bits.size() + 7) / 8 * 8);
    Bytes bytes;
    int zeros = 0;
    for (std::size_t i = 0; i < bits.size(); i += 8) {
        unsigned byte = 0;
        for (std::size_t j = i; j < i + 8; ++j) {
            byte = byte << 1U | static_cast<unsigned>(bits[j]);
        }
        if (zeros >= 2 && byte <= 3) {
            bytes.push_back(3);
            zeros = 0;
        }
        zeros = byte == 0 ? zeros + 1 : 0;
        bytes.push_back(static_cast<std::uint8_t>(byte));
    }
    return bytes;
}

/// Reads one field after the other. Throws std::out_of_range if there is no more.
class Reader {
public:
    explicit Reader(const Bits& bits) : bits_(bits) {}

    std::size_t position() const { return position_; }

    bool Flag() { return bits_.at(position_++); }

    unsigned Fixed(int size, unsigned value = 0) {
        for (; size > 0; --size) {
            value = value << 1U | static_cast<unsigned>(Flag());
        }
        return value;
    }

    /// A number of any size. It is saved plus 1, so that its first digit is a 1, and behind as many
    /// zeros as it has more digits.
    unsigned Number() {
        int more_digits = 0;
        while (!Flag()) {
            ++more_digits;
        }
        return Fixed(more_digits, 1) - 1;
    }

private:
    const Bits& bits_;
    std::size_t position_ = 0;
};

void AddNumber(Bits& bits, unsigned value) {
    const unsigned saved = value + 1;
    const int more_digits = std::bit_width(saved) - 1;
    bits.resize(bits.size() + static_cast<std::size_t>(more_digits));
    for (int i = more_digits; i >= 0; --i) {
        bits.push_back((saved >> i & 1U) != 0);
    }
}

void SkipRates(Reader& reader) {
    const unsigned count = reader.Number() + 1;  // cpb_cnt_minus1
    reader.Fixed(8);                             // bit_rate_scale, cpb_size_scale
    for (unsigned i = 0; i < count; ++i) {
        reader.Number();  // bit_rate_value_minus1
        reader.Number();  // cpb_size_value_minus1
        reader.Flag();    // cbr_flag
    }
    reader.Fixed(20);  // the sizes of four other fields
}

/// Returns nullopt if the header says something about the order already, or if it has fields that
/// no camera we know uses.
std::optional<Bits> WithOrder(Bits header) {
    Reader reader(header);
    const unsigned profile = reader.Fixed(8);
    reader.Fixed(16);  // constraint_set flags, level_idc
    reader.Number();   // seq_parameter_set_id
    if (std::ranges::contains(kHighProfiles, profile)) {
        if (reader.Number() == 3) {  // chroma_format_idc
            reader.Flag();           // separate_colour_plane_flag
        }
        reader.Number();      // bit_depth_luma_minus8
        reader.Number();      // bit_depth_chroma_minus8
        reader.Flag();        // qpprime_y_zero_transform_bypass_flag
        if (reader.Flag()) {  // seq_scaling_matrix_present_flag
            return std::nullopt;
        }
    }
    reader.Number();                              // log2_max_frame_num_minus4
    const unsigned order_type = reader.Number();  // pic_order_cnt_type
    if (order_type == 1) {
        return std::nullopt;
    }
    if (order_type == 0) {
        reader.Number();  // log2_max_pic_order_cnt_lsb_minus4
    }
    const unsigned references = reader.Number();  // max_num_ref_frames
    reader.Flag();                                // gaps_in_frame_num_value_allowed_flag
    reader.Number();                              // pic_width_in_mbs_minus1
    reader.Number();                              // pic_height_in_map_units_minus1
    if (!reader.Flag()) {                         // frame_mbs_only_flag
        reader.Flag();                            // mb_adaptive_frame_field_flag
    }
    reader.Flag();        // direct_8x8_inference_flag
    if (reader.Flag()) {  // frame_cropping_flag
        for (int side = 0; side < 4; ++side) {
            reader.Number();
        }
    }
    const bool has_extras = reader.Flag();  // vui_parameters_present_flag
    if (has_extras) {
        if (reader.Flag() && reader.Fixed(8) == 255) {  // aspect_ratio_info_present_flag, aspect_ratio_idc
            reader.Fixed(32);                           // sar_width, sar_height
        }
        if (reader.Flag()) {  // overscan_info_present_flag
            reader.Flag();    // overscan_appropriate_flag
        }
        if (reader.Flag()) {      // video_signal_type_present_flag
            reader.Fixed(4);      // video_format, video_full_range_flag
            if (reader.Flag()) {  // colour_description_present_flag
                reader.Fixed(24);
            }
        }
        if (reader.Flag()) {  // chroma_loc_info_present_flag
            reader.Number();
            reader.Number();
        }
        if (reader.Flag()) {   // timing_info_present_flag
            reader.Fixed(32);  // num_units_in_tick
            reader.Fixed(32);  // time_scale
            reader.Flag();     // fixed_frame_rate_flag
        }
        const bool nal_rates = reader.Flag();  // nal_hrd_parameters_present_flag
        if (nal_rates) {
            SkipRates(reader);
        }
        const bool vcl_rates = reader.Flag();  // vcl_hrd_parameters_present_flag
        if (vcl_rates) {
            SkipRates(reader);
        }
        if (nal_rates || vcl_rates) {
            reader.Flag();  // low_delay_hrd_flag
        }
        reader.Flag();        // pic_struct_present_flag
        if (reader.Flag()) {  // bitstream_restriction_flag
            return std::nullopt;
        }
    }

    header.resize(reader.position() - 1);
    if (!has_extras) {
        header.push_back(true);            // vui_parameters_present_flag
        header.resize(header.size() + 8);  // none of the extras
    }
    header.push_back(true);  // bitstream_restriction_flag
    header.push_back(true);  // motion_vectors_over_pic_boundaries_flag
    // Four times what the standard assumes if nothing is said: max_bytes_per_pic_denom,
    // max_bits_per_mb_denom, log2_max_mv_length_horizontal and _vertical.
    for (const unsigned value : {2U, 1U, 15U, 15U}) {
        AddNumber(header, value);
    }
    AddNumber(header, 0);           // max_num_reorder_frames
    AddNumber(header, references);  // max_dec_frame_buffering
    return header;
}

}  // namespace

void StatePictureOrder(Bytes& picture) {
    const auto next_unit = [&](Bytes::iterator from) {
        return std::ranges::search(from, picture.end(), kStartCode.begin(), kStartCode.end());
    };
    auto header = next_unit(picture.begin()).end();
    while (header != picture.end() && (*header & 0x1fU) != kHeader) {
        header = next_unit(header).end();
    }
    if (header == picture.end()) {
        return;
    }
    ++header;
    auto end = next_unit(header).begin();
    while (end != header && *(end - 1) == 0) {
        --end;  // Zeros at the end belong to the next start code.
    }
    try {
        if (const auto bits = WithOrder(ToBits({header, end}))) {
            picture.insert_range(picture.erase(header, end), ToBytes(*bits));
        }
    } catch (const std::out_of_range&) {
        // It is damaged, and a decoder will say so.
    }
}

}  // namespace xiaobots::powerray
