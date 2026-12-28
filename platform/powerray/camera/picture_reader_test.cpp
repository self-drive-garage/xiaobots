#include "platform/powerray/camera/picture_reader.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

Bytes ToBytes(std::string_view text) { return {text.begin(), text.end()}; }

TEST(PictureReader, ReadsPicturesOfDifferentSizes) {
    const Bytes stream = ToBytes("P6\n2 1\n255\nabcdefP6\n1 3\n255\n\n23456789P6\n1 1\n255\nxy");
    for (const std::size_t size : {std::size_t{1}, std::size_t{5}, stream.size()}) {
        PictureReader reader;
        std::vector<VideoFrame> frames;
        for (std::size_t at = 0; at < stream.size(); at += size) {
            const auto piece = std::span(stream).subspan(at, std::min(size, stream.size() - at));
            frames.append_range(reader.Add(piece, Time(at)));
        }
        ASSERT_EQ(frames.size(), 2U) << size;  // The third is not complete yet.
        EXPECT_EQ(frames[0].width, 2);
        EXPECT_EQ(frames[0].height, 1);
        EXPECT_EQ(frames[0].rgb, ToBytes("abcdef"));
        EXPECT_EQ(frames[1].width, 1);
        EXPECT_EQ(frames[1].height, 3);
        EXPECT_EQ(frames[1].rgb, ToBytes("\n23456789"));
    }
}

TEST(PictureReader, RejectsDamagedHeaders) {
    for (const std::string_view header :
         {"P5\n1 1\n255\n", "P6\n1\n255\n", "P6\n0 1\n255\n", "P6\n1 5000\n255\n", "P6\n1 1 1\n255\n",
          "P6\n1 1\n65535\n", "this is not a picture and it has no end of line"}) {
        PictureReader reader;
        EXPECT_THROW(reader.Add(ToBytes(header), Time(0)), std::runtime_error) << header;
    }
}

}  // namespace
}  // namespace xiaobots::powerray
