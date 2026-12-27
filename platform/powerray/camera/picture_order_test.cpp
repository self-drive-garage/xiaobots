#include "platform/powerray/camera/picture_order.hpp"

#include <cstddef>
#include <span>

#include "gtest/gtest.h"
#include "platform/powerray/camera/testing_video.hpp"

namespace xiaobots::powerray {
namespace {

using testing::KeyPicture;

Bytes WithOrder(Bytes picture) {
    StatePictureOrder(picture);
    return picture;
}

// FFmpeg reads the expected headers here as intended: 0 pictures out of order, and everything
// else as before. To see that, let "ffmpeg -bsf:v trace_headers" print one.

TEST(PictureOrderTest, IsAddedToTheHeaderOfThePowerRay) {
    const Bytes header(testing::kPowerRayHeader.begin(), testing::kPowerRayHeader.end());
    Bytes expected(header.begin(), header.end() - 2);
    expected.append_range(Bytes{0xc3, 0xb4, 0x10, 0x08, 0x54});
    EXPECT_EQ(WithOrder(KeyPicture(header)), KeyPicture(expected));
}

TEST(PictureOrderTest, IsAddedToOtherHeadersToo) {
    // Without any of the extras at the end.
    EXPECT_EQ(WithOrder(KeyPicture({0x27, 0x4d, 0x00, 0x2a, 0x9a, 0x64, 0x02, 0x80, 0x2d, 0xc8})),
              KeyPicture({0x27, 0x4d, 0x00, 0x2a, 0x9a, 0x64, 0x02, 0x80, 0x2d, 0xd0, 0x0d, 0xa0, 0x80, 0x42, 0xa0}));
    // The High profile, with zeros that must not look like a start code.
    EXPECT_EQ(WithOrder(KeyPicture({0x67, 0x64, 0x00, 0x1e, 0xac, 0xd9, 0x40, 0xa0, 0x3d, 0xb0, 0x11,
                                    0x00, 0x00, 0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x32, 0x04})),
              KeyPicture({0x67, 0x64, 0x00, 0x1e, 0xac, 0xd9, 0x40, 0xa0, 0x3d, 0xb0, 0x11, 0x00, 0x00,
                          0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x32, 0x0d, 0xa0, 0x80, 0x42, 0x58}));
}

TEST(PictureOrderTest, PicturesThatNeedNothingStayAsTheyAre) {
    // The header of the test camera already says that the pictures are in order.
    const Bytes test_camera = KeyPicture({0x67, 0x42, 0xc0, 0x1e, 0xd9, 0x00, 0xa0, 0x3d, 0xb0, 0x11, 0x00, 0x00,
                                          0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x32, 0x8f, 0x16, 0x2e, 0x48});
    EXPECT_EQ(WithOrder(test_camera), test_camera);
    const Bytes no_header = {0, 0, 0, 1, 0x09, 0x30, 0, 0, 0, 1, 0x21, 0x9a};
    EXPECT_EQ(WithOrder(no_header), no_header);
    EXPECT_EQ(WithOrder({}), Bytes());
}

TEST(PictureOrderTest, DamagedHeadersStayAsTheyAre) {
    for (std::size_t size = 0; size + 2 < testing::kPowerRayHeader.size(); ++size) {
        const auto rest = std::span(testing::kPowerRayHeader).first(size);
        const Bytes picture = KeyPicture({rest.begin(), rest.end()});
        EXPECT_EQ(WithOrder(picture), picture) << size;
    }
}

}  // namespace
}  // namespace xiaobots::powerray
