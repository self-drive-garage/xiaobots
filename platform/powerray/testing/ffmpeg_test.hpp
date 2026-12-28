#pragma once

#include <stdexcept>

#include "gtest/gtest.h"
#include "robotics/system/subprocess.hpp"

namespace xiaobots::powerray::testing {

/// For tests that need FFmpeg. They are skipped on a computer that does not have it.
class FfmpegTest : public ::testing::Test {
protected:
    void SetUp() override {
        try {
            system::FindProgram("ffmpeg");
        } catch (const std::runtime_error& missing) {
            GTEST_SKIP() << missing.what();
        }
    }
};

}  // namespace xiaobots::powerray::testing
