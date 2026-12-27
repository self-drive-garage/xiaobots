#pragma once

#include "platform/powerray/messages/camera.hpp"

namespace xiaobots::powerray {

/// Writes into the header of a key picture that the pictures come in the order in which they are
/// shown. That is true for the PowerRay's camera, but it does not say so, and then a decoder holds
/// pictures back in case an earlier one is still to come: here for up to a third of a second.
/// Lichtblick waits only 10 ms for a picture, so it would never show one.
///
/// `picture` is H.264 with start codes. It stays as it is if it has no header, if the header
/// already says something about the order, or if this function cannot read it.
void StatePictureOrder(Bytes& picture);

}  // namespace xiaobots::powerray
