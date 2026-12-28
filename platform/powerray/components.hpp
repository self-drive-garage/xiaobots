#pragma once

#include "platform/powerray/cockpit/window.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Every component that a DAG file of this app can name. A new one has to be added here once.
/// `open_window` is called when a graph with a cockpit starts.
runtime::Registry Components(OpenWindow open_window);

}  // namespace xiaobots::powerray
