#include "platform/powerray/cockpit/desktop_window.hpp"

#include <stdexcept>

// GLFW's header brings the OpenGL functions with it. Apple would rather see Metal, but OpenGL
// works on macOS and Linux.
#define GL_SILENCE_DEPRECATION
#define GL_GLEXT_PROTOTYPES
#define GLFW_INCLUDE_GLCOREARB
#include "GLFW/glfw3.h"
#include "imgui/imgui_impl_glfw.h"
#include "imgui/imgui_impl_opengl3.h"
#include "platform/powerray/cockpit/ui.hpp"

namespace xiaobots::powerray {
namespace {

constexpr int kWidth = 1220;
constexpr int kHeight = 790;
constexpr int kSmallestWidth = 790;
constexpr int kSmallestHeight = 525;

[[noreturn]] void ThrowError() {
    const char* reason = nullptr;
    glfwGetError(&reason);
    throw std::runtime_error(std::string("Could not open a window · ") +
                             (reason != nullptr ? reason : "unknown reason"));
}

class Glfw {
public:
    Glfw() {
        if (glfwInit() == GLFW_FALSE) {
            ThrowError();
        }
    }
    ~Glfw() { glfwTerminate(); }
    Glfw(const Glfw&) = delete;
    Glfw& operator=(const Glfw&) = delete;
};

struct DestroyWindow {
    void operator()(GLFWwindow* window) const { glfwDestroyWindow(window); }
};
using WindowHandle = std::unique_ptr<GLFWwindow, DestroyWindow>;

WindowHandle CreateWindow(const std::string& title) {
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    WindowHandle window(glfwCreateWindow(kWidth, kHeight, title.c_str(), nullptr, nullptr));
    if (window == nullptr) {
        ThrowError();
    }
    glfwSetWindowSizeLimits(window.get(), kSmallestWidth, kSmallestHeight, GLFW_DONT_CARE, GLFW_DONT_CARE);
    glfwMakeContextCurrent(window.get());
    glfwSwapInterval(0);  // The cockpit decides when to draw, and must never wait for the screen.
    return window;
}

class DesktopWindow final : public Window {
public:
    explicit DesktopWindow(const std::string& title) : window_(CreateWindow(title)) {
        ImGui_ImplGlfw_InitForOpenGL(window_.get(), /*install_callbacks=*/true);
        ImGui_ImplOpenGL3_Init("#version 150");
        glGenTextures(1, &picture_);
        glBindTexture(GL_TEXTURE_2D, picture_);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    ~DesktopWindow() override {
        glDeleteTextures(1, &picture_);
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
    }

    Input BeginFrame(Time) override {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        // The window stays open until this object goes away.
        const bool close_requested = glfwWindowShouldClose(window_.get()) == GLFW_TRUE;
        glfwSetWindowShouldClose(window_.get(), GLFW_FALSE);
        return {.focused = glfwGetWindowAttrib(window_.get(), GLFW_FOCUSED) == GLFW_TRUE,
                .close_requested = close_requested};
    }

    void EndFrame() override {
        ImGui::Render();
        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window_.get(), &width, &height);
        glViewport(0, 0, width, height);
        glClearColor(0.0F, 0.0F, 0.0F, 1.0F);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window_.get());
    }

    ImTextureID Upload(const VideoFrame& picture) override {
        glBindTexture(GL_TEXTURE_2D, picture_);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, picture.width, picture.height, 0, GL_RGB, GL_UNSIGNED_BYTE,
                     picture.rgb.data());
        return picture_;
    }

private:
    Glfw glfw_;
    WindowHandle window_;
    ui::Style style_;
    GLuint picture_ = 0;
};

}  // namespace

std::unique_ptr<Window> OpenDesktopWindow(const std::string& title) { return std::make_unique<DesktopWindow>(title); }

}  // namespace xiaobots::powerray
