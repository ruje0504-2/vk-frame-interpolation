# vk-frame-interpolation

GPU frame interpolation for Vulkan. A C11 header and two GLSL shaders.
No CPU pixel processing or runtime DLL.

## Build

Requires Vulkan headers, CMake 3.20+, glslangValidator and spirv-val.

    cmake -S . -B build
    cmake --build build
    ctest --test-dir build

The GPU test runs on any Vulkan device and is skipped when none exists.

See [integration](INTEGRATION.md) for resources, modes, phases, timing and limitations.

[MIT License](LICENSE)
