# vk-frame-interpolation

GPU frame interpolation for Vulkan. A C11 header and two GLSL shaders.
No CPU pixel processing or runtime DLL.

## Build

Requires Vulkan headers, CMake 3.20+, glslangValidator and spirv-val.

    cmake -S . -B build
    cmake --build build
    ctest --test-dir build

See [integration](INTEGRATION.md) for resources, timing and limitations.

[MIT License](LICENSE)
