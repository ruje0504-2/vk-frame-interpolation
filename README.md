# vk-frame-interpolation

GPU frame interpolation for Vulkan: a C11 header (vkfi.h) and five GLSL
fragment shaders. frame_pyramid builds the luma pyramid, and frame_search,
frame_refine and frame_filter estimate coarse-to-fine motion with occlusion
layers. frame_midpoint synthesizes 2x and 3x intermediate images. There is
no CPU pixel processing or runtime DLL. Three modes scale the cost from
quality to Nintendo Switch-class performance, and every shader also has an
optional mixed-precision (FP16) build.

## Build

Requires Vulkan 1.2 headers, CMake 3.20+, glslangValidator and spirv-val.

    cmake -S . -B build
    cmake --build build
    ctest --test-dir build

The GPU tests run on any Vulkan 1.2 device, including a software rasterizer
such as lavapipe, and are skipped when none exists.

See [integration](INTEGRATION.md) for resources, modes, phases, timing and limitations.

[MIT License](LICENSE)
