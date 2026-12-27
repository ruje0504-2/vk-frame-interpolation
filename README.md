# vk-frame-interpolation

GPU frame interpolation for Vulkan: a C11 header (vkfi.h) and ten GLSL
fragment shaders. Coarse-to-fine motion estimation with occlusion layers
feeds a small convolutional network that decides, for every pixel, which
motion layer is visible, which real frame shows it and how much detail to
restore. It builds 2x (30 to 60) and 3x (20 to 60) intermediate images.
There is no CPU pixel processing, runtime DLL or proprietary model. Three
modes scale the cost from quality to Nintendo Switch-class performance, and
every shader also has an optional mixed-precision (FP16) build.

| stage | shader | resolution |
|-------|--------|------------|
| luma pyramid | frame_pyramid | 1/2 .. 1/32 |
| motion | frame_search, frame_refine, frame_propagate, frame_objects, frame_filter, frame_flow | 1/32 .. 1/4 |
| network | frame_context, frame_network | 1/4 |
| synthesis | frame_midpoint | full |

## Build

Requires Vulkan 1.2 headers, CMake 3.20+, glslangValidator and spirv-val.

    cmake -S . -B build
    cmake --build build
    ctest --test-dir build

The GPU tests run on any Vulkan 1.2 device, including a software rasterizer
such as lavapipe, and are skipped when none exists.

See [integration](INTEGRATION.md) for resources, modes, phases, timing, cost
and limitations.

## Network weights

The network has 2184 parameters. tools/train_cnn.c trains it from random
numbers on procedural scenes with exact motion, so nothing in it comes from
another interpolator. On 96 held-out procedural scenes in mode 1, the network
averaged 2.69 steps of error on changed pixels and 31.35 dB PSNR overall.
The fixed rules scored 4.64 steps and 28.21 dB on the same motion vectors.
You can train from scratch or continue on your own recordings.

    cc -O3 -march=native -fopenmp tools/train_cnn.c -o train_cnn -lm
    ./train_cnn                                      # from scratch
    ./train_cnn --from tools/weights.txt --steps 6000 --rate 5e-4 \
                --clip play.rgb:1280x720             # continue on 60 fps footage

[Training](INTEGRATION.md#training) describes both, the weight format and
the measured effect.

[MIT License](LICENSE)
