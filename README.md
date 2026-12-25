# vk-frame-interpolation

A C11 command recorder and two GPU fragment shaders for 2× presentation.
The first pass estimates symmetric half-motion on an 8×8 tile grid. The
second samples both endpoints, attenuates unreliable matches and preserves
stationary pixels. All pixel processing runs on the GPU. The recorder has
no worker threads, memory allocation, readback, presentation or pacing loop.

## Build and test

Use Vulkan headers, glslangValidator, spirv-val and CMake 3.20 or newer.
Set VULKAN_HEADERS to the directory containing vulkan/ if needed.

    cmake -S . -B build
    cmake --build build
    ctest --test-dir build

The standalone test covers history state. The build validates both shaders.
The host application supplies device-specific resources and tests GPU pixels.

## Integration

Include vkfi.h and zero a VkfiState per output stream. Use a single ordered
graphics queue. Create the following resources once and keep them alive
until the last submission completes.

* Two full-resolution, single-sample linear UNORM color images with sampled
  and transfer source/destination usage. Use matching formats for history,
  output and motion.
* One RGBA8 UNORM motion image sized by vkfi_grid (round up each
  dimension to the next whole tile) with color attachment
  and sampled usage. Bind all images with linear filtering and edge clamp.
* Two immutable descriptor sets. Set i binds history[i XOR 1], history[i]
  and motion at combined image sampler bindings 0, 1 and 2 of set 0.
* Two full-screen triangle pipelines, no vertex inputs, no blending, one
  color attachment with store enabled. Use a full-output viewport for
  frame_midpoint and a motion-sized viewport for frame_motion. Both use a
  compatible render pass with initial and final COLOR_ATTACHMENT_OPTIMAL.
* Output images with color attachment and both transfer usages. Supply a
  framebuffer matching each output. Use PRESENT_SRC_KHR or TRANSFER_SRC_OPTIMAL
  for final_layout.

Call vkfi_capture after rendering the real frame in final_layout. Pass a
monotonic microsecond timestamp and increment epoch on a discontinuity.
If it returns false, present the original. If true, present the midpoint,
acquire a released image, record vkfi_restore into it, then present the real
frame. Finish both steps before recording the next pair. Use the final
submission fence for recycling command storage. Call vkfi_reset on cuts.

The search covers up to 30 pixels of endpoint displacement per axis.
Fast motion, occlusion, changing overlays and repetitive patterns can
produce errors. Frame generation adds presentation latency. It does not
increase simulation frequency or change the display refresh rate.

## Backends and license

The recorder uses Vulkan command types. An application with a compatible
command translation layer can route those operations to another GPU API.
The application supplies the backend and shader conversion tools. This
repository contains no platform SDK, game assets or runtime binaries.

Released under the [MIT License](LICENSE).
