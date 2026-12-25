# Integration

Include vkfi.h and zero a VkfiState per output stream. Use a single ordered
graphics queue. Create the following resources once and keep them alive
until the last submission completes. test_gpu.c builds the same set.

* Two full-resolution, single-sample linear UNORM color images with sampled
  and transfer source/destination usage (the history). Use matching formats
  for history, output and motion.
* One RGBA8 UNORM motion image sized by vkfi_grid_for_mode, with color
  attachment and sampled usage. Bind all images with linear filtering and
  edge clamp.
* Two immutable descriptor sets. Set i binds history[i XOR 1], history[i]
  and motion at combined image sampler bindings 0, 1 and 2 of set 0.
* One pipeline layout with that set layout and a single fragment-stage
  push-constant range of VKFI_PUSH_BYTES (16) bytes at offset 0.
* Two full-screen triangle pipelines, no vertex inputs, no blending, one
  color attachment with store enabled. Use a full-output viewport for
  frame_midpoint and a motion-sized viewport for frame_motion. Both use a
  compatible render pass with initial and final COLOR_ATTACHMENT_OPTIMAL.
  The vertex stage is yours. test_fullscreen.vert is a sample.
  Compile frame_motion.frag and frame_midpoint.frag with
  `-DVKFI_MIXED_PRECISION=1` for the optional mixed variants. These require
  enabled Vulkan `shaderFloat16`. Keep the default shaders for devices without
  this feature. Each stage can fall back independently. Coordinates, vector
  decoding, candidate ranking and motion confidence use FP32. Sampled colours,
  local costs and per-pixel blending use FP16. Resource layouts are unchanged.
  Benchmark each grid density separately.
* Output images with color attachment and both transfer usages. Supply a
  framebuffer matching each output. final_layout is PRESENT_SRC_KHR,
  TRANSFER_SRC_OPTIMAL or COLOR_ATTACHMENT_OPTIMAL.

Fill VkfiResources with these handles, the output extent and the motion
grid. All of it is borrowed and never modified by the recorder.

## Modes

vkfi_grid_for_mode(size, mode) sets the motion density. The interpolation
pass always runs at full output resolution.

| mode | tile | grid at 1280x720 | performance flag | match cost |
|------|------|------------------|------------------|------------|
| 0 | 8 px | 160x90 | false | 5 taps per candidate |
| 1 | about 10.7 px | 120x68 | false | 5 taps per candidate |
| 2 | 16 px | 80x45 | true | 3 taps per candidate |

Each grid dimension is rounded up, so a partial last row or column still
gets a tile. vkfi_grid is mode 0. Set VkfiResources.performance for mode 2.
A mode change needs a new motion image, framebuffer and estimate pipeline.

## Push constants

vkfi_draw pushes one block for both shaders. Nothing else is pushed.

| offset | type | content |
|--------|------|---------|
| 0 | vec2 | motion grid width and height in tiles |
| 8 | float | phase of the image being built, 0 for the motion pass |
| 12 | float | 1.0 selects the 3-tap match cost, otherwise 0.0 |

## Per frame

1. Render the real frame into an output image and leave it in final_layout.
   Composite overlays that must stay sharp (HUD, text) afterwards.
2. Call vkfi_capture_rate(state, resources, cmd, output, framebuffer, epoch,
   now_us, cap, hz) outside a render pass. It copies the frame into the
   older history image and returns how many intermediate images this
   interval gets.
3. On 0 the output still holds the real frame. Present it.
4. On 1 the output now holds the image for phase 1/2. Present it, acquire
   a released image, record vkfi_restore into it and present that. The
   restore is a byte copy of the saved real frame.
5. On 2 the output holds phase 1/3. Present it, acquire, record
   vkfi_second (phase 2/3, same motion field) and present, acquire again,
   record vkfi_restore and present.

Every image is presented once, in time order, and the real frame is always
the last one of its interval. Draw overlays again on each acquired image
after vkfi_second or vkfi_restore. Finish all steps of an interval before
recording the next capture. Only the last submission of an interval should
carry the fence that recycles command storage. vkfi_capture is the fixed
2x shorthand for cap 0 and hz 0.

## Phases

The motion pass searches each tile symmetrically about the halfway time.
It tests the centre and up to 24 offsets. Steps of 8 and 4 pixels search
eight directions, while steps of 2 and 1 refine along the axes. The motion
image stores half displacement v in pixels and confidence c in B. RG stores
`(128 + (2 + 6*c) * v) / 255` so low-confidence neighbours have less influence
during bilinear filtering. **Update both shaders together** when moving from
the fixed-scale encoding. For phase f the
interpolation pass reads the older frame at p - 2fv and the newer at
p + 2(1-f)v and mixes them by f. Pixels that did not change stay byte
exact. A largest channel difference of up to two 8-bit steps counts as
unchanged in both precisions. If the two reads disagree, confidence is low
or a read leaves the picture, the midpoint uses both original RGB samples
for small changes.
The older sample's weight falls from 0.5 to zero as the largest channel
difference rises from 0.07 to 0.25. High-contrast edges keep the newer
sample. Other phases keep the nearer endpoint for unreliable matches.

## Timing

Pass a monotonic microsecond timestamp taken once per real frame, and an
epoch that you increment on any discontinuity (mode switch, menu, loading).
A changed epoch, a non-increasing time, a gap above 100 ms or vkfi_reset
(camera cut) gives 0 for that frame, without later catch-up.

cap is the real frame limit (0 for none) and hz the wanted presentation
rate, both per second. While the measured period stays within 10% of the
cap the count is the exact ratio, for example 30 to 60 gives 1 and 20 to
60 gives 2 on every frame. Otherwise a running average of the period sets
a fractional credit, so 24 real frames under a 30 cap still fill 60 with a
mix of 1 and 2. Never more than 2. hz 0 always gives 1.

Only ask for a rate that is a whole multiple the display can show, and
present each image in its own refresh. A FIFO queue does this by itself.
Elsewhere sleep for vkfi_present_delay(last_present_us, now_us, hz) before
every present of the stream, including the first image after the previous
real frame. When the real rate already fills the display, bypass the
module and present normally.

## Limits

The search covers up to 30 pixels of endpoint displacement per axis.
Faster motion, changing overlays and repetitive patterns are shown from a
real frame instead. Just ahead of a moving object the background it is
about to cover can show the object early. Frame generation adds
presentation latency. It does not increase simulation frequency or change
the display refresh rate.

## Tests

test-history checks grids, pairing, cadence and present spacing on the
CPU. test-gpu needs a Vulkan loader and any device, a software rasterizer
included, and is reported as skipped without one. It renders panning,
out-of-range, occlusion, overlay, still, cut and striped chart scenes in
all three modes and compares every image with the known intermediate picture.

## Backends and license

The recorder uses Vulkan command types. An application with a compatible
command translation layer can route those operations to another GPU API.
The application supplies the backend and shader conversion tools. This
repository contains no platform SDK, game assets or runtime binaries.

Released under the [MIT License](LICENSE).
