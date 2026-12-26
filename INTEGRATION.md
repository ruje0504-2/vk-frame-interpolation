# Integration

Include vkfi.h and zero a VkfiState per output stream. Use a single ordered
graphics queue and Vulkan 1.2 (the SPIR-V targets it). Everything below is
recorded outside a render pass, and every resource stays alive until the
last submission that uses it completes. test_gpu.c is a complete example.

## Resources

vkfi_create builds the whole set in one device-local allocation:

    VkfiCreateInfo info={.physical=gpu,.device=device,.extent=size,
        .format=swapchain_format,.final_layout=VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .mode=1,.shaders={vertex,pyramid,search,refine,filter,midpoint}};
    VkfiResources resources;
    VkResult result=vkfi_create(&info,&resources); /* vkfi_destroy when done */

* `format` is the output format, a UNORM or SRGB colour format. The two
  history images use it, so copies stay byte exact. Both dimensions must
  be positive and at least one must be 31 or larger for five luma levels.
* `final_layout` is PRESENT_SRC_KHR, TRANSFER_SRC_OPTIMAL or
  COLOR_ATTACHMENT_OPTIMAL. Every output image is left in it.
* The shader modules come from the SPIR-V that CMakeLists.txt builds:
  frame_pyramid, frame_search, frame_refine, frame_filter and
  frame_midpoint, plus a vertex stage that draws a full-screen triangle from
  three vertices without inputs (test_fullscreen.vert is a sample). Modules
  can be destroyed after vkfi_create returns.
* The `_mixed` builds (`-DVKFI_MIXED_PRECISION=1`) need the Vulkan
  `shaderFloat16` feature enabled on the device. Each stage can use either
  build. Coordinates and vector arithmetic stay in FP32. Mixed shaders
  use FP16 for sampled values, local scores and per-pixel blending.
* Optionally set `preferred_fragments` to a second VkfiShaders. Each
  non-null fragment module is tried first with the default vertex shader.
  Missing or failed overrides use the matching default stage. Bits 0 to 4
  of `resources.preferred_mask` report successful overrides in the order
  pyramid, search, refine, filter, midpoint.
* Output images need colour attachment and transfer source and destination
  usage. Make one framebuffer per output image with `resources.pass`.

The recorder only borrows these handles. A mode or size change needs a new
set. Callers that manage their own memory can build the same objects. The
fields of VkfiResources and vkfi_create are the reference for usage, layouts
and descriptor contents.

| image | format | size at 1280x720 | per |
|-------|--------|------------------|-----|
| history[2] | output format | 1280x720 | real frame |
| luma[2] | R16_SFLOAT, 5 mips | 640x360 .. 40x22 | real frame |
| coarsest | R16G16B16A16_SFLOAT | 40x22 | pair, scratch |
| coarse | R16G16B16A16_SFLOAT | 80x45 | pair, scratch |
| fine | R16G16B16A16_SFLOAT | motion grid | pair, scratch |
| motion[2] | R16G16B16A16_SFLOAT | motion grid | pair, kept for the next one |

At 1280x720 in modes 0 and 1 that is about 7.0 MiB of history, 1.2 MiB of
pyramids and 0.4 MiB of vector fields.

Motion fields store full frame-to-frame displacements in output pixels. The
search, coarse and fine fields hold a vector, its distinctness and the
residual cost. The motion field holds a background and a foreground vector
per tile (equal away from motion edges).

## Modes

| mode | motion grid | tile | match taps | grid at 1280x720 |
|------|-------------|------|------------|------------------|
| 0 quality | 1/8 | 8 px | 3x3 | 160x90 |
| 1 balanced | 1/8 | 8 px | 5 (centre and diagonals) | 160x90 |
| 2 performance | 1/16 | 16 px | 5 (centre and diagonals) | 80x45 |

vkfi_grid_for_mode(size, mode) returns the grid; vkfi_grid is mode 0. The
pyramid, the coarse search and the full-resolution synthesis are the same in
every mode.

## Passes

Every real frame: one copy into the history slot and five pyramid passes,
each a 4x4 box from four bilinear taps of the previous level. The first
level converts RGB to luma (0.25, 0.5, 0.25). When the frame pairs with the
previous one, four motion passes and one synthesis follow:

| pass | target at 1280x720 | work per fragment |
|------|--------------------|-------------------|
| pyramid x5 | 640x360 .. 40x22 | 4 bilinear taps |
| search | 40x22 | 180 candidates x 32 bilinear taps |
| refine | 80x45 | up to 20 candidates and cross steps on 1/16 |
| refine | motion grid | up to 38 luma costs on 1/8, 1/4, 1/2, then about 25 colour costs |
| filter | motion grid | 35 texel fetches |
| midpoint | 1280x720 | 6 to 12 fetches |

Upper-bound texture fetches at 1280x720, counted from the shader loops (not
measured on hardware):

| | mode 0 | mode 1 | mode 2 |
|-|--------|--------|--------|
| pyramid | 1.2 M | 1.2 M | 1.2 M |
| search | 5.1 M | 5.1 M | 5.1 M |
| refine 1/16 | 1.3 M | 0.7 M | 0.7 M |
| refine grid | 16.3 M | 9.1 M | 2.3 M |
| filter | 0.5 M | 0.5 M | 0.1 M |
| midpoint, per image | 5.5 to 11 M | the same | the same |

The search and the 1/16 field read textures of a few kilobytes, which stay
in cache. DRAM traffic comes mostly from the full-resolution reads: the
first pyramid level and every synthesized image read both histories (about
7.4 MB at 720p) and write one image. A 3x interval adds one more synthesis
(vkfi_second). Every interval ends with one restore copy. Internal passes
use render passes that start in UNDEFINED and end in SHADER_READ_ONLY with
external dependencies, so no barriers are recorded between them.

## Push constants and bindings

vkfi_pass pushes one fragment block of VKFI_PUSH_BYTES (32) for every pass.

| offset | type | content |
|--------|------|---------|
| 0 | vec2 | size of the target in texels |
| 8 | vec2 | output size in pixels |
| 16 | float | phase of the synthesized image, otherwise 0 |
| 20 | float | mode |
| 24 | float | pyramid: 1 for the RGB source. refine: coarsest level used. midpoint: 1 for sRGB |
| 28 | float | refine: finest level used, 0 adds the full-resolution stage |

One set layout of VKFI_BINDINGS (6) combined image samplers, linear filter
and edge clamp, serves all passes. Bindings 0 and 1 are the older and newer luma pyramids
(binding 1 is the source of a pyramid level), 2 and 3 the older and newer
histories, 4 the coarser or input vector field and 5 the previous
interval's motion field or, in the filter pass, the 1/16 field.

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

## Motion estimation

1. **Search (1/32).** For each texel, every whole-texel displacement within
   +-6 texels (+-192 output pixels per axis), four axial half-texel
   shifts and both vectors of the
   previous interval are matched on 4x4 texel blocks. The older picture is
   read at -D/2 and the newer at +D/2, so matching is centred on the
   intermediate time. Costs are zero-mean (fades, flashes and exposure
   changes cost nothing) and normalised by block contrast, so dark and
   bright scenes score alike. A parabola adds sub-texel precision.
2. **Refine (1/16, then the motion grid).** The coarser vectors of the
   position and its eight neighbours, the previous interval's two vectors
   and zero compete. Each candidate's cost grows with its distance from the
   median of the nine coarser vectors, so repeating patterns do not pull
   single places onto a wrong period. The winner descends level by level
   with a cross search in steps of one texel of displacement and a
   parabolic fit.
3. **Full-resolution snap (motion grid only).** A cross search on the RGB
   histories, then a whole-pixel descent from the rounded vector and from
   the best rounded candidate. Here the channel-specific part of the mean
   difference also counts, which tells a moving colour ramp from a fade.
   Confidence is the mean distinctness (how much the cost rises one texel
   away) on the first and last pyramid level, or the distinctness of a
   near-exact whole-pixel colour match.
4. **Filter.** A confidence-weighted 3x3 vector median. Tiles that no
   neighbour supports normally get zero motion. Out-of-bounds addresses
   do not count as additional support. A strip between two supported
   motions keeps both. If seven of nine distributed tiles confidently
   agree on the exact same nonzero translation, that translation can
   fill holes and serve as an additional candidate on periodic detail. At the picture border a dominant motion agreed
   by the field is borrowed. Each tile also gets a second layer, the most
   different vector seen at least twice among its neighbours and a ring
   whose radius follows the local motion spread. Of the two, the vector
   closer to the dominant motion is stored as the background.

Vectors are kept for the next pair (temporal candidates), so sustained pans
beyond the search window keep being tracked. An unpaired capture clears them.

## Phases and occlusion

For phase f, frame_midpoint reads the older frame at p - f*v and the newer
one at p + (1-f)*v and mixes them by f.

* Pixels whose largest channel difference between the real frames is at most
  two 8-bit steps are the newer frame, byte for byte, in both precisions
  (still areas, overlays, dithering). On sRGB targets this comparison
  uses encoded values.
* The background vector is used when its two samples agree clearly better
  than the unwarped pair. Vectors are blended bilinearly between tiles only
  where they agree within half a pixel.
* Otherwise the foreground vector is tried. An exact match is used. Next come
  the occlusion claims: if the foreground vector explains the background's
  newer sample, the background is being covered and the older sample is
  shown alone, and the reverse where it is being uncovered. Then, for the
  tile's own foreground, a match that is only better than unwarped. A
  neighbouring tile's vector can serve as the foreground but must match
  almost exactly.
* A vector that carries one endpoint out of the picture uses the other one.
* Anything left blends towards the real frames as before. At phase 1/2,
  small changes mix both, while high-contrast edges keep the newer sample.
  Other phases keep the nearer frame.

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

* The coarse search window is +-192 output pixels of frame-to-frame motion
  per axis, plus the refinement steps. Faster motion is tracked once it has
  been seen, through the previous interval's vectors. A first pair beyond
  the window, an unannounced cut and unrelated pictures show the real
  frames instead.
* Each tile carries two motion layers. Three or more overlapping motions,
  transparency, particles and reflections that move against their surface
  fall back towards the real frames.
* A thin line moving across a perfectly flat area leaves pixels identical in
  both real frames, and those pass through unchanged. Composite HUDs after
  interpolation rather than relying on this.
* Strongly periodic patterns can still pick a wrong period in small areas.
* Frame generation adds presentation latency. It does not increase
  simulation frequency or change the display refresh rate.

## Tests

test-history checks grids, pairing, cadence and present spacing on the CPU.
test-gpu needs a Vulkan 1.2 loader and device, a software rasterizer
included, and is reported as skipped without one (the gpu-mixed run also
needs shaderFloat16). In all three modes it renders the following and compares
every image with the known intermediate picture:

* smooth pans of 1 to 150 pixels and diagonals up to 80x-60;
* sharp facades from 6 to 130 pixels, against an exact-vector warp;
* dark and hazy low-contrast pans;
* a sustained 140 pixel pan;
* dithering drift (byte-exact passthrough up to two steps);
* thirds at 20 to 60;
* out-of-range motion, an unannounced cut, a still image and an epoch cut;
* a card crossing a static background (body, trailing edge, leading edge,
  fixed overlay and distant background byte exact);
* a sprite chased by a panning camera;
* the striped host chart, isolated border outliers and adjacent support.

A second drift check uses an sRGB output in mode 0 or the selected mode.

It also reports how many moving pixels are left showing the newer frame.
Set VKFI_TEST_DEBUG=motion (or fine, coarse, coarsest) to print error maps
and vector fields, and VKFI_TEST_MODE to run one mode.

## Backends and license

The recorder uses Vulkan command types. An application with a compatible
command translation layer can route those operations to another GPU API.
The application supplies the backend and shader conversion tools. This
repository contains no platform SDK, game assets or runtime binaries.

Released under the [MIT License](LICENSE).
