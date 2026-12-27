# Integration

Include vkfi.h and zero a VkfiState per output stream. Use a single ordered
graphics queue and Vulkan 1.2 (the SPIR-V targets it). Everything below is
recorded outside a render pass, and every resource stays alive until the
last submission that uses it completes. test_gpu.c is a complete example.

## Resources

vkfi_create builds the whole set in one device-local allocation:

    VkfiCreateInfo info={.physical=gpu,.device=device,.extent=size,
        .format=swapchain_format,.final_layout=VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .mode=1,.shaders={.vertex=...,.pyramid=...,.search=...,.refine=...,
            .propagate=...,.objects=...,.filter=...,.flow=...,.context=...,
            .network=...,.midpoint=...}};
    VkfiResources resources;
    VkResult result=vkfi_create(&info,&resources); /* vkfi_destroy when done */

* `format` is the output format, a UNORM or SRGB colour format. The two
  history images use it, so copies stay byte exact. SRGB formats work in
  linear light. The network was trained on encoded values, so prefer the
  UNORM format of the same images. Both dimensions must be positive and at
  least one must be 31 or larger for five luma levels.
* `final_layout` is PRESENT_SRC_KHR, TRANSFER_SRC_OPTIMAL or
  COLOR_ATTACHMENT_OPTIMAL. Every output image is left in it.
* The shader modules come from the SPIR-V that CMakeLists.txt builds from
  frame_NAME.frag, one per stage and all ten required, plus a vertex stage
  that draws a full-screen triangle from three vertices without inputs
  (test_fullscreen.vert is a sample). Modules can be destroyed after
  vkfi_create returns.
* The `_mixed` builds (`-DVKFI_MIXED_PRECISION=1`) need the Vulkan
  `shaderFloat16` feature enabled on the device. Each stage can use either
  build. Coordinates and vector arithmetic stay in FP32. Mixed shaders use
  FP16 for most sampled values, matching costs, the network and blending.
  The object search accumulates low-contrast dot products and computes
  normalizers in FP32.
* Optionally set `preferred_fragments` to a second VkfiShaders. Each
  non-null fragment module is tried first with the default vertex shader.
  Missing or failed overrides use the matching default stage. Bit VKFI_x of
  `resources.preferred_mask` reports a successful override of stage x. The
  first five bits are unchanged (pyramid, search, refine, filter, midpoint),
  followed by propagate, objects, flow, context and network.
* Output images need colour attachment and transfer source and destination
  usage. Make one framebuffer per output image with `resources.pass`.

The recorder only borrows these handles. A mode or size change needs a new
set. Callers that manage their own memory can build the same objects. The
fields of VkfiResources and vkfi_create are the reference for usage, layouts
and descriptor contents.

| image | format | size at 1280x720 | per |
|-------|--------|------------------|-----|
| history[2] | output format | 1280x720 | real frame |
| half[2] | R16_SFLOAT | 640x360 | real frame |
| luma[2] | R16G16B16A16_SFLOAT, 4 mips | 320x180 .. 40x22 | real frame |
| coarsest | R16G16B16A16_SFLOAT | 40x22 | pair, scratch |
| rough, coarse, found | R16G16B16A16_SFLOAT | 80x45 | pair, scratch |
| fine | R16G16B16A16_SFLOAT | motion grid | pair, scratch |
| motion[2] | R16G16B16A16_SFLOAT | motion grid | pair, kept for the next one |
| field | R16G16B16A16_SFLOAT | 320x180 | pair, scratch |
| state[2] | R16G16B16A16_SFLOAT | 320x180 | image, scratch |

At 1280x720 in modes 0 and 1 that is 7.0 MiB of history, 2.0 MiB of
pyramids and 1.7 MiB of vectors and network state, 10.8 MiB together (mode 2:
10.6 MiB, release 184bfa9: 8.6 MiB), before the driver's alignment.

A texel of `luma` holds a 2x2 quad: the box-filtered luma at its own
position and one level texel to the right, below and both. One bilinear
read therefore returns four luma samples, which is what makes the matching
cheap. Motion fields store full frame-to-frame displacements in output
pixels. `fine` holds a vector, the share of the local contrast it explains
(plus 1 when it comes from an object match) and how sure the picture is as a
whole, which is the same in every texel. `motion` and `field` hold a
background and a foreground vector (equal away from motion edges).

## Modes

| mode | motion grid | tile | residual blocks | grid at 1280x720 |
|------|-------------|------|-----------------|------------------|
| 0 quality | 1/8 | 8 px | 2 | 160x90 |
| 1 balanced | 1/8 | 8 px | 1 | 160x90 |
| 2 performance | 1/16 | 16 px | 1 | 80x45 |

vkfi_grid_for_mode(size, mode) returns the grid, vkfi_grid is mode 0 and
vkfi_blocks(mode) the number of residual blocks. The search range, the
pyramid, the sampling and the full-resolution synthesis are the same in
every mode.

## Passes

Every real frame: one copy into the history slot and five pyramid passes.
When the frame pairs with the previous one, seven motion passes follow, and
then three or four passes per intermediate image:

| pass | target at 1280x720 | work per fragment |
|------|--------------------|-------------------|
| pyramid, first level | 640x360 | 4 reads of the frame |
| pyramid, four packed levels | 320x180 .. 40x22 | 9 reads each |
| search | 40x22 | up to 72 candidates and 5 for the half steps, 8 packed reads each |
| refine | 80x45 | 24 candidates and up to 9 steps, 8 packed reads each, 31 fetches |
| propagate, 1/16 | 80x45 | up to 10 candidates, 16 reads each, 18 fetches |
| objects | 80x45 | 1 fetch, and about 2,900 packed reads for a tile that searches |
| propagate, motion grid | 160x90 (mode 2: 80x45) | up to 5 candidates (mode 2: 2), an object, two least-squares steps, 16 to 32 reads each, up to 20 colour reads, 63 to 66 fetches |
| filter | 160x90 (mode 2: 80x45) | up to 43 fetches |
| flow | 320x180 | 4 fetches |
| context, per image | 320x180 | 10 packed reads, 7 of vectors |
| network, per image and block | 320x180 | 9 fetches |
| midpoint, per image | 1280x720 | 2 fetches where nothing changed, otherwise 6 to 16 reads |

Historical estimates before the filter reused nine samples, in millions of
texture reads at 1280x720. The bounds are counted from the shader
loops, for release 184bfa9 as well. The typical figures are the mean of 24
procedural scenes in motion:

| work | modes 0, 1 | mode 2 | 184bfa9 mode 0 / 1 / 2 |
|------|------------|--------|------------------------|
| pyramid, per real frame | 1.6 | 1.6 | 1.2 |
| search | 0.5 | 0.5 | 5.1 |
| 1/16 field | 1.7 | 1.7 | 1.3 / 0.7 / 0.7 |
| motion grid | 4.0 | 0.8 | 16.3 / 9.1 / 2.3 |
| filter, flow | 1.0 | 0.4 | 0.5 / 0.5 / 0.1 |
| small objects, typical (worst scene) | 0.3 (2.5) | 0.3 (2.5) | - |
| motion, bound without objects | 7.2 | 3.5 | 23.2 / 15.4 / 8.2 |
| motion, typical | 6.1 | 3.3 | |
| network, per image | 2.0 in mode 0, 1.5 in mode 1 | 1.5 | - |
| synthesis, per image, typical | 8.4 | 9.0 | 5.5 to 11 |

The search range, the sampling and the size of every field are not smaller
than before. The savings come from packed luma (four samples per read), from
least-squares steps instead of trying neighbours, from skipping vectors that
were tried already, and from a 1/32 search that visits every second
displacement and then all neighbours of the best. In a mode 1 comparison
before the packed-edge and state-storage changes, the mean error was 2.79
for all 169 displacements and 2.77 for the smaller search.

A tile searches for a small object only where its vector fails next to
scenery that fits: 3% of the 1/16 field on average, 25% in the worst scene.

A 3x interval adds one more network run and synthesis (vkfi_second), and
every interval ends with one restore copy. Internal passes use render passes
that start in UNDEFINED and end in SHADER_READ_ONLY with external
dependencies, so no barriers are recorded between them.

## Push constants and bindings

vkfi_pass pushes one fragment block of VKFI_PUSH_BYTES (32) for every pass.

| offset | type | content |
|--------|------|---------|
| 0 | vec2 | size of the target in texels |
| 8 | vec2 | output size in pixels |
| 16 | float | context, network, midpoint: phase of the image, otherwise 0 |
| 20 | float | mode |
| 24 | float | pyramid: 1 for the RGB source. network: residual block 0 or 1. midpoint: 1 for sRGB |
| 28 | float | propagate: 1 for the motion grid, 0 for the 1/16 field |

One set layout of VKFI_BINDINGS (6) combined image samplers, linear filter,
nearest mip and edge clamp, serves all passes:

| pass | 0, 1 (older, newer) | 2, 3 (older, newer) | 4 | 5 |
|------|---------------------|---------------------|---|---|
| pyramid | 1: history, half or the level above | | | |
| search | luma | | | motion of the last interval |
| refine | luma | | coarsest | motion of the last interval |
| propagate, 1/16 | half | history | rough | any valid image |
| objects | luma | | coarse | |
| propagate, motion grid | half | history | coarse | found |
| filter | | | fine | coarse |
| flow | | | motion | |
| context | luma | | field | fine |
| network | | | state | |
| midpoint | | history | field | state |

Every read is a textureLod with level 0 or an explicit level, or a
texelFetch. No pass depends on derivatives.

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

1. **Search (1/32).** For each texel, displacements within +-6 texels
   (+-192 output pixels per axis) are matched on 4x4 texel blocks: a grid of
   every second texel and zero, then all eight neighbours of the best one and
   half steps, together with both vectors of the previous interval. The older
   picture is read at -D/2 and the newer at +D/2, so matching is centred on
   the intermediate time. Costs are zero-mean (fades, flashes and exposure
   changes cost little) and normalised by block contrast, so dark and bright
   scenes score alike.
2. **Refine (1/16).** The nine coarser vectors around, the previous
   interval's two, zero and twelve places spread over the picture compete.
   The winner descends through the 1/16, 1/8 and 1/4 levels. On each level
   its step comes from a least-squares fit of the block's own gradients,
   repeated up to twice while the cost falls, instead of from trying
   neighbours.
3. **Propagate (1/16, then the motion grid).** Every place tries the
   vectors around it and the dominant motion on eight spread taps of the
   1/2 level and keeps the best. This restores motion edges that blocks
   straddle. On the motion grid one more least-squares step on the 1/2 level
   gives sub-pixel precision, and the rounded vector replaces it when the full
   colours match at least as well, so whole-pixel motion stays sharp.
4. **Objects (1/16).** A small object that moves farther than its own size
   leaves no trace in the coarse levels. A tile whose vector fits badly, next
   to scenery that fits well, takes the 4x4 samples of the 1/4 level that the
   scenery explains worst, weighs each by how badly it does, and looks for them
   in the older picture: every place within +-88x48 pixels around the
   scenery's motion. The three best places are refined to half a sample and
   compared over 8x8 samples. The winner has to beat the others clearly, and
   the scenery must not explain the place it came from: an object has left
   it, a similar piece of scenery has not. The vector is offered to the tiles
   where the object is halfway through the interval. At a cut, when most of
   the picture fits nothing, no tile searches.
5. **Filter.** Confident vectors of the neighbours and of two rings, whose
   radius follows the local motion spread, are sorted into the tile's own
   motion and up to three others. The tile's own motion is followed along the
   slope of the 1/16 field, so zoom and rotation count as one motion. A tile
   that no neighbour supports gets zero motion, and at the picture border a
   dominant motion agreed by the field is borrowed. The best supported
   different motion becomes the second layer. Of the two, the vector closer
   to the dominant motion is stored as the background.
6. **Flow (1/4).** Layers of the four nearest tiles are matched up by vector,
   not by slot, and blended where they agree, so vectors change smoothly
   across tiles and jump at motion edges.

Vectors are kept for the next pair (temporal candidates), so sustained pans
beyond the search window keep being tracked. An unpaired capture clears them.

## Network

A small convolutional network, trained from random numbers on procedural
scenes (see Training), replaces the hand-written occlusion rules. It cannot
invent colours: every output pixel is a mix of up to four warped samples and
the nearer real frame, plus bounded interpolation detail.

| layer | shader | shape | parameters |
|-------|--------|-------|------------|
| encode | frame_context | 1x1, 36 features to 16, leaky ReLU | 592 |
| reduce | frame_context | 1x1, 16 to a state of 4 | 68 |
| block 1 | frame_network | 3x3, 4 to 16, leaky ReLU, 1x1 to 4, added to the state | 660 |
| block 2 | frame_network | the same with dilation 2, mode 0 only | 660 |
| join | frame_midpoint | 1x1, 16 features of the pixel and the state to 8, leaky ReLU | 168 |
| decide | frame_midpoint | 1x1, those 8 to 4 decisions | 36 |

2184 parameters in all. The leaky ReLU has a slope of 0.1 below zero. The
first four layers run at 1/4 resolution, the state is read bilinearly, and the
last two are a perceptron per output pixel, which runs only where a place has
two motions.

* **Features at 1/4 resolution** compare 2x2 luma samples of the older and the
  newer picture along the vectors: whether each layer's two samples agree,
  whether the foreground's motion explains a background sample (then the
  foreground hides it) or the background's motion a foreground sample (then
  there is no object), contrast, still difference, distance and direction
  between the layers, the picture border, the phase, how well the tile
  matched, which layer it and four tiles around it support and how sure the
  picture is as a whole.
* **Features of the pixel** are the same comparisons on its own colours.
* **Decisions** are the share of the foreground, a lean of each layer towards
  one real frame, and the share of the nearer real frame. The third state
  channel scales the detail, and the fourth is the share of the nearer real
  frame where there is one motion whose samples disagree. All are clamped.

Multiply-adds per output pixel:

| mode | encoder | blocks | perceptron, only where it runs | at most | typical |
|------|---------|--------|--------------------------------|---------|---------|
| 0 | 40 | 80 | 192 | 312 | 165 |
| 1 | 40 | 40 | 192 | 272 | 125 |
| 2 | 40 | 40 | 192 | 272 | 150 |

In the scenes counted above 23% of the pixels have two motions (36% in mode
2, whose tiles are larger). The others are unchanged or have one.

The shader weights are literals. All ten stages avoid local arrays, dynamic
vector indexing and shared buffers in both precision variants. Native register
allocation and spills still depend on the target compiler.

The maximum finite binary16 magnitude is 65,504. The smallest positive
normal is 2^-14 and the smallest positive subnormal is 2^-24. In the object
search the 1.05 centre bonus can admit a patch whose total contrast is below
0.16. The wider patch has no fixed lower bound on nonzero energy. Both
normalizations use FP32 dot products and guard zero energy. Filtering,
accumulation and flushing of subnormals can still differ by device. A finite
weight file alone gives no bound on all intermediate activations.

## Phases and occlusion

For phase f, frame_midpoint reads the older frame at p - f*v and the newer
one at p + (1-f)*v for the background and the foreground vector.

* Pixels whose largest channel difference between the real frames is at most
  two 8-bit steps are the newer frame, byte for byte, in both precisions
  (still areas, overlays, dithering). On sRGB targets this comparison uses
  encoded values.
* Where a place has one motion, its two samples are mixed by f. This is most
  of a picture. If they disagree, the network says how far to fall back to
  the nearer real frame (at phase 1/2 the newer), because nothing matches
  there or the scene was cut.
* Where a place has two, the network decides per pixel: the share of each
  layer, for each layer how far to lean towards one real frame because the
  other one hides the surface, and the fallback. Without a lean both frames
  count by phase, a full lean is one frame alone.
* A sample outside the picture never counts while its partner is inside, so
  the strip that a pan uncovers comes from the frame that shows it.
* Reading between pixels blurs. The detail that a Catmull-Rom kernel keeps
  is added back from the sample that counts most, scaled by the network.
  Both paths skip this read when the largest axis coefficient after gain
  and layer weighting is at most 0.002. The final fallback blend attenuates
  detail once.
* Alpha is the newer frame's.

## Training

The C11 trainer in tools/train_cnn.c uses POSIX file operations for export
and optionally OpenMP for parallelism. It makes its own data, runs the real motion passes on it
(tools/motion.h repeats the shaders step by step, and test-gpu compares the
two), trains with hand-written gradients and exports the weights.

    cc -O3 -march=native -fopenmp tools/train_cnn.c -o train_cnn -lm
    ./train_cnn

or `cmake -S . -B build -DVKFI_TRAINER=ON` and `build/train-cnn`, both run
in the repository. On Apple silicon with Homebrew's libomp:

    clang -O3 -Xpreprocessor -fopenmp tools/train_cnn.c -o train_cnn \
        -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp

Without the OpenMP options it runs on one core. Use the default IEEE
floating-point semantics for finite checks and reproducible coordinates.

    ./train_cnn --check-grad
    ./train_cnn --from tools/weights.txt --steps 0

The first command checks all 2,184 parameters on a small deterministic
fixture with both residual blocks. The forward pass rounds the context and
each residual output to RGBA16F. Backpropagation treats storage as an
identity. To check that derivative, the central differences hold each
rounding error fixed at its unperturbed value. The second command evaluates
the supplied weights without writing any files.

The pairs are stacks of up to seven layers with exact motion: a background
under pans of 0.6 to 130 pixels, zoom, roll, shear or perspective, up to four
objects (most 20 to 64 pixels wide, a third of those move by about their own
size or more), overlays, exposure ramps, soft shadows, grain, dark and hazy
palettes, anti-aliased or point sampled. The 36 textures are facades,
broadband surfaces, stripes and fences, bricks, foliage, paving, smooth
shading, panels and grain. One pair in ten is a cut or a turn beyond the
search range. Nothing is shared with test_gpu.c.

The loss divides the summed per-pixel Charbonnier error by the number of
changed pixels in the batch. Still pixels contribute neither loss nor
gradient. The target phase is 1/3, 1/2 or 2/3. Occlusion pixels receive
three times the weight in the numerator.
Adam uses 32 crops of 128x128 pixels per step, a peak rate of 3e-3 and
weight decay of 1e-4. A linear warm-up leads into a cosine decay to exactly
zero at the final step. A one-step run uses the peak rate. The same build,
options and seed give the same weights, whatever the number of threads.

The following results use the supplied weights and 96 held-out procedural
scenes per mode. Training excludes all 12 held-out textures (mazes, weaves
and shards). Each baseline uses the same motion vectors. The evaluation ran
on arm64 macOS with Clang 23.1.5, `-O3 -mcpu=native -fopenmp`, four threads
and `--from tools/weights.txt --steps 0`.

| mode | | error | PSNR | hidden | objects | zoom, roll | gradient | stuck | cuts |
|------|-|-------|------|--------|---------|------------|----------|-------|------|
| 0 | network | 2.702 | 31.37 dB | 8.031 | 5.171 | 2.890 | 93.9% | 0.61% | 0.367 |
| 0 | 184bfa9 rules | 4.637 | 28.21 dB | 10.940 | 9.408 | 4.627 | 92.1% | 3.62% | 4.451 |
| 1 | network | 2.687 | 31.35 dB | 8.051 | 5.129 | 2.891 | 94.0% | 0.61% | 0.667 |
| 1 | 184bfa9 rules | 4.637 | 28.21 dB | 10.940 | 9.408 | 4.627 | 92.1% | 3.62% | 4.451 |
| 2 | network | 2.781 | 31.27 dB | 7.765 | 5.876 | 3.116 | 93.4% | 0.80% | 0.585 |
| 2 | 184bfa9 rules | 5.065 | 27.65 dB | 10.785 | 11.346 | 5.539 | 94.0% | 4.32% | 4.177 |

Errors are means over the changed pixels in 8-bit steps, PSNR is over the whole
picture. "Hidden" are pixels whose surface one real frame does not show,
"stuck" is the share of moving pixels left at the newer frame.

### Recorded footage

The weights are a starting point for your own material. Record 60 fps
gameplay without frame generation, convert it to raw RGB with sides that are
multiples of 4, and continue from the shipped weights with a lower rate:

    ffmpeg -i play.mp4 -vf scale=1280:720 -pix_fmt rgb24 -f rawvideo play.rgb
    ./train_cnn --from tools/weights.txt --steps 6000 --rate 5e-4 \
                --clip play.rgb:1280x720

Every second frame pairs up for 30 to 60 fps (phase 1/2) and every third for
20 to 60 fps (phases 1/3 and 2/3), and the frames between are the answers.
`--clip` can be repeated. A sequential scan indexes both strides separately
on each side of the 90% split. The filter uses mean absolute RGB differences
in 8-bit codes. It rejects adjacent means below 0.2 or above 55, a sixfold
jump within a window, near-returns to earlier frames, and endpoints with no
channel change above two codes. These scene-cut tests are heuristics.
A missing or invalid preceding interval disables the history seed. A clip
with no valid training windows fails before training.

Held-out tables count distinct windows and targets separately for 30→60
and 20→60. Each selected 20→60 window contributes both intermediate frames.
Short tails are never repeated. All modes evaluate the same deterministic
selection. A zero count indicates no valid held windows for that cadence.
When `--from` is given the tables include that frozen network and the
184bfa9 rules on the same inputs.

A quarter of the pairs stay procedural (`--procedural`
sets the share) so that rare motions are not forgotten. Use footage without
HUD, or crop it, unless the game composites its HUD after interpolation. A
pair of 1280x720 takes 21 MB, so the default pool needs about 6.5 GB. A
smaller `--pool` or `scale=640:360` needs less.

| option | default | meaning |
|--------|---------|---------|
| --from FILE | random numbers | weights to start from |
| --to FILE | tools/weights.txt | where the weights go, `-` for nowhere |
| --shaders DIR | . | folder of the three shaders to update, `-` for none |
| --steps N | 12000 | training steps of 32 crops of 128x128 pixels, 0 only measures |
| --export | off | explicitly write the selected outputs even at zero steps |
| --check-grad | off | run the finite-difference test and exit without writing |
| --rate R | 3e-3 | peak learning rate |
| --clip FILE:WxH | none | raw RGB24 footage at 60 fps, 100 frames or more |
| --procedural P | 1, 0.25 with clips | share of procedural pairs |
| --pool N, --fresh N | 384, 1 | pairs kept in memory, new ones per step |
| --seed N | 1 | another run |
| --evaluate N | 96 | procedural pairs per table and maximum distinct windows per clip and cadence, 0 disables evaluation |

### Weight format

tools/weights.txt lists every layer: a name, its outputs, inputs, taps and
dilation, then the weights as decimal values of binary16 numbers. The same
numbers are written into the shaders between `BEGIN WEIGHTS` and `END WEIGHTS`
as constants in multiply-add chains. Loading rejects wrong layer shapes,
nonfinite values, magnitudes above 65,504 and trailing data.

Positive steps export by default. At zero steps even explicit destinations
stay untouched unless `--export` is present. To export a file from another
trainer, run `./train_cnn --from my.txt --steps 0 --export`. Use `--to -` to
skip the weights file or `--shaders -` to skip the shader sources.

All selected files are staged in sibling `.tmp` files before publication.
The trainer verifies the serialized weights, checks shader markers and
keeps hard-link backups for rollback on errors. Each rename is atomic.
A power loss between renames can interrupt the set. Avoid concurrent
exports and check for leftover `.bak` or `.tmp` files after an interruption.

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

The delay belongs between images that the display really shows. A present
call returns before the GPU has finished the image, so a fixed deadline
counted from the call can expire before the intermediate image is visible;
the real frame then lands in the same refresh and replaces it. If the platform
reports the time an image was shown, count from that. Otherwise count from
the end of its GPU work.

## Limits

* The coarse search window is +-192 output pixels of frame-to-frame motion
  per axis, plus the refinement steps. Faster motion is tracked once it has
  been seen, through the previous interval's vectors. A first pair beyond
  the window, an unannounced cut and unrelated pictures show the real
  frames instead.
* Small objects are followed up to 88x48 pixels per interval relative to the
  scenery. Flat ones without any detail, and ones that repeat like a pattern,
  can be missed and then fade over instead of moving.
* Each tile carries two motion layers. Three or more overlapping motions,
  transparency, particles and reflections that move against their surface
  fall back towards the real frames.
* Pixels that are identical in both real frames pass through unchanged, which
  keeps overlays exact. A thin line that moves across a flat area, or a small
  object that jumps over a perfectly still background by more than its size,
  leaves such pixels in between and is not drawn there. Composite HUDs after
  interpolation rather than relying on the exact copy.
* Strongly periodic patterns can still pick a wrong period: in small areas
  next to other detail, and everywhere if a picture holds nothing else.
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
* the striped host chart, isolated border outliers and adjacent support;
* zoom and roll, with a check for seams at tile borders;
* objects of 24 to 48 pixels that move up to twice their size over a panning
  background, body and surroundings;
* an exposure ramp during a pan;
* pans by an odd number of pixels, where every sample falls between pixels:
  gradient kept against a bilinear warp with exact vectors, and overshoot.

The FP32 run compares stages with shared inputs and also runs an independent
CPU chain with nonzero history at all three phases. It checks state readback,
alpha, all pixels and changed pixels separately. Search and refinement have
test-only FP32 interpolation controls compiled from the same shader sources.
Comparing the controls with native filtering on identical RGBA16F inputs
isolates sampler differences. The mixed run builds every image a second time
with the FP32 shaders and compares the two. Both runs exercise fractional
flow with partial fallback for single and layered motion.
A second drift check uses an sRGB output in mode 0 or the selected mode.

It also reports how many moving pixels are left showing the newer frame.
Set VKFI_TEST_DEBUG=motion (or flow, fine, found, coarse, rough, coarsest) to
print error maps and vector fields, and VKFI_TEST_MODE to run one mode.

## Backends and license

The recorder uses Vulkan command types. An application with a compatible
command translation layer can route those operations to another GPU API.
The application supplies the backend and shader conversion tools. This
repository contains no platform SDK, game assets or runtime binaries.

Released under the [MIT License](LICENSE), including the network weights, which
come from tools/train_cnn.c alone.
