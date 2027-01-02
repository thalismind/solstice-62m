# AnyControl: visibility of overlapping control maps

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

If an edge map describes the background and a rough colour map describes the foreground, can we just hide the covered pixels? **For the colours here, yes. For the edges, no.** A pixel can stay visible while its neighbour changes. That can put a line where the background alone had none.

In one overlap, hiding covered pixels removed 80 hidden claims but left **10 wrong edge values among 176 visible centres**. Checking the neighbours kept **158 of 176**, all correct. It withheld 18 values, including 8 that were already right. **It didn't repair a single edge.** And both rules assume the maps line up, which needs a separate check.

**No model was trained, and no sprites were drawn or tested.** This is an exact CPU comparison on two made-up rectangles. **The rules only work if two things are known beforehand: how the two maps line up, and which object owns each pixel.** Nothing here works those out from the maps. We test what a map can assert about the visible picture, not what information might help a model draw it.

Four sister pages ask how to combine controls once the maps are right: [Uni-ControlNet](../uni-controlnet-spatial) (one branch for both maps), [MIControlNet](../micontrolnet-balancing) (balancing features), [MaxFusion](../maxfusion-variance) (picking between features) and [MixDiffusion](../multicontrol-velocity) (mixing velocities). [Cocktail](../cocktail-spatial-guidance) checks where an edit to the attention of one spot can spread. [UniControl routing](../unicontrol-routing) checks what one network that is told both tasks can do when two maps conflict.

## What we took from AnyControl

Sun, Liu, Tang, Pei and Chen, [*AnyControl: Create Your Artwork with Versatile Control on Text-to-Image Generation*](https://arxiv.org/pdf/2406.18958v3), compare conditions from the same picture with conditions from different layers. In their “unaligned” examples they isolate a foreground object, use PowerPaint to fill in the background behind it, take one condition from each and **keep the original picture as the target** (§3.3, Fig. 4, Appendix B). The recovered background can describe things the foreground hides. That's different from shifting a map by a pixel.

| | AnyControl | This page |
|---|---|---|
| Who is in front? | not given to the model. Learned queries read all the maps, then exchange information with the text, which helps decide the overlap (§3.2, Eqs. 3–4) | known exactly, pixel by pixel |
| Covered parts of a map | stay in the input; training teaches the model to cope | removed by a fixed rule |
| Foreground map | in the [authors' code](https://github.com/open-mmlab/AnyControl), cut out of the **original** picture's map, with a margin around the object | made from that layer **alone** |
| Background map | made from the filled-in picture | made from that layer alone |

Our reading: a background map made from the filled-in picture can have the same kind of wrong edge next to the object as our covered layer. A foreground map cut from the finished picture shouldn't. In our scenes the layer in front has no wrong edges either.

**From the paper:** the split between two sources, with the original picture as the target. **Our own idea:** the three visibility rules, the neighbour check and the registration check. We didn't use their model or code. Our [code](anycontrol_visibility.py) instead starts with two known layers, their order and a common frame. We can check hidden colours exactly, which a flattened picture alone wouldn't let us do.

## How it works

Paint the two layers back to front. Record the final colour and which layer owns each pixel, or neither for clear space. Keep that picture fixed even if one or both controls are missing. Extract the following maps from each layer in isolation:

- **Rough:** RGB and a fill bit at the centre. Just flat colours, no smoothing.
- **Edge:** a line bit, a fill bit and a reserved zero. An opaque pixel is a line if any of its four neighbours (up, down, left, right) differs in RGBA. Outside the grid is clear. This is a toy rule, not the extractor in [Solstice](../../solstice_control.py).

| Rule | Which isolated values do we keep? |
|---|---|
| Overlay | Every supplied, known value on opaque support, even behind the other layer. |
| Centre (`center`) | Only those whose source owns the centre. |
| Stencil | As for centre, but withhold the whole edge value if any of the four neighbours belongs to the other layer. Rough still needs only the centre. |

At an edge centre the stencil keeps, every neighbour is either from the same layer or clear in both pictures. So none of the four comparisons changed. That's sufficient, not necessary: a neighbour can change and still leave the line bit on. An extractor that looks farther away needs a different check.

**Example, partial overlap.** At `(11,10)` on red layer A, the pixel to the right is also red. Blue layer B covers that neighbour at `(12,10)`. The line bit should now be 1, but the centre rule keeps A's 0. Changing only the hidden red pixel to yellow flips A's line bit without changing the target at all. The stencil withholds the value in both cases.

All 10 wrong values come about this way: nine in column 11, rows 9 to 17, beside B's left side, and one at `(12,18)`, just below its bottom left corner. The other 8 pixels that touch B already had a line, so covering a neighbour changed nothing. They are the 8 correct values the stencil gives up.

## Coverage and correctness

Five fixed arrangements, both assignments of the maps, three rules. Zero sampled subjects and no random seeds. We select the visible layer directly from the masks and order, then compute the reference line bit pixel by pixel on the finished picture. The pixels are not independent trials, so we report exact counts without confidence intervals. “Withheld” means a visible value the rule chose not to use, not a train/test split.

**Coverage** divides the number of visible centres kept by the number of visible opaque centres of that map's source, including places with no line. **Wrong** counts kept visible centres that disagree with the reference in any channel. A claim from a covered layer counts separately as hidden, even if it happens to match. Withheld centres are neither correct predictions nor errors.

| Partial overlap, B in front | Rule | Hidden edge / rough | Edge kept / visible | Wrong edge | Withheld edge | Rough kept / visible | Wrong rough |
|---|---|---:|---:|---:|---:|---:|---:|
| Edge A, rough B | Overlay | 80 / 0 | 176 / 176 | 10 | 0 | 120 / 120 | 0 |
| Edge A, rough B | Centre | 0 / 0 | 176 / 176 | 10 | 0 | 120 / 120 | 0 |
| Edge A, rough B | Stencil | 0 / 0 | 158 / 176 | 0 | 18 | 120 / 120 | 0 |
| Edge B, rough A | Overlay | 0 / 80 | 120 / 120 | 0 | 0 | 176 / 176 | 0 |
| Edge B, rough A | Centre | 0 / 0 | 120 / 120 | 0 | 0 | 176 / 176 | 0 |
| Edge B, rough A | Stencil | 0 / 0 | 103 / 120 | 0 | 17 | 176 / 176 | 0 |

**Swapping the maps shows the cost.** All 120 visible B edge values were already right. The stencil dropped 17 of them for no gain. For A, the centre rule supplied 166 correct values and 10 wrong ones; the stencil supplied 158 correct values and no wrong ones.

- **Gap:** all three rules kept all 256 A and 120 B centres without error.
- **B inside A:** hiding the overlap removed 120 double claims but left 40 wrong A edge values out of 136. The stencil kept 92, all correct.
- **Hole in B:** four A pixels came back into view. The centre rule left 11 wrong A edge values out of 180; the stencil kept 158, all correct.
- **Same overlap, A in front:** only 40 B pixels remained visible. The centre rule left 16 wrong B edge values. The stencil kept 22, all correct.
- **Both controls extracted from the composite:** every rule kept the full grid and matched the reference, including known transparency. Those edges already saw the final neighbours.

[All 30 layer comparisons](results.txt) list the scene, edge and rough sources, rule, centres claimed by both (`double`), hidden claims for each map, then visible, kept and wrong counts for edge (`E`) and rough (`R`).

## Why check registration separately?

Ownership says **whose pixel is visible here**, not **where the supplied value came from**. When we mirrored the layers and extracted both maps again, the packed result was the exact mirror of the original. A declared change of target, view or order failed the key check. But shifting just one map right by one pixel with its old tags passed `pack` even with the stencil rule. For example, A's left outline at `(4,10)` moved to `(5,10)`, well away from B. The stencil kept a line where the composite has none.

The separate `check_registration` compares every known sample with its registered source **before** masking, including covered pixels. It rejected the injected shifts of edge A and rough B, both with the known mask fixed and with it shifted too. This needs a trusted reference. Agreement on a uniform patch or a lack of known samples can't establish alignment. The check neither estimates a shift nor infers depth.

## Settings and replay

32×32, binary opacity, zero-based `(x,y)` with y down and ends excluded. A is red on `[4,20) × [8,24)` with a yellow mark on `[14,18) × [12,19)`. B is blue, 10×12, in front by default. Its top left is `(21,6)` for the gap, `(6,10)` for containment and `(12,6)` otherwise. The hole clears `[14,16) × [12,14)` in B. Reversing order uses the partial overlap without the hole.

`pack` returns one float32 `[11,32,32]` array in the [shared spatial conditioning](../uni-controlnet-spatial) layout. Edge uses channels 0–2, validity 3 and presence 4; rough uses 5–8, validity 9 and presence 10. A known zero is valid. Unknown or withheld values are zeroed but the map stays present. An omitted map clears its whole slot. Validity describes extracted values, not loss weights. We don't run the branch or feed these flags to a checkpoint.

From this folder alone, with Python and NumPy (tested on 3.14.3 and 2.5.5):

```sh
python compare_anycontrol_visibility.py
python -m unittest -v test_anycontrol_visibility
```

The [comparison](compare_anycontrol_visibility.py) constructs the scenes and prints the table. The [tests](test_anycontrol_visibility.py) compare it to the saved rows and check the pixel examples, coverage, all four map-presence combinations, invalid inputs, reflection and one-map shifts. No downloads or weights needed.
