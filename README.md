# Paint by sliding concepts 2

Four concept slots you slide by hand, and word knobs that act on the whole scene. FLUX.2 klein paints it, about
5 s a picture on a 12 GB card.

```
python -m pip install -r requirements.txt
python paint2.py          # http://127.0.0.1:7860
```

![lighthouse to cathedral, then the ancient knob](slots_test.jpg)

*Slots golden / ancient / coastal / lighthouse→cathedral at 0, 0.5, 1; then 0.5 with the knob "ancient" at 1.5.*

## Two kinds of control

**Slots: points.** As in [LooseQualia5](https://github.com/anttiluode/LooseQualia5) and
[PaintBySlidingConcepts](https://github.com/anttiluode/PaintBySlidingConcepts), the prompt is
"a photograph of the thing thing thing thing". After block 8 of FLUX's text encoder (Qwen3-4B) each `thing` is
overwritten with a concept's state, or a blend of two: light, character, place, thing. Each slot slides between
its two words.

**Knobs: operations.** A knob is a word (`word,word` averages, `pos|neg` contrasts). Its direction is
[ConceptDesk](https://github.com/anttiluode/ConceptDesk)'s lens u: the word's tied embedding row times the final-norm
gain, minus the mean over 2000 reference words. No fit, no backprop. The summed push
`sum_i s_i * median|h_b| * d_i` is added after encoder block b at **every** slot, including the sealed empty slots
after the prompt ("all slots"). No word changes. If b is before 8, the slot concepts are read under the same
push, so the operation reaches them too.

![pic](pic.png)

(Notice negative of ancient is more modern) 

Why every slot: [VisualPathAtlas](https://github.com/anttiluode/VisualPathAtlas) wrote operations into one noun's
slot, and FLUX ignored them, even the exact per-object change. Pushed into every slot, "ancient" paints:

![ancient 0 / 1 / 1.5 / 2](synth_ancient.jpg)

Other controls: encoder depth, which of FLUX's three readers (after blocks 8, 17, 26) see the push, seed, size,
steps, and a free-prompt mode instead of slots.

## What to expect

From the VisualPathAtlas pilot: useful strengths depend on the concept, mostly 0.5–2. Above ~2 the object is
usually lost. "ancient" works well; "underwater" and "snow" mostly change mood or wreck the scene.

## Memory

The encoder runs in 4-bit (NF4), cut to the 28 blocks FLUX reads, so it and FLUX stay on the card together
(about 11 GB). The 4-bit encoder shifts what FLUX reads slightly. `--swap` uses the bf16 encoder, with the two
models taking turns on the card; that needs more than 24 GB of RAM to be quick.

## Negatives atlas

The app's "Negatives atlas" panel paints one word per row at strengths −2…+2, on the current scene and seed.

Checked on a neutral scene (prompt "a lighthouse beside the sea", no slot says ancient, block 7, seed 11):

![negatives atlas](negatives_lighthouse.jpg)

- −ancient here does not make things modern: it shrinks and removes the lighthouse, and −modern does the same.
  So the "modern" in the picture above is most likely the ancient *slot* being cancelled, letting the model fall
  back to its default lighthouse, rather than an ancient↔modern axis.
- night works both ways round: +1 a lit lamp at dusk, +2 full night.
- −time gives a coherent change (a red-and-white lighthouse at sunset); most +2 pushes break the scene.

## Reference image (from TinyBoss)

FLUX.2 klein can take a reference image next to the prompt embeddings (`image=ref`), which
[TinyBoss](https://github.com/anttiluode/TinyBoss) uses to keep faces and rooms across shots. The panel
"Reference image" takes an upload, or the current picture ("Use the current picture as reference"); the clean
picture is painted with the same reference, so the comparison stays fair.

![anchor test](anchor_test.jpg)

*Row 1: free, ancient 0 / 1 / 1.5 / 2, night 1.5. Row 2: the same, anchored to row 1's clean picture. Row 3:
anchored to a TinyBoss frame ("a bearded man and two blonde women in a white kitchen"): knobs off, ancient 1,
ancient 2, night 1.5, underwater 1.5.*

- Anchored to an exact copy of the scene, the picture freezes: ancient does nothing up to 2; only night still acts
  (dusk light).
- Anchored to an outside picture, knobs still act: ancient 2 makes the room old and the man older and grey. Identity
  holds only loosely; with knobs off the man was dropped altogether.
- About 5 s a picture anchored; about 23 s with a large (1024x576) reference.
