"""PaintBySlidingConcepts2: slide concepts in four slots, and turn word knobs that act on the whole scene.

    python paint2.py           # opens http://127.0.0.1:7860

Type any prompt. Each knob is a word (or "word,word" averaged, or "pos|neg" contrast) and a strength. The knobs are
ConceptDesk's lens-u directions of Qwen3-4B, the encoder FLUX reads: d = unit(u_w - mean_ref u), u = tied embedding
row x final-norm gain. No fit. The summed push  sum_i s_i * median|h_b| * d_i  is added after encoder block b at every
word slot, and with "all slots" also at every sealed slot after the prompt. Reader toggles choose which of FLUX's
three read streams (after blocks 8, 17, 26) take the pushed state; the others keep the clean one.

Pilot (VisualPathAtlas runs/knobs_pilot_*): useful strengths are concept-specific, mostly 0.5-2; above ~2 the object is often lost.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bridge  # noqa: E402
from lens import Knobs  # noqa: E402

N_KNOBS = 6
WBLOCK = 8                                         # slot states are written after this block (FLUX's first read)
SLOT_CARRIER = 'a photograph of the'
PLACEHOLDER = 'thing'
SLOTS = [('light', 'golden', 'stormy'), ('character', 'ancient', 'futuristic'), ('place', 'coastal', 'volcanic'),
         ('thing', 'lighthouse', 'cathedral')]
DEFAULTS = [('ancient', 0.0), ('snow,snowy', 0.0), ('underwater', 0.0), ('night', 0.0), ('golden', 0.0),
            ('abandoned', 0.0)]


def load_resident(keep=28):
    """FLUX and the encoder both resident on a 12 GB card: the encoder in NF4, cut to the blocks FLUX reads.
    keep=28 blocks so hidden_states[27] (FLUX's last read, block 26's output) is still un-normed."""
    from diffusers import Flux2KleinPipeline
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
    enc = AutoModelForCausalLM.from_pretrained(bridge.MODEL_ID, subfolder='text_encoder', quantization_config=q,
                                               device_map={'': 0}, dtype=torch.bfloat16, use_kernels=False)
    enc.model.layers = enc.model.layers[:keep]
    enc.config.num_hidden_layers = keep
    torch.cuda.empty_cache()
    pipe = Flux2KleinPipeline.from_pretrained(bridge.MODEL_ID, text_encoder=enc, torch_dtype=torch.bfloat16)
    pipe.transformer.to('cuda')                     # resident: the Swapper's moves become no-ops
    br = bridge.Bridge(pipe, 'cuda')
    br.reads = (9, 18, 27)
    br.read_blocks = (8, 17, 26)
    return br


class Synth:
    def __init__(self, swap=False):
        bridge.CARRIER = ''                         # free prompts: no "a photograph of" prefix
        self.br = bridge.load() if swap else load_resident()
        self.K = Knobs(self.br)
        self.dirs, self.clean, self.tails, self.clean_img, self.cstates = {}, {}, {}, {}, {}
        self.H = self.br.hidden
        # LooseQualia5's carrier: one placeholder token per slot, overwritten after block 8 with concept states
        self.slot_phrase = SLOT_CARRIER + ' ' + ' '.join([PLACEHOLDER] * len(SLOTS))
        assert len(self.br.tok.encode(' ' + PLACEHOLDER, add_special_tokens=False)) == 1
        _, _, e = self.br.tokens(self.slot_phrase)
        self.slot_pos = list(range(e - len(SLOTS), e))

    def direction(self, spec):
        spec = spec.strip()
        if spec not in self.dirs:
            if '|' in spec:
                a, b = spec.split('|', 1)
                d = self.K.direction(a) - self.K.direction(b)
                self.dirs[spec] = d / max(np.linalg.norm(d), 1e-9)
            else:
                self.dirs[spec] = self.K.direction(spec)
        return self.dirs[spec]

    def tokens_note(self, spec):
        bad = [w for w in spec.replace('|', ',').split(',') if w.strip() and
               len(self.br.tok.encode(' ' + w.strip(), add_special_tokens=False)) != 1]
        return f"{', '.join(bad)} split into several tokens (first one used)" if bad else ''

    def mix(self, clean, pushed, readers):
        out = clean.clone()
        for k in readers:
            out[:, k * self.H:(k + 1) * self.H] = pushed[:, k * self.H:(k + 1) * self.H]
        return out

    # ------------------------------------------------------------------ encoder passes with pushes and slot writes
    @torch.no_grad()
    def forward(self, phrase, block=None, vec=None, writes=()):
        """Encoder on `phrase`; `vec` added after `block` at every position; `writes` [(pos, state)] replace those
        positions after block WBLOCK (8: the output FLUX reads first, as LooseQualia5). Returns hidden_states, e."""
        br = self.br
        enc, s, e = br.tokens(phrase)
        ids = enc['input_ids'][:, :e].to(br.device)
        hooks = []
        if vec is not None:
            V = torch.as_tensor(vec, dtype=br.dtype, device=br.device)

            def add(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h + V
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            hooks.append(br.layers[block].register_forward_hook(add, prepend=True))
        if writes:
            W = [(p, torch.as_tensor(v, dtype=br.dtype, device=br.device)) for p, v in writes]

            def write(mod, inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                for p, v in W:
                    h[0, p] = v
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            hooks.append(br.layers[WBLOCK].register_forward_hook(write, prepend=True))   # runs before the push
        try:
            out = br.encoder(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                             use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return out.hidden_states, e

    def reads(self, hs, e):
        return torch.cat([hs[k][0, :e] for k in self.br.reads], -1).float().cpu()

    def concept(self, word, block, vec, vkey):
        """A concept's slot state: block-8 output at its last token in "a photograph of the <word>". When the push
        sits before block 8, the concept is read under the same push, so the operation reaches the slots too."""
        pushed = vec is not None and block < WBLOCK
        key = (word, vkey if pushed else None)
        if key not in self.cstates:
            if len(self.cstates) > 256:
                self.cstates.clear()
            hs, e = self.forward(f'{SLOT_CARRIER} {word}', block if pushed else None, vec if pushed else None)
            self.cstates[key] = hs[WBLOCK + 1][0, e - 1].float()
        return self.cstates[key]

    def slot_writes(self, slots, block, vec, vkey):
        out = []
        for i, (wa, wb, t) in enumerate(slots):
            wa, wb, t = (wa or '').strip(), (wb or '').strip(), float(t or 0)
            if not wa and not wb:
                continue
            if not wa or (wb and t >= 1):
                st = self.concept(wb, block, vec, vkey)
            elif not wb or t <= 0:
                st = self.concept(wa, block, vec, vkey)
            else:
                st = (1 - t) * self.concept(wa, block, vec, vkey) + t * self.concept(wb, block, vec, vkey)
            out.append((self.slot_pos[i], st))
        return out

    # ------------------------------------------------------------------ one picture
    @torch.no_grad()
    def paint(self, prompt, block, arm, readers, seed, size, steps, compare, mode, ref, use_ref, *rest):
        br, K = self.br, self.K
        knobs, slots = rest[:2 * N_KNOBS], rest[2 * N_KNOBS:]
        slots = [tuple(slots[i:i + 3]) for i in range(0, len(slots), 3)]
        block = int(block)
        med = K.median_norm(block)
        vec, used, notes = np.zeros(self.H, np.float32), [], []
        for spec, s in zip(knobs[0::2], knobs[1::2]):
            if spec and spec.strip() and abs(float(s)) > 1e-6:
                vec += float(s) * med * self.direction(spec)
                used.append(f'{spec.strip()} {float(s):+.2f}')
                n = self.tokens_note(spec)
                if n:
                    notes.append(n)
        vkey = (block, tuple(np.round(vec, 4)[:8]), round(float(np.linalg.norm(vec)), 4))
        readers = [int(r) for r in readers]
        on = bool(used and readers)
        if mode == 'slots':
            phrase = self.slot_phrase
            cw_key = ('slots', tuple(slots))
            clean_writes = self.slot_writes(slots, block, None, None)
            scene = ' / '.join(f'{a}' + (f'>{b} {float(t):.2f}' if (b or '').strip() and float(t) > 0 else '')
                               for a, b, t in slots if (a or '').strip() or (b or '').strip())
        else:
            phrase, cw_key, clean_writes, scene = prompt, ('prompt', prompt), [], prompt
        if cw_key not in self.clean:
            if len(self.clean) > 64:
                self.clean.clear()
            self.clean[cw_key] = self.reads(*self.forward(phrase, writes=clean_writes))
        cw, ct = self.clean[cw_key], br.empty_tail()
        if on:
            writes = self.slot_writes(slots, block, vec, vkey) if mode == 'slots' else []
            pw = self.mix(cw, self.reads(*self.forward(phrase, block, vec, writes)), readers)
            if arm == 'all slots':
                if vkey not in self.tails:
                    if len(self.tails) > 16:
                        self.tails.clear()
                    self.tails[vkey] = K.tail(block, vec)
                pt = self.mix(ct, self.tails[vkey], readers)
            else:
                pt = ct
        else:
            pw, pt = cw, ct

        ref = ref.convert('RGB') if (use_ref and ref is not None) else None   # FLUX.2's reference image (TinyBoss)

        def run(w, t):
            emb = torch.cat([w, t[:br.max_len - w.shape[0]]], 0).to(br.device, br.dtype)
            br.swap.use(br.pipe.transformer)
            return br.pipe(image=ref, prompt_embeds=emb[None], num_inference_steps=int(steps), guidance_scale=1.0,
                           height=int(size), width=int(size),
                           generator=torch.Generator(device=br.device).manual_seed(int(seed))).images[0]
        img = run(pw, pt)
        ck = (cw_key, int(seed), int(size), int(steps), None if ref is None else hash(ref.tobytes()))
        if compare and ck not in self.clean_img:
            if len(self.clean_img) > 32:
                self.clean_img.clear()
            self.clean_img[ck] = run(cw, ct)
        info = (f"{mode}: {scene}" + (' (anchored to the reference image)' if ref is not None else '') + "\nblock {block} (median |h| {med:.1f}), {arm}, readers "
                f"{[br.read_blocks[r] for r in readers]}; push |v| {np.linalg.norm(vec):.1f} = "
                f"{np.linalg.norm(vec) / med:.2f} x median" + (f"; knobs: {', '.join(used)}" if used else '; no knobs')
                + (f"\nnote: {'; '.join(notes)}" if notes else ''))
        return (self.clean_img.get(ck) if compare else None), img, info

    def grid(self, words, strengths, keep, *args):
        """Negatives atlas: each word alone (or on top of the current knobs) at each strength, same scene and seed.
        Yields the gallery as it fills, row by row."""
        base, knobs = list(args[:11]), list(args[11:11 + 2 * N_KNOBS])
        rest = args[11 + 2 * N_KNOBS:]
        base[7] = False                                  # no separate clean picture per cell
        ws = [w.strip() for w in words.replace('\n', ';').split(';') if w.strip()]
        ss = [float(x) for x in strengths.split(',') if x.strip()]
        cells = []
        for w in ws:
            for st in ss:
                k = list(knobs) if keep else [x for _ in range(N_KNOBS) for x in ('', 0.0)]
                k[-2:] = [w, st]                         # the grid word takes the last knob
                _, img, _ = self.paint(*base, *k, *rest)
                cells.append((img, f'{w} {st:+g}'))
                yield cells


def ui(sy):
    import gradio as gr
    with gr.Blocks(title='Paint by sliding concepts 2') as app:
        gr.Markdown('## Paint by sliding concepts 2\n'
                    'Each knob pushes a word\'s direction into the encoder\'s residual stream; no word in the prompt '
                    'changes. Strengths are in units of the median state norm at the chosen block.')
        with gr.Row():
            with gr.Column(scale=1):
                mode = gr.Radio(['prompt', 'slots'], value='slots', label='Scene from',
                                info='slots: LooseQualia5\'s four concept slots, each sliding between two concepts')
                prompt = gr.Textbox('a lighthouse beside the sea', label='Prompt', visible=False)
                slot_in = []
                with gr.Group(visible=True) as slot_box:
                    for role, wa, wb in SLOTS:
                        with gr.Row():
                            slot_in.append(gr.Textbox(wa, label=role, scale=2, min_width=80))
                            slot_in.append(gr.Textbox(wb, label='to', scale=2, min_width=80))
                            slot_in.append(gr.Slider(0, 1, value=0, step=0.05, label='slide', scale=3))
                gr.Markdown('**Knobs** (pushed into every slot)')
                knobs = []
                for w, s in DEFAULTS[:N_KNOBS]:
                    with gr.Row():
                        knobs.append(gr.Textbox(w, show_label=False, scale=2, min_width=90))
                        knobs.append(gr.Slider(-3, 3, value=s, step=0.05, show_label=False, scale=5))
                block = gr.Slider(0, sy.br.read_blocks[-1], value=7, step=1, label='Encoder depth (push after block)')
                arm = gr.Radio(['all slots', 'word slots'], value='all slots', label='Where')
                readers = gr.CheckboxGroup([(f'reader {b}', i) for i, b in enumerate(sy.br.read_blocks)],
                                           value=[0, 1, 2], label='FLUX readers that see the push')
                with gr.Row():
                    seed = gr.Number(11, label='Seed', precision=0)
                    size = gr.Dropdown([384, 512, 768], value=512, label='Size')
                    steps = gr.Slider(2, 8, value=4, step=1, label='Steps')
                compare = gr.Checkbox(True, label='Show the clean picture too')
                with gr.Accordion('Reference image (keeps identity and layout, as in TinyBoss)', open=False):
                    use_ref = gr.Checkbox(False, label='Anchor to the reference image')
                    ref = gr.Image(label='reference: upload one, or use the current picture', type='pil',
                                   sources=['upload', 'clipboard'], height=220)
                    freeze = gr.Button('Use the current picture as reference')
                go = gr.Button('Paint', variant='primary')
            with gr.Column(scale=2):
                with gr.Row():
                    clean = gr.Image(label='clean', type='pil')
                    out = gr.Image(label='with knobs', type='pil')
                info = gr.Textbox(label='', lines=2, interactive=False)
                with gr.Accordion('Negatives atlas: one word per row, pushed both ways', open=True):
                    gwords = gr.Textbox('ancient; modern; night; time', label='Words (separate with ; or new lines; '
                                        'word,word and pos|neg work too)')
                    with gr.Row():
                        gstr = gr.Textbox('-2, -1, 0, 1, 2', label='Strengths')
                        gkeep = gr.Checkbox(False, label='on top of my knobs (else the word alone)')
                    ggo = gr.Button('Paint the atlas')
                    gal = gr.Gallery(label='rows: words, columns: strengths', columns=5, height='auto',
                                     object_fit='contain')
        inputs = [prompt, block, arm, readers, seed, size, steps, compare, mode, ref, use_ref] + knobs + slot_in
        outs = [clean, out, info]
        go.click(sy.paint, inputs, outs)
        for c in knobs[1::2] + [block] + slot_in[2::3]:
            c.release(sy.paint, inputs, outs)
        freeze.click(lambda im: (im, True), out, [ref, use_ref])
        for c in [arm, readers, compare, seed, use_ref]:
            c.change(sy.paint, inputs, outs)
        for c in [prompt] + knobs[0::2] + slot_in[0::3] + slot_in[1::3]:
            c.submit(sy.paint, inputs, outs)
        gstr.change(lambda t: gr.update(columns=max(1, len([x for x in t.split(',') if x.strip()]))), gstr, gal)
        ggo.click(sy.grid, [gwords, gstr, gkeep] + inputs, gal)
        mode.change(lambda m: (gr.update(visible=m == 'slots'), gr.update(visible=m == 'prompt')), mode,
                    [slot_box, prompt]).then(sy.paint, inputs, outs)
    return app


if __name__ == '__main__':
    sy = Synth(swap='--swap' in sys.argv)          # --swap: bf16 encoder, models take turns on the card (slow)
    ui(sy).queue(default_concurrency_limit=1).launch(server_name='127.0.0.1', server_port=7860, inbrowser=False)
