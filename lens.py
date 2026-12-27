"""Knob directions: ConceptDesk's lens u inside FLUX.2 klein's text encoder (Qwen3-4B).

d = unit(u_w - mean over 2000 reference words of u),  u = tied embedding row x final-norm gain. No fit, no backprop.
Strengths are in units of the median state norm at the push block, measured on NORM_WORDS.
"""
import numpy as np
import torch

NORM_WORDS = ['lighthouse', 'bicycle', 'piano', 'teapot', 'windmill', 'violin', 'castle', 'house', 'car', 'tree',
              'bridge', 'boat', 'chair', 'church']


def plain(x):
    return f'a {x}'


def ref_words(tok, n=2000):
    ids, seen = [], set()
    for i in range(len(tok)):
        s = tok.decode([i])
        if s.startswith(' ') and 3 <= len(s) - 1 <= 12 and s[1:].isascii() and s[1:].isalpha() and s[1:].islower() \
                and s not in seen:
            seen.add(s)
            ids.append(i)
            if len(ids) >= n:
                break
    return ids


class Knobs:
    def __init__(self, br):
        self.br = br
        enc = br.encoder
        E = enc.model.embed_tokens.weight
        g = enc.model.norm.weight.float().cpu()
        self.U = lambda ids: E.detach()[torch.tensor(ids, device=E.device)].float().cpu() * g.detach()[None]
        self.ref = self.U(ref_words(br.tok)).mean(0)
        self.med = {}

    def direction(self, spec):
        ds = []
        for w in spec.split(','):
            ids = self.br.tok.encode(' ' + w, add_special_tokens=False)
            if len(ids) != 1:
                print(f'  note: {w!r} is {len(ids)} tokens, using the first')
            d = self.U(ids[:1])[0] - self.ref
            ds.append(d / d.norm())
        d = torch.stack(ds).mean(0)
        return (d / d.norm()).numpy()

    @torch.no_grad()
    def run(self, ids, mask, block, vec):
        """Encoder forward with vec added after `block` at every position; returns the three read streams."""
        br = self.br
        V = None if vec is None else torch.as_tensor(vec, dtype=br.dtype, device=br.device)

        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h + V
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        hk = br.layers[block].register_forward_hook(fn, prepend=True) if V is not None else None
        br.swap.use(br.encoder)
        try:
            out = br.encoder(input_ids=ids.to(br.device), attention_mask=mask.to(br.device), output_hidden_states=True,
                             use_cache=False)
        finally:
            if hk is not None:
                hk.remove()
        return out.hidden_states

    def median_norm(self, block):
        if block not in self.med:
            ns = []
            for x in NORM_WORDS:
                enc, s, e = self.br.tokens(plain(x))
                hs = self.run(enc['input_ids'][:, :e], torch.ones_like(enc['input_ids'][:, :e]), block, None)
                ns.append(hs[block + 1][0, 1:e].float().norm(dim=-1).cpu())   # slot 0 (attention sink) left out
            self.med[block] = float(torch.cat(ns).median())
        return self.med[block]

    def words(self, phrase, block, vec):
        enc, s, e = self.br.tokens(phrase)
        ids = enc['input_ids'][:, :e]
        hs = self.run(ids, torch.ones_like(ids), block, vec)
        return torch.cat([hs[k][0, :e] for k in self.br.reads], -1).float().cpu()

    def tail(self, block, vec):
        enc, es, _ = self.br.tokens('', pad=True)
        hs = self.run(enc['input_ids'], enc['attention_mask'], block, vec)
        return torch.cat([hs[k][0, es:] for k in self.br.reads], -1).float().cpu()


