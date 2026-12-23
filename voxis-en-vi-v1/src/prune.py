"""Initialise the ~150M student by pruning the 3B teacher (Minitron-style) instead of random init.

Importance from teacher activations, teacher-forced on original cache shards:
  residual channels (2048 -> 768): mean |x| of every RMSNorm output (norm1, norm2 of each layer, out_norm)
  attention heads: mean L2 of each head's slice of the out_proj input; kv groups (kv_repeat q heads
      sharing one k/v head) are kept or dropped whole, so q head j still reads kv head j // kv_repeat
  FFN neurons: mean |act(gate) * up|
  layers (28 -> 12): block importance 1 - cos(layer input, layer output), the most important kept in order
Depformer: the teacher's step-0 weights (the student shares one set), same rules, 1024 -> 512, 6 -> 4 layers.
Embeddings: target codebooks 1-8 and source 1-8; text rows are the student's id table (cache.py ids).
Parallel-heads student (--audio-heads parallel, docs §5b): no depformer to fill; its 8 heads keep their random init
(the teacher's depformer outputs live in another space than the temporal output).
Every target size is read from the student model, so student.config decides the shape.

  python prune.py W/release/twoway_grpo1400 --cache D/en-vi/en-vi-grounded-v2 --ids text_ids.json \
      --out out/student_pruned.pt                      # one T4, < 1 h
  python distill.py train --resume out/student_pruned.pt ...
  python prune.py check                                # CPU: slicing layout against a masked teacher
"""
import argparse
import math
import os
import random
import tempfile

import torch
import torch.nn.functional as F
from tqdm import tqdm

import student
from cache import shards as list_shards
from distill import N_TEXT, make_lut, pad, student_codes

N = student.N_CB


def top(score, k):
    return score.topk(k).indices.sort().values


def sample_codes(paths, n, seed=0, max_shards=16):
    """Draw n random utterances spread across shards (no length bias before sorting into batches)."""
    rng = random.Random(seed)
    paths = list(paths)
    if not paths:
        raise ValueError("no calibration shards found")
    pool = []
    while len(pool) < n:
        rng.shuffle(paths)
        k_shards = min(len(paths), max_shards, n - len(pool))
        per_shard = math.ceil((n - len(pool)) / k_shards)
        before = len(pool)
        for p in paths:
            s = [x["codes"] for x in torch.load(p, weights_only=True)["samples"]]
            if not s:
                continue
            pool.extend(rng.sample(s, min(len(s), per_shard, n - len(pool))))
            if len(pool) == n:
                break
        if len(pool) == before:
            raise ValueError("calibration shards contain no samples")
    rng.shuffle(pool)
    return pool


def length_batches(codes, batch):
    """Sort utterances longest-first into batches: minimal padding, fail-fast on peak length, less VRAM fragmentation."""
    s = sorted(codes, key=lambda c: c.shape[1], reverse=True)
    return [pad(s[i:i + batch]) for i in range(0, len(s), batch)]


def gating(layer):
    return layer.gating[0] if isinstance(layer.gating, torch.nn.ModuleList) else layer.gating


@torch.no_grad()
def measure(lm, codes_iter, n_batches):
    stats, hooks = {}, []

    def add(key, v):
        stats[key] = stats.get(key, 0) + v.detach().float().cpu()

    def on_norm(key):
        return lambda m, i, o: add(key, o.float().abs().flatten(0, -2).mean(0))

    def on_heads(key, heads):
        def f(m, i):
            x = i[0].float()
            add(key, x.reshape(*x.shape[:-1], heads, -1).norm(dim=-1).flatten(0, -2).mean(0))
        return f

    def on_ffn(key):  # moshi's gating kernel skips linear_out's forward, so recompute the hidden activation
        def f(m, i, o):
            h = F.linear(i[0], m.linear_in.weight).float()
            h = h.reshape(*h.shape[:-1], 2, -1)
            add(key, (m.activation(h[..., 0, :]) * h[..., 1, :]).abs().flatten(0, -2).mean(0))
        return f

    def on_block(key):
        return lambda m, i, o: add(key, (1 - F.cosine_similarity(i[0].float(), o.float(), dim=-1)).mean().reshape(1))

    for tag, tr in (("T", lm.transformer), ("D", lm.depformer)):
        for l, layer in enumerate(tr.layers):
            a = layer.self_attn
            hooks += [layer.norm1.register_forward_hook(on_norm(f"{tag}.ch")),
                      layer.norm2.register_forward_hook(on_norm(f"{tag}.ch")),
                      a.out_projs[0].register_forward_pre_hook(on_heads(f"{tag}.heads.{l}", a.num_heads)),
                      gating(layer).register_forward_hook(on_ffn(f"{tag}.ffn.{l}")),
                      layer.register_forward_hook(on_block(f"{tag}.bi.{l}"))]
    hooks.append(lm.out_norm.register_forward_hook(on_norm("T.ch")))
    dev = next(lm.parameters()).device
    try:
        for _ in tqdm(range(n_batches), desc="prune", mininterval=2.0):
            lm(next(codes_iter).to(dev), condition_tensors={})
    finally:
        for h in hooks:
            h.remove()
    return stats


def select(stats, t, s):
    """Index sets from importance stats; sizes from the teacher `t` and student `s` models."""
    sel = {}
    for tag, tt, ss in (("T", t.transformer, s.transformer), ("D", t.depformer, s.depformer)):
        if ss is None:  # parallel heads: no depformer
            continue
        ta, sa = tt.layers[0].self_attn, ss.layers[0].self_attn
        rep = ta.kv_repeat
        assert sa.kv_repeat == rep and ta.embed_dim // ta.num_heads == sa.embed_dim // sa.num_heads, \
            "student heads must keep the teacher's head_dim and kv_repeat"
        layers = top(torch.cat([stats[f"{tag}.bi.{l}"] for l in range(len(tt.layers))]), len(ss.layers)).tolist()
        hidden = gating(ss.layers[0]).linear_out.weight.shape[1]
        sel[tag] = dict(ch=top(stats[f"{tag}.ch"], sa.embed_dim), layers=layers,
                        kv={l: top(stats[f"{tag}.heads.{l}"].reshape(-1, rep).sum(-1), sa.num_heads // rep) for l in layers},
                        ffn={l: top(stats[f"{tag}.ffn.{l}"], hidden) for l in layers})
    return sel


def slice_layer(sd, src, dst, ch, kv, ffn, attn, out):
    """One transformer layer: teacher `src` prefix (its step-0 weights) -> student `dst` prefix."""
    H, rep = attn.num_heads, attn.kv_repeat
    hd = attn.embed_dim // H
    q = torch.cat([torch.arange(h * hd, (h + 1) * hd) for g in kv.tolist() for h in range(g * rep, (g + 1) * rep)])
    k = torch.cat([H * hd + g * hd + torch.arange(hd) for g in kv.tolist()])
    v = k + (H // rep) * hd
    out[f"{dst}.self_attn.in_projs.0.weight"] = sd[f"{src}.self_attn.in_projs.0.weight"][torch.cat([q, k, v])][:, ch]
    out[f"{dst}.self_attn.out_projs.0.weight"] = sd[f"{src}.self_attn.out_projs.0.weight"][ch][:, q]
    g = ".gating.0" if f"{src}.gating.0.linear_in.weight" in sd else ".gating"
    hid = sd[f"{src}{g}.linear_out.weight"].shape[1]
    out[f"{dst}{g}.linear_in.weight"] = sd[f"{src}{g}.linear_in.weight"][torch.cat([ffn, hid + ffn])][:, ch]
    out[f"{dst}{g}.linear_out.weight"] = sd[f"{src}{g}.linear_out.weight"][ch][:, ffn]
    for n in ("norm1", "norm2"):
        out[f"{dst}.{n}.alpha"] = sd[f"{src}.{n}.alpha"][..., ch]


def text_rows(w, table, other, initial):
    rows = [w[torch.tensor(table)]]
    if other:  # the bucket starts as the mean of everything outside the table
        mask = torch.ones(N_TEXT, dtype=torch.bool)
        mask[torch.tensor(table)] = False
        rows.append(w[:N_TEXT][mask].mean(0, keepdim=True))
    if initial:  # the initial-token row (id text_card)
        rows.append(w[N_TEXT:N_TEXT + 1])
    return torch.cat(rows)


@torch.no_grad()
def prune(t, s, sel, table, other):
    sd = {k: v.detach().float().cpu() for k, v in t.state_dict().items()}
    ch, out = sel["T"]["ch"], {}
    for i in range(N):  # target 1-8 -> 0-7, source 1-8 (teacher 16-23) -> 8-15
        out[f"emb.{i}.weight"] = sd[f"emb.{i}.weight"][:, ch]
        out[f"emb.{N + i}.weight"] = sd[f"emb.{16 + i}.weight"][:, ch]
    out["text_emb.weight"] = text_rows(sd["text_emb.weight"], table, other, True)[:, ch]
    out["text_linear.weight"] = text_rows(sd["text_linear.weight"], table, other, False)[:, ch]
    out["out_norm.alpha"] = sd["out_norm.alpha"][..., ch]
    if s.depformer is None:  # parallel heads keep their own init
        out.update({k: v for k, v in s.state_dict().items() if k.startswith("linears.")})
    else:
        dch = sel["D"]["ch"]
        for i in range(N):
            out[f"linears.{i}.weight"] = sd[f"linears.{i}.weight"][:, dch]
            out[f"depformer_norms.{i}.weight"] = sd[f"depformer_norms.{i}.weight"][dch]
            out[f"depformer_norms.{i}.bias"] = sd[f"depformer_norms.{i}.bias"][dch]
        for i in range(N - 1):
            out[f"depformer_emb.{i}.weight"] = sd[f"depformer_emb.{i}.weight"][:, dch]
        out["depformer_text_emb.weight"] = text_rows(sd["depformer_text_emb.weight"], table, other, True)[:, dch]
        out["depformer_in.0.weight"] = sd["depformer_in.0.weight"][dch][:, ch]
    for tag, prefix, tr in (("T", "transformer", t.transformer), ("D", "depformer", t.depformer)):
        if tag == "D" and s.depformer is None:
            continue
        c = sel[tag]
        for j, l in enumerate(c["layers"]):
            slice_layer(sd, f"{prefix}.layers.{l}", f"{prefix}.layers.{j}", c["ch"], c["kv"][l], c["ffn"][l],
                        tr.layers[l].self_attn, out)
    for k, v in s.state_dict().items():
        if k.startswith(("mixer_", "bridge_")) and k not in out:
            out[k] = v
    s.load_state_dict(out, strict=True)
    return s


def run(a):
    from teacher import load_teacher
    student.setup_cuda()
    amp_dtype = student.resolve_dtype(a.dtype, a.device)
    t = load_teacher(a.weights, a.device, dtype=amp_dtype).eval()
    table, V = student.text_table(a.ids, a.other)
    over = {k: v for k, v in dict(dim=a.dim, num_heads=a.num_heads, num_layers=a.num_layers,
                                  hidden_scale=a.hidden_scale).items() if v is not None}
    cfg = student.config(V, a.audio_heads, codebook_mixer=getattr(a, "codebook_mixer", False), **over)
    s = student.build(cfg)
    print(f"target student: {a.audio_heads} {sum(p.numel() for p in s.parameters()) / 1e6:.1f}M params "
          f"(d={cfg['dim']}, H={cfg['num_heads']}, L={cfg['num_layers']}, hidden_scale={cfg['hidden_scale']})", flush=True)
    paths = [p for p in list_shards(a.cache) if "validation" not in p] or list_shards(a.cache)
    if a.importance:
        stats = torch.load(a.importance, map_location="cpu", weights_only=False)["importance"]
        pool = sample_codes(paths, a.batch)
        print(f"reused importance stats from {a.importance}", flush=True)
    else:
        pool = sample_codes(paths, (a.batches + 1) * a.batch)
        calib = length_batches(pool[:-a.batch], a.batch)
        stats = measure(t, iter(calib), len(calib))
    sel = select(stats, t, s)
    print("kept layers: temporal", sel["T"]["layers"], "depformer", sel.get("D", {}).get("layers"), flush=True)
    s = prune(t, s, sel, table, a.other)
    del t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    s = s.to(a.device)
    lut, codes = make_lut(table), pad(pool[-a.batch:])
    c17 = student_codes(codes, lut).to(a.device)
    use_amp = c17.device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for name, m in (("pruned", s), ("random", student.build(cfg, a.device))):
            o = m(c17)
            tm = o.text_mask[:, 0]
            ce = F.cross_entropy(o.text_logits[:, 0][tm].float(), c17[:, 0][tm])
            print(f"text CE before distillation, {name}: {ce.item():.3f}", flush=True)
            if name == "random":
                del m
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    student.save(a.out, s.cpu(), cfg, other=a.other, stage="pruned", importance=stats, selection=sel)
    print("->", a.out)


def check():
    """A: keep every channel and head, drop a layer and half the FFN neurons: the pruned student must equal the
    teacher with those parts (and the codebooks the student has no input for) zeroed, on the text logits.
    B: drop half the channels and a kv group: the pruned attention must equal the teacher's on the kept channels,
    with the dropped channels' input and the dropped heads' output zeroed (attention has no norm inside).
    C: importance hooks -> selection -> prune on a full flow, with and without the "other" bucket."""
    import distill
    torch.manual_seed(0)
    table = list(range(4)) + list(range(100, 300))
    small = dict(kv_repeat=2, hidden_scale=2.0625, depformer_dim=16, depformer_num_heads=2,
                 depformer_num_layers=1, context=50, num_layers=1)
    dsel = dict(ch=torch.arange(0, 32, 2), layers=[0], kv={0: torch.tensor([0, 3])}, ffn={0: torch.arange(22)})
    # A
    t = distill.tiny_teacher(kv_repeat=2)
    d = t.dim
    s = student.build(student.config(len(table), dim=d, num_heads=4, **small))
    sel = {"T": dict(ch=torch.arange(d), layers=[1], kv={1: torch.tensor([0, 1])}, ffn={1: torch.arange(0, 176, 2)}),
           "D": dsel}
    s = prune(t, s, sel, table, False).eval()
    codes = torch.randint(0, 2048, (2, 33, 12))
    codes[:, 0] = torch.tensor(table)[torch.randint(0, len(table), (2, 12))]
    with torch.no_grad():
        l0, l1 = t.transformer.layers[0], t.transformer.layers[1]
        l0.self_attn.out_projs[0].weight.zero_(); l0.gating.linear_out.weight.zero_()  # layer 0 dropped
        l1.gating.linear_out.weight[:, 1::2] = 0  # odd neurons dropped
        for i in list(range(8, 16)) + list(range(24, 32)):
            t.emb[i].weight.zero_()
        lt = t(codes, condition_tensors={}).text_logits[..., table]
        ls = s(student_codes(codes, make_lut(table))).text_logits
    err = (lt - ls).abs().max().item()
    print(f"A: masked teacher vs pruned student, max text-logit diff {err:.2e}")
    assert err < 1e-4
    # B
    t = distill.tiny_teacher(kv_repeat=2)
    ch = torch.arange(0, d, 2)
    s = student.build(student.config(len(table), dim=d // 2, num_heads=2, **small))
    sel = {"T": dict(ch=ch, layers=[1], kv={1: torch.tensor([1])}, ffn={1: torch.arange(44)}), "D": dsel}
    s = prune(t, s, sel, table, False).eval()
    ta, sa = t.transformer.layers[1].self_attn, s.transformer.layers[0].self_attn
    hd = d // ta.num_heads
    with torch.no_grad():
        ta.out_projs[0].weight[:, :2 * hd] = 0  # kv group 0 (q heads 0, 1) dropped
        x = torch.randn(2, 7, d)
        xm = torch.zeros_like(x)
        xm[..., ch] = x[..., ch]
        err = (ta(xm, xm, xm)[..., ch] - sa(x[..., ch], x[..., ch], x[..., ch])).abs().max().item()
    print(f"B: masked teacher attention vs pruned attention, max diff {err:.2e}")
    assert err < 1e-4
    # C
    t = distill.tiny_teacher(kv_repeat=2)
    stats = measure(t, iter([codes] * 2), 2)
    assert stats["T.ch"].shape == (d,) and stats["T.heads.0"].shape == (4,) and stats["D.ffn.0"].numel() == 88
    for other in (False, True):
        for heads in ("depformer", "parallel"):
            s = student.build(student.config(len(table) + other, heads, dim=d // 2, num_heads=2, **small))
            prune(t, s, select(stats, t, s), table, other)
    # D: parallel heads get exactly the depformer student's non-depformer weights, and keep their own heads
    sdep = student.build(student.config(len(table), dim=d // 2, num_heads=2, **small))
    sel = select(stats, t, sdep)
    sd = prune(t, sdep, sel, table, False).state_dict()
    sp = student.build(student.config(len(table), "parallel", dim=d // 2, num_heads=2, **small))
    heads0 = {k: v.clone() for k, v in sp.state_dict().items() if k.startswith("linears.")}
    pd = prune(t, sp, sel, table, False).state_dict()
    assert heads0 and all(torch.equal(pd[k], v) for k, v in heads0.items())
    assert all(torch.equal(v, sd[k]) for k, v in pd.items() if k not in heads0) and not any("depformer" in k for k in pd)
    print("D: parallel student shares every pruned temporal/embedding/text weight")
    # E: sample_codes spreads across shards without length bias; length_batches packs longest-first with less padding
    with tempfile.TemporaryDirectory() as tmp:
        ps = [os.path.join(tmp, f"shard_{i}.pt") for i in range(2)]
        for i, p in enumerate(ps):
            distill.synthetic_shard(p, table, n=12, seed=i)
        pool = sample_codes(ps, 12, seed=0)
        bs = length_batches(pool, 4)
        lens = [b.shape[2] for b in bs]
        assert len(pool) == 12 and len(bs) == 3 and lens == sorted(lens, reverse=True)
        pad_sorted = sum((b[:, 0] == -1).sum().item() for b in bs)
        pad_unsorted = sum((pad(pool[i:i + 4])[:, 0] == -1).sum().item() for i in range(0, 12, 4))
        assert pad_sorted <= pad_unsorted
        assert len(sample_codes([ps[0]], 20, seed=0)) == 20  # wraps cleanly when a single shard is smaller than n
    print("E: calibration sampling & longest-first batching ok")
    print("prune check ok")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", help="teacher folder, or `check`")
    p.add_argument("--cache"); p.add_argument("--ids"); p.add_argument("--out", default="out/student_pruned.pt")
    p.add_argument("--other", action="store_true"); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batches", type=int, default=128); p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--audio-heads", choices=("depformer", "parallel"), default="depformer", help="docs §5b")
    p.add_argument("--dim", type=int, default=None); p.add_argument("--num-heads", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None); p.add_argument("--hidden-scale", type=float, default=None)
    p.add_argument("--importance", default=None, help="reuse saved importance stats from a previous student_pruned.pt")
    p.add_argument("--codebook-mixer", action="store_true", help="attach 1-layer Parallel Codebook Mixer")
    a = p.parse_args()
    if a.weights != "check" and not (a.cache and a.ids):
        p.error("--cache and --ids are required")  # fail before loading the 3B teacher
    check() if a.weights == "check" else run(a)


if __name__ == "__main__":
    main()
