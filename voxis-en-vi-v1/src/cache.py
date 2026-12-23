"""Cache tools for the EN->VI student (docs/S2S_STUDENT_LM.md §2).

Source: dataset huybik/hibiki-zero-vi-full-sft, en-vi/en-vi-grounded-v2/{train,validation}/shard_*.pt:
  {'direction': 'en-vi', 'config': {'n_q': 32, 'dep_q': 16, ...},
   'samples': [{'id', 'codes': int32 [33, T], 'en_frames', 'vi_frames', 'text_vi', 'text_en', ...}]}
  row 0 text (vi6k ids, pad 3, EOS 2 at vi_frames, -1 after), rows 1-16 Vietnamese target Mimi codes (-1 after vi_frames),
  rows 17-32 English source codes (2048 = source EOS at en_frames, -1 after).
  Checked by hand on validation/shard_libriheavy-dev-00001.pt (2026-12-11); `check_layout` asserts it per shard.

  hf download huybik/hibiki-zero-vi-full-sft --repo-type dataset --include "en-vi/en-vi-grounded-v2/*" --local-dir D
  python cache.py check D/en-vi/en-vi-grounded-v2/validation/shard_libriheavy-dev-00001.pt --tokenizer tok.model
  python cache.py ids D/en-vi/en-vi-grounded-v2 --out text_ids.json     # student text table, train + val
  python cache.py cut D/en-vi/en-vi-grounded-v2 OUT --ids text_ids.json  # rows [0, 1:9, 17:25], int16
"""
import argparse
import collections
import glob
import json
import os
import sys

import torch
from tqdm import tqdm

KEEP = [0, *range(1, 9), *range(17, 25)]  # text, 8 Vietnamese target, 8 English source codebooks
N_SPECIAL = 4  # ids 0-3 (pad 3, EOS 2) keep their ids in the student table
SRC_EOS = 2048
TEXT_EOS = 2


def shards(src):
    return sorted(glob.glob(os.path.join(src, "**", "shard_*.pt"), recursive=True))


def load(path):
    d = torch.load(path, weights_only=True)
    assert d["direction"] == "en-vi" and d["config"]["n_q"] == 32 and d["config"]["dep_q"] == 16, path
    return d


def check_layout(d, path):
    for x in d["samples"]:
        c, en, vi = x["codes"], x["en_frames"], x["vi_frames"]
        tgt, src = c[1:17], c[17:33]
        where = (path, x["id"])
        assert c.shape[0] == 33 and c.dtype == torch.int32, where
        assert ((tgt[:, :vi] >= 0) & (tgt[:, :vi] < 2048)).all() and (tgt[:, vi:] == -1).all(), (*where, "target")
        assert ((src[:, :en] >= 0) & (src[:, :en] < 2048)).all() and (src[:, en] == SRC_EOS).all() \
            and (src[:, en + 1:] == -1).all(), (*where, "source")
        t = c[0]
        assert ((t[:vi] >= 0) & (t[:vi] < 48000)).all() and t[vi] == TEXT_EOS and (t[vi + 1:] == -1).all(), \
            (*where, "text")


def check(args):
    import sentencepiece as spm
    sys.stdout.reconfigure(encoding="utf-8")
    d = load(args.shard)
    check_layout(d, args.shard)
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    for x in d["samples"][:2]:
        print("decoded:", sp.decode([i for i in x["codes"][0].tolist() if i >= N_SPECIAL]))
        print("text_vi:", x["text_vi"], "\n")
    print(f"layout ok: {len(d['samples'])} samples; rows 1-16 Vietnamese target, 17-32 English source")


def ids(args):
    count = collections.Counter()
    ps = shards(args.src)
    for p in tqdm(ps, desc="ids", mininterval=2.0):
        for x in load(p)["samples"]:
            t = x["codes"][0]
            count.update(t[t >= 0].tolist())
    table = list(range(N_SPECIAL)) + sorted(k for k in count if k >= N_SPECIAL)
    json.dump({"teacher_ids": table, "counts": {str(k): v for k, v in count.items()}}, open(args.out, "w"))
    print(f"{len(table)} student text ids from {len(ps)} shards -> {args.out}")


def cut(args):
    table = json.load(open(args.ids))["teacher_ids"]
    lut = torch.full((48000,), -1, dtype=torch.int32)
    lut[torch.tensor(table)] = torch.arange(len(table), dtype=torch.int32)
    for p in tqdm(shards(args.src), desc="cut", mininterval=2.0):
        out = os.path.join(args.out, os.path.relpath(p, args.src))
        if os.path.exists(out):  # resumable across Kaggle sessions
            continue
        d = load(p)
        check_layout(d, p)
        rows = []
        for x in d["samples"]:
            c = x["codes"][KEEP].clone()
            m = c[0] >= 0  # -1 padding stays -1
            c[0, m] = lut[c[0, m].long()]
            assert (c[0, m] >= 0).all(), (p, x["id"], "text id missing from table: rerun `ids`")
            rows.append({k: x[k] for k in ("id", "en_frames", "vi_frames", "text_vi")} | {"codes": c.to(torch.int16)})
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save({"direction": "en-vi", "rows": "text(student ids), vi cb1-8, en cb1-8", "samples": rows}, out + ".tmp")
        os.replace(out + ".tmp", out)
        print("cut", out, len(rows), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("shard"); c.add_argument("--tokenizer", required=True)
    i = sub.add_parser("ids"); i.add_argument("src"); i.add_argument("--out", default="text_ids.json")
    k = sub.add_parser("cut"); k.add_argument("src"); k.add_argument("out"); k.add_argument("--ids", required=True)
    args = p.parse_args()
    {"check": check, "ids": ids, "cut": cut}[args.cmd](args)


if __name__ == "__main__":
    main()
