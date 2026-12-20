"""Align a detached MTP output head to frozen target sampling distributions."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LABEL = np.dtype([("token", "<i4"), ("next", "<i4"), ("margin", "<f4")])
RANKED = np.dtype([("id", "<i4"), ("logit", "<f4")])


def held(path):
    return int(hashlib.sha256(path.name.encode()).hexdigest()[:8], 16) % 7 == 0


def load(target_path, mtp_path):
    with target_path.open("rb") as f:
        n, k, vocab, record_size = struct.unpack("<4i", f.read(16))
        labels = f.read(n * record_size)
        if (k, vocab, record_size) != (20, 248320, 12):
            raise ValueError(f"Invalid target trace {target_path}")
        ranked = np.frombuffer(f.read(), dtype=RANKED).reshape(n, k).copy()
    with mtp_path.open("rb") as f:
        rows, width, layers, size = struct.unpack("<4i", f.read(16))
        mtp_labels = f.read(rows * size)
        if (rows, width, layers, size) != (n, 2048, 1, 12) or labels != mtp_labels:
            raise ValueError(f"Trace mismatch {target_path}")
        features = np.frombuffer(f.read(), dtype="<f2").reshape(n, width).copy()
    return features, ranked["id"], ranked["logit"]


def filtered_probs(logits):
    # The installed Qwen4 defaults are top_k=20, top_p=.95, min_p=.05,
    # temperature=1 with neutral penalties. The sampler applies top-p before min-p.
    p = F.softmax(logits.float(), dim=-1)
    keep = (p.cumsum(-1) - p < 0.95) & (logits >= logits[..., :1] + np.log(0.05))
    p = p * keep
    return p / p.sum(-1, keepdim=True)


@torch.no_grad()
def baseline_candidates(x, target_ids, target_probs, base, vocab):
    ids = []
    scores = []
    masses = []
    masks = []
    base_bf16 = base.to(torch.bfloat16)
    for first in range(0, len(x), 128):
        xx = x[first : first + 128].float()
        tid = target_ids[first : first + len(xx)]
        tp = target_probs[first : first + len(xx)]
        logits = F.linear(xx.to(torch.bfloat16), base_bf16).float()
        top_score, top_id = logits.topk(64, dim=-1)
        valid_target = (tid >= 0) & (tid < vocab)
        safe_target = tid.clamp(0, vocab - 1)
        duplicate = (top_id[:, :, None] == safe_target[:, None, :]).any(1)
        ci = torch.cat((top_id, safe_target), dim=-1)
        cs = torch.cat((top_score, logits.gather(1, safe_target)), dim=-1)
        mask = torch.cat(
            (torch.ones_like(top_id, dtype=torch.bool), valid_target & ~duplicate),
            dim=-1,
        )
        mass = ((ci[:, :, None] == tid[:, None, :]) * tp[:, None, :]).sum(-1) * mask
        ids.append(ci.int())
        scores.append(cs)
        masses.append(mass)
        masks.append(mask)
    return tuple(torch.cat(part) for part in (ids, scores, masses, masks))


@torch.no_grad()
def evaluate(x, target_ids, target_probs, weight, vocab):
    count = len(x)
    accuracy = 0
    greedy_accept = 0.0
    coupled = 0.0
    covered = 0.0
    stats = {str(t): [0.0, 0.0] for t in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8)}
    weight_bf16 = weight.to(torch.bfloat16)
    for first in range(0, count, 128):
        xx = x[first : first + 128].float()
        tid = target_ids[first : first + len(xx)]
        tp = target_probs[first : first + len(xx)]
        logits = F.linear(xx.to(torch.bfloat16), weight_bf16)
        ql, qi = logits.float().topk(20, dim=-1)
        qp = filtered_probs(ql)
        accuracy += int((qi[:, 0] == tid[:, 0]).sum())
        greedy_accept += float(((qi[:, 0, None] == tid) * tp).sum())
        covered += float((tp * (tid < vocab)).sum())
        target_end = tp.cumsum(-1)
        draft_end = qp.cumsum(-1)
        common = qi[:, :, None] == tid[:, None, :]
        overlap = (
            torch.minimum(draft_end[:, :, None], target_end[:, None, :])
            - torch.maximum((draft_end - qp)[:, :, None], (target_end - tp)[:, None, :])
        ).clamp_min(0) * common
        agreement = overlap.sum(-1)
        coupled += float(agreement.sum())
        for threshold, stat in stats.items():
            active = qp >= float(threshold)
            stat[0] += float((qp * active).sum())
            stat[1] += float((agreement * active).sum())
    return {
        "count": count,
        "argmax_accuracy": accuracy / count,
        "greedy_sample_acceptance": greedy_accept / count,
        "coupled_sample_acceptance": coupled / count,
        "target_vocab_mass": covered / count,
        "coupled_confidence": {
            t: {
                "coverage": v[0] / count,
                "unconditional_agreement": v[1] / count,
                "precision": v[1] / max(v[0], 1e-12),
            }
            for t, v in stats.items()
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--mtp-features", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--validation-every", type=int, default=200)
    args = p.parse_args()
    if (
        not 64 <= args.vocab <= 248320
        or min(args.rank, args.steps, args.threads, args.batch, args.validation_every)
        < 1
    ):
        p.error(
            "vocab must be between 64 and 248320; other fit dimensions must be positive"
        )
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1297)
    rng = np.random.default_rng(1297)
    train = []
    valid = []
    for path in sorted(args.target.glob("*.bin")):
        data = load(path, args.mtp_features / path.name)
        (valid if held(path) else train).append(data)
    if not train or not valid:
        raise ValueError("Both immutable training and validation traces required")

    def pack(group):
        x, ids, logits = (
            torch.from_numpy(np.concatenate(part)) for part in zip(*group)
        )
        return x, ids.long(), filtered_probs(logits)

    x, tids, tp = pack(train)
    vx, vids, vp = pack(valid)
    reader = gguf.GGUFReader(args.source)
    head = next(t for t in reader.tensors if t.name == "output.weight")
    vocab = args.vocab
    ids = np.arange(vocab, dtype=np.int64)
    base = torch.from_numpy(
        gguf.dequantize(head.data[ids].copy(), head.tensor_type).astype(np.float32)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = evaluate(vx, vids, vp, base, vocab)
    print(
        json.dumps(
            {
                "baseline": baseline,
                "train_rows": len(x),
                "validation_rows": len(vx),
                "train_files": len(train),
                "validation_files": len(valid),
                "vocab": vocab,
            }
        ),
        flush=True,
    )
    candidate_ids, base_scores, mass, mask = baseline_candidates(
        x, tids, tp, base, vocab
    )
    down = nn.Linear(x.shape[1], args.rank, bias=False)
    up = nn.Embedding(vocab, args.rank)
    nn.init.zeros_(up.weight)
    opt = torch.optim.AdamW(
        [*down.parameters(), *up.parameters()], lr=0.0005, weight_decay=0.02
    )
    best = baseline["coupled_sample_acceptance"]
    metrics = []
    for step in range(1, args.steps + 1):
        rows = torch.from_numpy(rng.integers(0, len(x), size=args.batch))
        z = down(x[rows].float())
        ci = candidate_ids[rows].long()
        delta = (up(ci) * z[:, None, :]).sum(-1)
        valid_mask = mask[rows]
        scores = (base_scores[rows] + delta).masked_fill(~valid_mask, -1e9)
        target = mass[rows]
        loss = -(target * F.log_softmax(scores, dim=-1)).sum() / target.sum().clamp_min(
            1
        ) + 0.01 * (delta.square() * valid_mask).sum() / valid_mask.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([*down.parameters(), *up.parameters()], 1.0)
        opt.step()
        if step % 25 == 0:
            print(json.dumps({"step": step, "loss": float(loss)}), flush=True)
        if step % args.validation_every == 0 or step == args.steps:
            with torch.no_grad():
                fused = (
                    (base + up.weight @ down.weight)
                    .numpy()
                    .astype(np.float32, copy=False)
                )
                packed = gguf.quantize(fused, head.tensor_type)
                quant = torch.from_numpy(
                    gguf.dequantize(packed, head.tensor_type).astype(np.float32)
                )
                result = evaluate(vx, vids, vp, quant, vocab)
            metrics.append({"step": step, **result})
            print(
                json.dumps({"step": step, "validation_quantized": result}), flush=True
            )
            if result["coupled_sample_acceptance"] > best:
                best = result["coupled_sample_acceptance"]
                np.savez(args.output / "best.npz", weights=packed, ids=ids)
                (args.output / "best.json").write_text(
                    json.dumps({"step": step, "validation": result}, indent=2) + "\n"
                )
            (args.output / "metrics.json").write_text(
                json.dumps({"baseline": baseline, "trajectory": metrics}, indent=2)
                + "\n"
            )


if __name__ == "__main__":
    main()
