"""Screen compact recurrent proposals on frozen full-target trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def held(path):
    return int(hashlib.sha256(path.name.encode()).hexdigest()[:8], 16) % 7 == 0


class Proposal(nn.Module):
    def __init__(self, width=8192, hidden=128, embedding=64, vocab=8192):
        super().__init__()
        self.width = width
        self.hidden = hidden
        self.vocab = vocab
        self.quantized = False
        self.encoder = nn.Linear(width, hidden)
        self.embedding = nn.Embedding(vocab + 1, embedding)
        self.token = nn.Linear(embedding, hidden, bias=False)
        self.state = nn.Linear(hidden, hidden)
        self.output = nn.Linear(hidden, vocab + 1)

    @staticmethod
    def q8(x):
        shape = x.shape
        blocks = x.reshape(*shape[:-1], -1, 32)
        d = blocks.abs().amax(dim=-1, keepdim=True) / 127
        q = torch.where(
            d > 0, (blocks / d.clamp_min(1e-30)).round().clamp(-127, 127), 0
        )
        return (q * d.half().float()).reshape(shape)

    def linear(self, layer, x):
        if self.quantized:
            x = self.q8(x)
        return layer(x)

    def encode(self, h):
        groups = h.reshape(*h.shape[:-1], 4, self.width // 4)
        groups = groups * torch.rsqrt(groups.square().mean(dim=-1, keepdim=True) + 1e-6)
        return torch.tanh(self.linear(self.encoder, groups.flatten(-2)))

    def step(self, z, token):
        emb = self.embedding(token)
        z = torch.tanh(self.linear(self.state, z) + self.linear(self.token, emb))
        return z, self.linear(self.output, z)


def load(directory, vocab_size, depth):
    traces = []
    counts = np.zeros(248320, np.int64)
    for path in sorted(directory.glob("*.bin")):
        with path.open("rb") as f:
            n, width, _, size = struct.unpack("<4i", f.read(16))
            if n <= 0 or size != 12 or width != 8192:
                raise ValueError(f"Invalid trace header in {path}")
            expected_bytes = 16 + n * size + (n + 1) * width * 2
            if path.stat().st_size != expected_bytes:
                raise ValueError(f"Incomplete trace: {path}")
            labels = np.frombuffer(
                f.read(n * size),
                dtype=[("token", "<i4"), ("next", "<i4"), ("margin", "<f4")],
            ).copy()
        for key in ("token", "next"):
            if np.any(labels[key] < 0) or np.any(labels[key] >= len(counts)):
                raise ValueError(f"Invalid target token index in {path}")
        if not held(path):
            np.add.at(counts, labels["next"], 1)
        traces.append((path, n, labels))
    if not traces or not counts.any():
        raise ValueError("No training traces were found")
    vocab_size = min(vocab_size, int(np.count_nonzero(counts)))
    ids = np.argsort(-counts, kind="stable")[:vocab_size].astype(np.int32)
    mapping = np.full(len(counts), vocab_size, np.int64)
    mapping[ids] = np.arange(vocab_size)
    total = sum(n + 1 for _, n, _ in traces)
    h = np.empty((total, 8192), np.float16)
    tokens = np.full(total, vocab_size, np.int64)
    targets = np.full(total, vocab_size, np.int64)
    train = []
    valid = []
    chain = []
    offset = 0
    for path, n, labels in traces:
        x = np.memmap(
            path, mode="r", dtype="<f2", offset=16 + n * 12, shape=(n + 1, 8192)
        )
        h[offset : offset + n + 1] = x
        tokens[offset : offset + n] = mapping[labels["token"]]
        targets[offset : offset + n] = mapping[labels["next"]]
        if held(path):
            valid.extend(range(offset, offset + n))
            if path.name.startswith("onpolicy-"):
                for t in range(max(0, n - depth + 1)):
                    if np.all(
                        labels["next"][t : t + depth - 1]
                        == labels["token"][t + 1 : t + depth]
                    ):
                        chain.append(offset + t)
        else:
            train.extend(range(offset, offset + max(0, n - depth + 1)))
        offset += n + 1
    return (
        h,
        tokens,
        targets,
        ids,
        np.asarray(train, np.int64),
        np.asarray(valid, np.int64),
        np.asarray(chain, np.int64),
    )


@torch.no_grad()
def validate(model, h, tokens, targets, valid, chain, depth):
    total = len(valid)
    correct = 0
    confidence = []
    hit = []
    candidate = []
    model.eval()
    for chunk in np.array_split(valid, max(1, (total + 127) // 128)):
        if len(chunk) == 0:
            continue
        x = torch.from_numpy(h[chunk].astype(np.float32))
        t = torch.from_numpy(tokens[chunk])
        y = torch.from_numpy(targets[chunk])
        z = model.encode(x)
        _, logits = model.step(z, t)
        p = F.softmax(logits, dim=-1)
        values, pred = p.max(dim=-1)
        good = (pred == y) & (pred < model.vocab)
        correct += int(good.sum())
        confidence.extend(values.tolist())
        hit.extend(good.tolist())
        candidate.extend((pred < model.vocab).tolist())
    confidence = np.asarray(confidence)
    hit = np.asarray(hit, bool)
    candidate = np.asarray(candidate, bool)
    thresholds = {}
    for threshold in (0.0, 0.2, 0.4, 0.6, 0.8):
        active = candidate & (confidence >= threshold)
        thresholds[str(threshold)] = {
            "proposals": int(active.sum()),
            "correct": int((active & hit).sum()),
            "coverage": float(active.mean()),
            "precision": float((active & hit).sum() / max(active.sum(), 1)),
        }
    accepted = []
    # Measure consecutive teacher-verified proposals only on genuine
    # autoregressive held-out segments; each actual token was the prior label.
    for chunk in np.array_split(chain, max(1, (len(chain) + 127) // 128)):
        if not len(chunk):
            continue
        z = model.encode(torch.from_numpy(h[chunk].astype(np.float32)))
        t = torch.from_numpy(tokens[chunk])
        alive = torch.ones(len(chunk), dtype=torch.bool)
        n = torch.zeros(len(chunk), dtype=torch.int32)
        for i in range(depth):
            z, logits = model.step(z, t)
            pred = logits.argmax(dim=-1)
            y = torch.from_numpy(targets[chunk + i])
            alive &= (pred == y) & (pred < model.vocab)
            n += alive.int()
            t = pred
        accepted.extend(n.tolist())
    model.train()
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / max(total, 1),
        "thresholds": thresholds,
        "chain_cases": len(accepted),
        "mean_verified_draft_chain": float(np.mean(accepted)) if accepted else 0,
    }


@torch.no_grad()
def prepare_teacher(
    directory, target_directory, model_path, ids, train, valid, targets, hidden
):
    """Project the detached teacher features using training-only PCA."""
    import gguf

    traces = []
    for path in sorted(target_directory.glob("*.bin")):
        with path.open("rb") as target_file:
            n, width, _, size = struct.unpack("<4i", target_file.read(16))
            target_labels = target_file.read(n * size)
        teacher_path = directory / path.name
        with teacher_path.open("rb") as teacher_file:
            teacher_n, teacher_width, _, teacher_size = struct.unpack(
                "<4i", teacher_file.read(16)
            )
            teacher_labels = teacher_file.read(teacher_n * teacher_size)
        if (teacher_n, teacher_width, teacher_size) != (
            n,
            2048,
            size,
        ) or teacher_labels != target_labels:
            raise ValueError(f"Detached teacher trace mismatch: {path}")
        traces.append((teacher_path, n))
    features = np.zeros((sum(n + 1 for _, n in traces), 2048), np.float16)
    offset = 0
    for path, n in traces:
        features[offset : offset + n] = np.memmap(
            path, mode="r", dtype="<f2", offset=16 + n * 12, shape=(n, 2048)
        )
        offset += n + 1

    x = torch.from_numpy(features[train].astype(np.float32))
    mean = x.mean(dim=0)
    x -= mean
    covariance = x.T @ x / len(x)
    values, basis = torch.linalg.eigh(covariance)
    basis = basis[:, -hidden:].contiguous()
    scale = 3.5 * values[-hidden:].clamp_min(1e-7).sqrt()
    del x, covariance
    teacher = torch.empty((len(features), hidden), dtype=torch.float16)
    for first in range(0, len(features), 2048):
        chunk = torch.from_numpy(features[first : first + 2048].astype(np.float32))
        teacher[first : first + len(chunk)] = (
            ((chunk - mean) @ basis / scale).clamp(-0.98, 0.98).half()
        )
    reader = gguf.GGUFReader(model_path)
    head = next(t for t in reader.tensors if t.name == "output.weight")
    weight = torch.from_numpy(
        gguf.dequantize(head.data[ids].copy(), head.tensor_type).astype(np.float32)
    )
    output_weight = (weight @ basis) * scale
    output_bias = weight @ mean
    correct = 0
    teacher_correct = 0
    for indices in np.array_split(valid, max(1, (len(valid) + 127) // 128)):
        labels = torch.from_numpy(targets[indices])
        projected = teacher[indices].float() @ output_weight.T + output_bias
        original = torch.from_numpy(features[indices].astype(np.float32)) @ weight.T
        correct += int((projected.argmax(-1) == labels).sum())
        teacher_correct += int((original.argmax(-1) == labels).sum())
    print(
        json.dumps(
            {
                "teacher_projection": {
                    "hidden": hidden,
                    "oracle_correct": correct,
                    "original_correct": teacher_correct,
                    "total": len(valid),
                }
            }
        ),
        flush=True,
    )
    return teacher, output_weight, output_bias


def main():
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mtp-features", type=Path)
    p.add_argument("--mtp-model", type=Path)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--validation-every", type=int)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--depth", type=int, default=3)
    args = p.parse_args()
    if bool(args.mtp_features) != bool(args.mtp_model):
        p.error("--mtp-features and --mtp-model must be supplied together")
    distill = args.mtp_features is not None
    validation_every = (
        args.validation_every
        if args.validation_every is not None
        else (250 if distill else 100)
    )
    if (
        args.hidden < 32
        or args.hidden % 32
        or args.depth < 1
        or args.steps < 1
        or args.batch < 1
        or args.threads < 1
        or validation_every < 1
    ):
        p.error(
            "hidden size must be a positive multiple of 32; depth, steps and validation interval must be positive"
        )
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(7341)
    rng = np.random.default_rng(7341)
    h, tokens, targets, ids, train, valid, chain = load(
        args.features, args.vocab, args.depth
    )
    print(
        json.dumps(
            {
                "train_starts": len(train),
                "heldout_rows": len(valid),
                "heldout_chain_starts": len(chain),
                "hidden_width": h.shape[1],
                "vocab": len(ids),
            }
        ),
        flush=True,
    )
    teacher = None
    if distill:
        teacher, decoder_weight, decoder_bias = prepare_teacher(
            args.mtp_features,
            args.features,
            args.mtp_model,
            ids,
            train,
            valid,
            targets,
            args.hidden,
        )
    model = Proposal(hidden=args.hidden, vocab=len(ids))
    if distill:
        with torch.no_grad():
            model.output.weight[:-1].copy_(decoder_weight)
            model.output.bias[:-1].copy_(decoder_bias)
            model.output.weight[-1].zero_()
            model.output.bias[-1].zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    best = -1
    metrics = []
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        positions = rng.choice(train, size=args.batch)
        indices = positions[:, None] + np.arange(args.depth + 1)[None, :]
        x = torch.from_numpy(h[indices].astype(np.float32))
        tok = torch.from_numpy(tokens[indices[:, :-1]])
        target = torch.from_numpy(targets[indices[:, :-1]])
        if distill:
            z = model.encode(x[:, 0])
            latent = teacher[indices[:, :-1]].float()
        else:
            encoded = model.encode(x)
            z = encoded[:, 0]
        loss = 0.0
        ce_total = 0.0
        for i in range(args.depth):
            z, logits = model.step(z, tok[:, i])
            ce = F.cross_entropy(logits, target[:, i])
            if distill:
                latent_loss = 4.0 * F.mse_loss(z, latent[:, i])
            else:
                latent_loss = 0.2 * F.mse_loss(z, encoded[:, i + 1].detach())
            loss = loss + ce + latent_loss
            ce_total = ce_total + ce.detach()
        loss = loss / args.depth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(loss),
                        "ce": float(ce_total / args.depth),
                    }
                ),
                flush=True,
            )
        if step % validation_every == 0 or step == args.steps:
            result = validate(model, h, tokens, targets, valid, chain, args.depth)
            metrics.append({"step": step, **result})
            print(json.dumps({"step": step, "validation": result}), flush=True)
            if result["accuracy"] > best:
                best = result["accuracy"]
                checkpoint = {
                    "model": model.state_dict(),
                    "ids": torch.from_numpy(ids.copy()),
                    "hidden": args.hidden,
                    "vocab": len(ids),
                    "depth": args.depth,
                    "step": step,
                    "validation": result,
                }
                torch.save(checkpoint, args.out / "best.pt")
            (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    checkpoint = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    import gguf

    matrices = [
        ("encoder", model.encoder),
        ("embedding", model.embedding),
        ("token", model.token),
        ("state", model.state),
        ("output", model.output),
    ]
    with (args.out / "proposal.bin").open("wb") as file:
        file.write(b"HDT1")
        file.write(struct.pack("<4i", 8192, args.hidden, 64, len(ids)))
        file.write(ids.astype("<i4").tobytes())
        for name, layer in matrices:
            weight = layer.weight.detach().numpy().astype(np.float32)
            packed = gguf.quantize(weight, gguf.GGMLQuantizationType.Q8_0)
            file.write(packed.tobytes())
            dequant = gguf.dequantize(packed, gguf.GGMLQuantizationType.Q8_0)
            layer.weight.data.copy_(torch.from_numpy(dequant.copy()))
            bias = getattr(layer, "bias", None)
            if bias is not None:
                file.write(bias.detach().numpy().astype("<f4").tobytes())
    model.quantized = True
    quantized = validate(model, h, tokens, targets, valid, chain, args.depth)
    print(
        json.dumps(
            {
                "quantized": quantized,
                "bytes": (args.out / "proposal.bin").stat().st_size,
            }
        ),
        flush=True,
    )
    (args.out / "quantized.json").write_text(
        json.dumps(
            {
                "checkpoint_step": checkpoint["step"],
                "quantized": quantized,
                "bytes": (args.out / "proposal.bin").stat().st_size,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
