"""Calibrate a detached MTP proposal head using immutable target features."""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

parser = argparse.ArgumentParser()
parser.add_argument('--features', type=Path, required=True)
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--vocab', type=int, default=16384)
parser.add_argument('--steps', type=int, default=600)
parser.add_argument('--threads', type=int, default=12)
parser.add_argument('--rank', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--preserve', type=float, default=0.0)
parser.add_argument('--validation-every', type=int, default=100)
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
torch.manual_seed(103)
rng = np.random.default_rng(103)
reader = gguf.GGUFReader(args.source)
head = next(t for t in reader.tensors if t.name == 'output.weight')
width, vocab = map(int, head.shape)
assert width == 2048 and vocab >= args.vocab


def load(path):
    count, dimension, layers, row_size = np.fromfile(path, dtype='<i4', count=4)
    assert (dimension, layers, row_size) == (width, 1, 12)
    rows = np.memmap(path, dtype=[('token', '<i4'), ('next', '<i4'), ('margin', '<f4')],
                     offset=16, shape=(count,), mode='r')
    features = np.memmap(path, dtype='<f2', offset=16 + count * row_size,
                         shape=(count, width), mode='r')
    return rows, features


def held(path):
    return int(hashlib.sha256(path.name.encode()).hexdigest()[:8], 16) % 7 == 0


files = sorted(args.features.glob('*.bin'))
train = [path for path in files if not held(path)]
validation = [path for path in files if held(path)]
assert train and validation
frequency = np.zeros(vocab, dtype=np.int64)
for path in train:
    rows, _ = load(path)
    frequency += np.bincount(rows['next'], minlength=vocab)
ids = np.argsort(-frequency, kind='stable')[:args.vocab].astype(np.int64)
inverse = np.full(vocab, -100, np.int64)
inverse[ids] = np.arange(len(ids))
base = torch.from_numpy(gguf.dequantize(head.data[ids].copy(), head.tensor_type).astype(np.float32))


def dataset(paths):
    labels, features, groups = [], [], []
    for path in paths:
        rows, xs = load(path)
        labels.append(inverse[rows['next']])
        features.append(np.array(xs))
        groups.extend([path.name.startswith("onpolicy-")] * len(rows))
    return (torch.from_numpy(np.concatenate(features)), torch.from_numpy(np.concatenate(labels)),
            torch.tensor(groups, dtype=torch.bool))


train_x, train_y, train_groups = dataset(train)
valid_x, valid_y, valid_groups = dataset(validation)
covered = torch.nonzero(train_y != -100).flatten().numpy()
policy_covered = torch.nonzero((train_y != -100) & train_groups).flatten().numpy()
other_covered = torch.nonzero((train_y != -100) & ~train_groups).flatten().numpy()


class Calibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('base', base)
        self.down = nn.Linear(width, args.rank, bias=False)
        self.up = nn.Linear(args.rank, len(ids), bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        reference = F.linear(x, self.base)
        return reference + self.up(self.down(x)), reference

    def fused(self):
        return self.base + self.up.weight @ self.down.weight


model = Calibration()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)


@torch.no_grad()
def evaluate(weight):
    hit = coverage = 0
    by_group = {"onpolicy": [0, 0], "teacher_forced": [0, 0]}
    loss = 0.0
    for x, y, group in zip(valid_x.split(256), valid_y.split(256), valid_groups.split(256)):
        valid = y != -100
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits = F.linear(x.float(), weight)
        correct = (logits.argmax(-1) == y) & valid
        hit += int(correct.sum())
        for name, subset in (("onpolicy", group), ("teacher_forced", ~group)):
            by_group[name][0] += int((correct & subset).sum())
            by_group[name][1] += int(subset.sum())
        coverage += int(valid.sum())
        loss += float(F.cross_entropy(logits.float(), y, reduction='sum', ignore_index=-100))
    return {'accuracy': hit / len(valid_y), 'correct': hit, 'coverage': coverage / len(valid_y),
            'count': len(valid_y), 'loss': loss / max(1, coverage), 'groups': by_group}


def quantized(weight):
    data = weight.detach().numpy().astype(np.float32, copy=False)
    quant = gguf.quantize(data, head.tensor_type)
    return quant, torch.from_numpy(gguf.dequantize(quant, head.tensor_type).astype(np.float32))


baseline = evaluate(base)
print(json.dumps({'baseline': baseline, 'train_rows': len(train_y), 'train_covered': len(covered),
                  'train_files': len(train), 'validation_files': len(validation)}), flush=True)
best = baseline['correct']
for step in range(1, args.steps + 1):
    if len(policy_covered) and len(other_covered):
        chosen = np.concatenate([rng.choice(pool, size=min(128, len(pool)), replace=False)
                                 for pool in (policy_covered, other_covered)])
        rng.shuffle(chosen)
    else:
        chosen = rng.choice(covered, size=min(256, len(covered)), replace=False)
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        logits, reference = model(train_x[chosen].float())
        loss = F.cross_entropy(logits.float(), train_y[chosen])
        if args.preserve:
            loss = loss + args.preserve * F.kl_div(F.log_softmax(logits.float(), dim=-1),
                F.softmax(reference.detach().float(), dim=-1), reduction="batchmean")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 10 == 0:
        print(json.dumps({'step': step, 'total': args.steps, 'loss': float(loss.detach())}), flush=True)
    if step % args.validation_every == 0 or step == args.steps:
        with torch.no_grad():
            weights = model.fused()
        quant, decoded = quantized(weights)
        result = evaluate(decoded)
        print(json.dumps({'validation_step': step, **result}), flush=True)
        if result['correct'] > best:
            best = result['correct']
            temporary = args.output.with_suffix('.part.npz')
            np.savez(temporary, weights=quant, ids=ids)
            temporary.replace(args.output)
            args.output.with_suffix('.json').write_text(json.dumps({'baseline': baseline, 'candidate': result,
                'step': step, 'train_files': [p.name for p in train], 'validation_files': [p.name for p in validation]}, indent=2))
if not args.output.exists():
    print('No quantized draft candidate improved held-out accuracy.', flush=True)
