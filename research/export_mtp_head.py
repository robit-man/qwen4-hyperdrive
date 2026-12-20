"""Export only the quantized output projection of a detached MTP proposal model."""
import argparse
from pathlib import Path

import gguf
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('checkpoint', type=Path)
parser.add_argument('destination', type=Path)
parser.add_argument('--preserve-full-vocab', action='store_true')
args = parser.parse_args()
reader = gguf.GGUFReader(args.source)
assert reader.fields['general.architecture'].contents() == 'qwen4exp'
assert not any(t.name == 'blk.0.hc_attn_norm.weight' for t in reader.tensors)
assert not any(t.name == 'd2t' for t in reader.tensors)
head = next(t for t in reader.tensors if t.name == 'output.weight')
with np.load(args.checkpoint, allow_pickle=False) as checkpoint:
    weights = checkpoint['weights']
    ids = checkpoint['ids'].astype(np.int64, copy=False)
assert weights.shape == head.data[ids].shape and weights.dtype == head.data.dtype
assert ids.ndim == 1 and len(np.unique(ids)) == len(ids)
assert int(ids.min()) >= 0 and int(ids.max()) < head.shape[1]
if args.preserve_full_vocab:
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError('full-vocabulary export requires an identity prefix')
    full_weights = np.array(head.data)
    full_weights[:len(ids)] = weights
    weights = full_weights
writer = gguf.GGUFWriter(args.destination, 'qwen4exp')
for name, field in reader.fields.items():
    if name.startswith('GGUF.') or name == 'general.architecture':
        continue
    types = field.types
    writer.add_key_value(name, field.contents(), types[0], sub_type=types[1] if len(types) > 1 else None)
for tensor in reader.tensors:
    data = weights if tensor.name == 'output.weight' else tensor.data
    writer.add_tensor(tensor.name, data, raw_dtype=tensor.tensor_type)
if not args.preserve_full_vocab:
    writer.add_tensor('d2t', ids)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
print(args.destination, args.destination.stat().st_size)
