"""Losslessly concatenate compatible routed expert gate/up matrices for research.

Requires the pinned llama.cpp gguf-py module. The source GGUF is opened read-only.
The output is published only after every original tensor byte and metadata entry
are checked. This is a layout experiment, independent of model quantization.
"""

import argparse
import os
from pathlib import Path

import gguf
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('destination', type=Path)
args = p.parse_args()
if args.source.resolve() == args.destination.resolve():
    raise ValueError("Choose a separate output file")
if args.destination.exists():
    raise FileExistsError(args.destination)
reader = gguf.GGUFReader(args.source)
tensors = {t.name: t for t in reader.tensors}
pairs = {}
for gate in reader.tensors:
    if not gate.name.endswith('.ffn_gate_exps.weight'):
        continue
    up = tensors.get(gate.name.replace('.ffn_gate_exps.', '.ffn_up_exps.'))
    if up is None or gate.tensor_type != up.tensor_type or gate.data.shape != up.data.shape or gate.data.ndim != 3:
        continue
    name = gate.name.replace('.ffn_gate_exps.', '.ffn_gate_up_exps.')
    if name in tensors:
        raise ValueError(f'Existing fused tensor: {name}')
    pairs[gate.name] = (name, up)
if not pairs:
    raise ValueError('No compatible gate/up expert pairs')
up_names = {up.name for _, up in pairs.values()}
partial = args.destination.with_suffix('.partial.gguf')
if partial.exists():
    raise FileExistsError(partial)
writer = gguf.GGUFWriter(partial, reader.get_field(gguf.Keys.General.ARCHITECTURE).contents(), endianess=reader.endianess)
for field in reader.fields.values():
    if field.name.startswith('GGUF.') or field.name == gguf.Keys.General.ARCHITECTURE:
        continue
    kind = field.types[0]
    writer.add_key_value(field.name, field.contents(), kind, sub_type=field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None)
writer.data_alignment = reader.alignment
for t in reader.tensors:
    if t.name in up_names:
        continue
    if t.name in pairs:
        name, up = pairs[t.name]
        shape = (t.data.shape[0], t.data.shape[1]*2, t.data.shape[2])
        writer.add_tensor_info(name, shape, t.data.dtype, t.n_bytes + up.n_bytes, t.tensor_type)
    else:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for i, t in enumerate(reader.tensors):
    if t.name in up_names:
        continue
    data = t.data
    if t.name in pairs:
        name, up = pairs[t.name]
        data = np.concatenate((t.data, up.data), axis=1)
    writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    if i % 50 == 0:
        print(f'Wrote tensor {i}/{len(reader.tensors)}', flush=True)
writer.close()
output = gguf.GGUFReader(partial)
written = {t.name: t for t in output.tensors}
for t in reader.tensors:
    if t.name in up_names:
        continue
    if t.name in pairs:
        name, up = pairs[t.name]
        merged = written[name].data
        n = t.data.shape[1]
        if not np.array_equal(t.data.view(np.uint8), merged[:, :n].view(np.uint8)) or not np.array_equal(up.data.view(np.uint8), merged[:, n:].view(np.uint8)):
            raise ValueError(f'Fused bytes differ: {name}')
    elif not np.array_equal(t.data.view(np.uint8), written[t.name].data.view(np.uint8)):
        raise ValueError(f'Unmodified bytes differ: {t.name}')
for k, field in reader.fields.items():
    if k.startswith('GGUF.'):
        continue
    other = output.get_field(k)
    if other is None or field.types != other.types or field.contents() != other.contents():
        raise ValueError(f'Metadata differs: {k}')
print(f'All tensor bytes and metadata verified; {len(pairs)} gate/up pairs merged', flush=True)
os.replace(partial, args.destination)
