"""Replay the pinned YCX81 744 V2/V3 binaries; model files are supplied locally."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import zlib

from forest_bird_benchmark import ROOT, SLOTS, jsonl, load_data, validate_predictions


REVISION = '91bc36d89e898dbe6473d1f410ccb311d1cb8564'
ARTIFACTS = {
    'v2': '608ef3d22fa15d9b7522d21735b3a87d3e41c13ae103de785b6c32a41c6b2196',
    'v3': '76ac843ec014c259cb7078922aa7890ba89bbc3367da5d83ed853858c3ed2543',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def payloads(events, body_length):
    spans = []
    for _, kind, event in events:
        if kind != 'matrix':
            continue
        block = event['block']
        for role, field, size in [('weight', 'data_body_offset', 512), ('bias', 'bias_body_offset', 32)]:
            if block[field] is not None:
                offset = int(block[field], 16)
                if offset < 0 or offset + size > body_length:
                    raise ValueError('Parameter outside the model body')
                spans.append((offset, offset + size, event, role))
    spans.sort(key=lambda s: s[0])
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError('Overlapping parameter payloads')
    return spans


def validate_body(asset, original, spans):
    if len(asset) < 64 or asset[:4] != b'Z8M1':
        raise ValueError('Expected the Z8M1 container')
    size, crc = struct.unpack_from('<II', asset, 16)
    body = asset[64:]
    if size != len(body) or size != len(original) or zlib.crc32(body) != crc:
        raise ValueError('Z8M1 size or CRC mismatch')
    cursor, modified, changed_bytes = 0, 0, 0
    for start, end, _, _ in spans:
        if body[cursor:start] != original[cursor:start]:
            raise ValueError(f'Command/data outside parameter payloads changed near {cursor:#x}')
        a, b = body[start:end], original[start:end]
        if a != b:
            modified += 1
            changed_bytes += sum(x != y for x, y in zip(a, b))
        cursor = end
    if body[cursor:] != original[cursor:]:
        raise ValueError('Tail outside parameter payloads changed')
    return body, dict(body_sha256=sha(body), body_bytes=size, parameter_ranges=len(spans),
                      modified_parameter_ranges=modified, changed_parameter_bytes=changed_bytes,
                      nonparameter_bytes_equal=True, crc32=f'{crc:08x}')


def patch_backend(backend, asset, variant):
    import numpy as np
    import torch

    if sha(asset) != ARTIFACTS[variant]:
        raise ValueError(f'Wrong bytes for pinned {variant} checkpoint')
    original = (backend.root / 'resource744.body.bin').read_bytes()
    spans = payloads(backend.model.events, len(original))
    body, proof = validate_body(asset, original, spans)
    for start, end, event, role in spans:
        vector = np.frombuffer(body[start:end], '<f2').astype(np.float32)
        if not np.isfinite(vector).all():
            raise ValueError('Nonfinite weight')
        event[role] = torch.from_numpy(vector.reshape(16, 16) if role == 'weight' else vector).to(backend.device)
    return proof


def xyxy_record(record):
    x, y, w, h, score, slot = record
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2], score, slot


def mapped(records):
    result = []
    for record in records:
        box, score, slot = xyxy_record(record)
        if slot in SLOTS:
            result.append(dict(kind=SLOTS[slot], score=score / 1000, box_xyxy=box))
    return result


def from_png(file, row):
    import io
    from PIL import Image

    raw = file.read_bytes()
    if sha(raw) != row['png_sha256']:
        raise ValueError(f'PNG mismatch: {row["image_id"]}')
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode != 'RGB' or im.size != (384, 256):
            raise ValueError('Unexpected input image shape')
        chw = b''.join(ch.tobytes() for ch in im.split())
    if sha(chw) != row['input_sha256']:
        raise ValueError(f'Input tensor mismatch: {row["image_id"]}')
    return chw


def infer(backend, entries, raws, batch, output):
    rows, raw_records = [], {}
    total_forward, total_decode = 0., 0.
    for first in range(0, len(entries), batch):
        a = time.perf_counter()
        values = backend.infer_many(raws[first:first + batch])['heads']
        b = time.perf_counter()
        for j, r in enumerate(entries[first:first + batch]):
            result, _ = backend.decode({k: v[j] for k, v in values.items()})
            raw_records[r['image_id']] = result['records']
            rows.append(dict(image_id=r['image_id'], input_sha256=r['input_sha256'],
                             candidates=mapped(result['records'])))
        total_forward += b - a
        total_decode += time.perf_counter() - b
        print(f'{output}: {len(rows)}/{len(entries)} in {total_forward + total_decode:.1f}s', flush=True)
    return rows, raw_records, dict(forward_s=total_forward, decoder_s=total_decode, batch=batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream', 'inputs', 'weights', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--batch', type=int, default=64)
    a = p.parse_args()
    if a.batch < 1:
        p.error('Use a positive batch size')
    if a.output.resolve().is_relative_to(ROOT):
        p.error('Keep runtime artifacts outside the repository')
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / 'scripts' / 'training'))
    import torch
    import numpy as np
    from e7_backend import Backend
    manifest, _, original = load_data('benchmark500')
    rows = manifest['images']
    raw = [from_png(a.inputs / r['png'], r) for r in rows]
    gate_ids = ('fb_0001', 'fb_0171', 'fb_0242', 'fb_0257', 'fb_0379', 'fb_0580', 'fb_0635', 'fb_0694')
    positions = [i for i, r in enumerate(rows) if r['image_id'] in gate_ids]
    gate = [rows[i] for i in positions]; gate_inputs = [raw[i] for i in positions]
    decoder_audit = {}
    model = Backend(a.upstream, 'cuda')
    got, raw_records, _ = infer(model, gate, gate_inputs, len(gate), 'stock parity')
    if all(not r['candidates'] for r in got) or any(original[r['image_id']] != r for r in got):
        raise ValueError('Original runtime packet parity failed')
    proof = dict(revision=REVISION, device=torch.cuda.get_device_name(), torch=torch.__version__,
                 cohort_sha256=manifest['cohort_sha256'], verified_png_and_chw=len(rows),
                 stock_parity_ids=[r['image_id'] for r in gate], variants={})
    for variant in ('v2', 'v3'):
        asset = (a.weights / f'PCNNP744_{variant.upper()}.BIN').read_bytes()
        record = patch_backend(model, asset, variant)
        whole = model.infer_many(gate_inputs)['heads']
        least = len(gate_inputs) - 1
        one = model.infer_many([gate_inputs[least]])['heads']
        if any(not np.array_equal(v[least], one[k][0]) for k, v in whole.items()):
            raise ValueError(f'{variant}: batch and single raw head words differ')
        submissions, packets, timing = infer(model, rows, raw, a.batch, variant)
        by_id = {r['image_id']: r for r in submissions}
        validate_predictions(by_id, manifest)
        if not any(by_id[r['image_id']]['candidates'] != original[r['image_id']]['candidates'] for r in rows):
            raise ValueError('Loaded model did not change any output')
        for j, r in enumerate(gate):
            actual, _ = model.decode({k: v[j] for k, v in whole.items()})
            if actual['records'] != packets[r['image_id']]:
                raise ValueError(f'{variant}: batch decoder parity failed')
        line = lambda r: json.dumps(r, separators=(',', ':'), allow_nan=False) + '\n'
        dest = a.output / f'{variant}.jsonl'
        dest.write_bytes(''.join(line(r) for r in submissions).encode())
        record.update(artifact_sha256=sha(asset), prediction_sha256=sha(dest.read_bytes()),
                      changed_candidate_frames=sum(by_id[k] != original[k] for k in by_id),
                      timing=timing, verified_runtime_frames=len(submissions), raw_batch_parity=True)
        proof['variants'][variant] = record
        (a.output / 'run.json').write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
