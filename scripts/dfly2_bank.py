#!/usr/bin/env python3
"""Quantize a DFly2-B6 drafter's routed experts (EXL3 K2) and BF16 dense matrices (EXL3 K4)
using exllamav3's uncalibrated mul1 EXL3 encoder (same format as ds41d's mtp_bank.py / sero_dense).

Output directory layout:
  dense.bin, dense.json        EXL3 K4 dense matrices (incl. 8-slice wo_a and .h/.e split 2H weights)
  bank-0.bin .. bank-2.bin     EXL3 K2 routed experts (128 records each, identical layout to mtp-k2)
  receipts.json                SHA-256 receipts and relative weight errors
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

H, I = 5120, 2304
ORDER = (('w1', 'gate', (H, I)), ('w3', 'up', (H, I)), ('w2', 'down', (I, H)))
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

SPLIT_2H = (
    'model.mtp_fusion.eh_proj.weight',
    'model.hidden_correction.gate_proj.weight',
    'model.hidden_correction.up_proj.weight',
    'model.hidden_correction.attention.q_in.weight',
    'model.hidden_correction.attention.kv_in.weight',
)

WO_A_NAMES = (
    'model.layers.0.attn.wo_a.weight',
    'model.layers.1.attn.wo_a.weight',
    'model.layers.2.attn.wo_a.weight',
    'model.hidden_correction.attention.wo_a.weight',
)

PLAIN_DENSE = (
    'model.layers.0.attn.wq_a.weight',
    'model.layers.0.attn.wq_b.weight',
    'model.layers.0.attn.wkv.weight',
    'model.layers.0.attn.wo_b.weight',
    'model.layers.0.ffn.shared_experts.w1.weight',
    'model.layers.0.ffn.shared_experts.w3.weight',
    'model.layers.0.ffn.shared_experts.w2.weight',
    'model.layers.1.attn.wq_a.weight',
    'model.layers.1.attn.wq_b.weight',
    'model.layers.1.attn.wkv.weight',
    'model.layers.1.attn.wo_b.weight',
    'model.layers.1.ffn.shared_experts.w1.weight',
    'model.layers.1.ffn.shared_experts.w3.weight',
    'model.layers.1.ffn.shared_experts.w2.weight',
    'model.layers.2.attn.wq_a.weight',
    'model.layers.2.attn.wq_b.weight',
    'model.layers.2.attn.wkv.weight',
    'model.layers.2.attn.wo_b.weight',
    'model.layers.2.ffn.shared_experts.w1.weight',
    'model.layers.2.ffn.shared_experts.w3.weight',
    'model.layers.2.ffn.shared_experts.w2.weight',
    'model.hidden_correction.down_proj.weight',
    'model.hidden_correction.attention.wq_b.weight',
    'model.hidden_correction.attention.wo_b.weight',
)


def expert_layout(bits):
    off, views = 0, {}
    for _, name, (k, n) in ORDER:
        tb = (k // 16) * (n // 16) * 16 * bits * 2
        views[name] = (off, tb)
        views[name + '_scale'] = (off + tb, 2 * (k + n))
        off += tb + 2 * (k + n)
    return views, (off + 4095) // 4096 * 4096


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        idx = self.root / 'model.safetensors.index.json'
        if idx.exists():
            self.where = json.loads(idx.read_text())['weight_map']
        else:
            self.where = None
        self.headers = {}

    def _shard_of(self, name):
        if self.where is not None:
            return self.where[name]
        return 'model.safetensors'

    def meta(self, name):
        shard = self._shard_of(name)
        if shard not in self.headers:
            with open(self.root / shard, 'rb') as f:
                n = struct.unpack('<Q', f.read(8))[0]
                self.headers[shard] = (8 + n, json.loads(f.read(n)))
        base, header = self.headers[shard]
        t = header[name]
        a, b = t['data_offsets']
        return self.root / shard, base + a, b - a, t['dtype'], t['shape']

    def read(self, name):
        path, off, size, dtype, shape = self.meta(name)
        with open(path, 'rb') as f:
            f.seek(off)
            data = f.read(size)
        if len(data) != size:
            raise SystemExit(f'{name}: short read')
        return data, dtype, shape


def bf16_to_f32(raw, shape):
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def mxfp4(ck, base, n, k):
    w, wd, ws = ck.read(base + '.weight')
    s, sd, ss = ck.read(base + '.scale')
    if len(w) != n * k // 2 or len(s) != n * k // 32:
        raise SystemExit(f'{base}: {wd} {ws} / {sd} {ss}, want {n}x{k}')
    b = np.frombuffer(w, dtype=np.uint8).reshape(n, k // 2)
    codes = np.stack([b & 15, b >> 4], axis=-1).reshape(n, k)
    vals = E2M1[codes & 7] * np.where(codes & 8, -1.0, 1.0).astype(np.float32)
    scale = np.ldexp(np.float32(1), np.frombuffer(s, dtype=np.uint8).astype(np.int32) - 127).astype(np.float32)
    return (vals.reshape(n, k // 32, 32) * scale.reshape(n, k // 32, 1)).reshape(n, k)


def make_encoder(device):
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    def encode(w_nk, bits, seed, workdir):
        n, k = w_nk.shape
        if n % 128 != 0 or k % 128 != 0:
            raise SystemExit(f'shape {(n, k)} not multiple of 128')
        weight = torch.from_numpy(np.ascontiguousarray(w_nk.T)).to(device)  # (k, n)
        h_data = {
            'H': torch.zeros(k, k, dtype=torch.float32, device='meta'),
            'packed': False,
            'n': k,
            'first_key': f'dfly2.{seed}',
            'count': 0,
            'finalized': False,
            'num_total': 0,
            'inf_nan': torch.zeros(2, dtype=torch.long, device=device),
            'device': device,
        }
        args = {
            'seed': seed,
            'K': bits,
            'devices': [device],
            'device_ratios': None,
            'apply_out_scales': None,
            'debug_dir': str(workdir / 'debug'),
            'mul1': True,
        }
        weight_q, _, out = quantize_exl3(weight.clone(), h_data, args, True)
        trellis, suh, svh = out['trellis'], out['suh'], out['svh']
        if out.get('mcg') is not None or out.get('mul1') is None:
            raise SystemExit('exllamav3 did not encode with mul1 codebook')
        want = (k // 16, n // 16, 16 * bits)
        if tuple(trellis.shape) != want or trellis.dtype != torch.int16:
            raise SystemExit(f'trellis {tuple(trellis.shape)} {trellis.dtype}, want {want} int16')
        err = None
        if weight_q is not None and tuple(weight_q.shape) == tuple(weight.shape):
            err = float(torch.linalg.norm(weight_q.float() - weight) / torch.linalg.norm(weight))
        tb = trellis.contiguous().cpu().numpy().astype('<i2').tobytes()
        sb = suh.cpu().numpy().astype('<f2').tobytes() + svh.cpu().numpy().astype('<f2').tobytes()
        return tb, sb, err

    return encode


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(64 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_receipts(out):
    p = out / 'receipts.json'
    return json.loads(p.read_text()) if p.exists() else {}


def save_receipts(out, r):
    tmp = out / 'receipts.json.partial'
    tmp.write_text(json.dumps(r, indent=1) + '\n')
    os.replace(tmp, out / 'receipts.json')


def quantize_dense(out, ck, encode, dense_bits, r):
    dpath = out / 'dense.bin'
    jpath = out / 'dense.json'
    rx = r.get('dense')
    if (rx and dpath.exists() and jpath.exists() and rx.get('bits') == dense_bits
            and os.stat(dpath).st_size == rx.get('bytes') and os.stat(dpath).st_mtime_ns == rx.get('mtime_ns')):
        print(f'dense (K{dense_bits}): kept (receipt matches)', flush=True)
        return

    tasks = []  # (logical_name, np.ndarray [n, k])
    for name in PLAIN_DENSE:
        raw, dt, shp = ck.read(name)
        assert dt == 'BF16'
        tasks.append((name, bf16_to_f32(raw, shp)))
    for name in SPLIT_2H:
        raw, dt, shp = ck.read(name)
        assert dt == 'BF16' and shp[1] == 2 * H
        w = bf16_to_f32(raw, shp)
        tasks.append((name + '.h', np.ascontiguousarray(w[:, :H])))
        tasks.append((name + '.e', np.ascontiguousarray(w[:, H:])))
    for name in WO_A_NAMES:
        raw, dt, shp = ck.read(name)
        assert dt == 'BF16' and tuple(shp) == (8192, 4096)
        w = bf16_to_f32(raw, shp)
        for g in range(8):
            tasks.append((f'{name}.slice.{g}', np.ascontiguousarray(w[g * 1024:(g + 1) * 1024, :])))

    part = out / 'dense.bin.partial'
    entries = []
    errs = []
    t0 = time.time()
    off = 0
    with open(part, 'wb') as f:
        for idx, (name, w) in enumerate(tasks):
            n, k = w.shape
            tb, sb, err = encode(w, dense_bits, 90000 + idx, out)
            # 16-byte align each trellis and scale block
            t_off = off
            f.write(tb)
            off += len(tb)
            pad1 = (16 - (off % 16)) % 16
            if pad1:
                f.write(bytes(pad1))
                off += pad1
            s_off = off
            f.write(sb)
            off += len(sb)
            pad2 = (16 - (off % 16)) % 16
            if pad2:
                f.write(bytes(pad2))
                off += pad2
            entries.append({
                'name': name,
                'n': int(n),
                'k': int(k),
                'bits': int(dense_bits),
                'trellis_off': t_off,
                'trellis_bytes': len(tb),
                'scale_off': s_off,
                'scale_bytes': len(sb),
            })
            if err is not None:
                errs.append(err)
            if (idx + 1) % 10 == 0 or idx + 1 == len(tasks):
                print(f'dense K{dense_bits}: {idx + 1}/{len(tasks)} ({name} err={err:.4f}), {time.time() - t0:.0f}s', flush=True)
    os.replace(part, dpath)
    jtmp = out / 'dense.json.partial'
    jtmp.write_text(json.dumps({'version': 1, 'bits': dense_bits, 'bytes': off, 'tensors': entries}, indent=1) + '\n')
    os.replace(jtmp, jpath)
    st = os.stat(dpath)
    r['dense'] = {
        'file': dpath.name,
        'bytes': st.st_size,
        'sha256': sha256(dpath),
        'mtime_ns': st.st_mtime_ns,
        'bits': dense_bits,
        'tensors': len(entries),
        'mean_relative_error': float(np.mean(errs)) if errs else None,
        'written': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    save_receipts(out, r)
    print(f'dense K{dense_bits}: done, {st.st_size / 1e6:.1f} MB, mean rel err {r["dense"]["mean_relative_error"]:.4f}', flush=True)


def quantize_experts(out, ck, encode, exp_bits, r):
    views, rec = expert_layout(exp_bits)
    t0 = time.time()
    for layer in (0, 1, 2):
        path = out / f'bank-{layer}.bin'
        rx = r.get(str(layer))
        if (rx and path.exists() and rx.get('bits') == exp_bits
                and os.stat(path).st_size == 128 * rec and os.stat(path).st_mtime_ns == rx.get('mtime_ns')):
            print(f'experts layer {layer} (K{exp_bits}): kept (receipt matches)', flush=True)
            continue
        part = out / f'bank-{layer}.bin.partial'
        errs = []
        with open(part, 'wb') as f:
            for e in range(128):
                record = bytearray()
                for j, (w, name, (k, n)) in enumerate(ORDER):
                    assert len(record) == views[name][0]
                    tb, sb, err = encode(
                        mxfp4(ck, f'model.layers.{layer}.ffn.experts.{e}.{w}', n, k),
                        exp_bits, (layer * 128 + e) * 3 + j + 1, out
                    )
                    assert len(tb) == views[name][1] and len(sb) == views[name + '_scale'][1]
                    record += tb + sb
                    if err is not None:
                        errs.append(err)
                record += bytes(rec - len(record))
                f.write(record)
                if e % 16 == 15:
                    print(f'experts layer {layer} K{exp_bits}: {e + 1}/128, {time.time() - t0:.0f}s', flush=True)
        os.replace(part, path)
        st = os.stat(path)
        r[str(layer)] = {
            'file': path.name,
            'bytes': st.st_size,
            'sha256': sha256(path),
            'mtime_ns': st.st_mtime_ns,
            'bits': exp_bits,
            'record_bytes': rec,
            'mean_relative_error': float(np.mean(errs)) if errs else None,
            'written': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        }
        save_receipts(out, r)
        print(f'experts layer {layer} K{exp_bits}: done, mean rel err {r[str(layer)]["mean_relative_error"]:.4f}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--expert-k', type=int, choices=(2, 3, 4), default=2)
    ap.add_argument('--dense-k', type=int, choices=(3, 4, 5), default=4)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ck = Checkpoint(a.weights)
    encode = make_encoder(a.device)
    r = load_receipts(a.out)
    quantize_dense(a.out, ck, encode, a.dense_k, r)
    quantize_experts(a.out, ck, encode, a.expert_k, r)
    tot = sum((a.out / r[k]['file']).stat().st_size for k in ('dense', '0', '1', '2'))
    print(f'DFly2 EXL3 bank complete: {a.out.resolve()} ({tot / 1e9:.2f} GB total: dense K{a.dense_k} + experts K{a.expert_k})', flush=True)


if __name__ == '__main__':
    sys.exit(main())
