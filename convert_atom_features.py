"""Convert tensors built with one atom feature set to another, without re-featurizing.

The 92 columns of the original CGCNN table (atom_init_cgcnn.json) are not a subset of the
113 Crystal-X columns (atom_init.json), so they cannot be obtained by dropping columns.
But every element has a unique row in the Crystal-X table, so each atom's element is
recovered exactly from its stored feature row and the row is replaced by the target
table's row for that element. Neighbor features, neighbor indices, targets and ids are
untouched, so the result is identical to running prepare_data.py with the target table.

    python convert_atom_features.py --src-dir data/mp2018 --dst-dir data/mp2018_cgcnn

The reverse direction is not possible: several elements share a row in the CGCNN table.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch


def load_init(path):
    with open(path) as f:
        d = json.load(f)
    zs = sorted(int(k) for k in d)
    return zs, torch.tensor(np.array([d[str(z)] for z in zs], dtype=np.float32))


def convert(samples, src, dst, zs):
    assert set(src.unique().tolist()) <= {0.0, 1.0}, "source features must be binary"
    assert len(torch.unique(src, dim=0)) == len(src), "source rows are not unique per element"
    sizes = [s[0][0].shape[0] for s in samples]
    af = torch.cat([s[0][0] for s in samples])
    assert af.shape[1] == src.shape[1], f"tensors have {af.shape[1]} features, source init has {src.shape[1]}"
    assert set(af.unique().tolist()) <= {0.0, 1.0}
    # binary rows a, b are equal  <=>  a.b == |a| == |b|
    dots = af @ src.T
    match = (dots == af.sum(1, keepdim=True)) & (dots == src.sum(1)[None])
    assert (match.sum(1) == 1).all(), "some atom rows do not match exactly one element"
    elem = match.float().argmax(1)
    assert torch.equal(src[elem], af)
    new = dst[elem]
    counts = torch.bincount(elem, minlength=len(zs))
    out, start = [], 0
    for s, n in zip(samples, sizes):
        (_, nbr_fea, nbr_idx), target, cif_id = s
        out.append(((new[start:start + n].clone(), nbr_fea, nbr_idx), target, cif_id))
        start += n
    return out, {zs[i]: int(c) for i, c in enumerate(counts) if c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--dst-dir", required=True)
    root = Path(__file__).parent
    ap.add_argument("--src-init", default=str(root / "atom_init.json"),
                    help="atom feature table the source tensors were built with (default: Crystal-X, 113)")
    ap.add_argument("--dst-init", default=str(root / "atom_init_cgcnn.json"),
                    help="atom feature table to convert to (default: CGCNN, 92)")
    args = ap.parse_args()

    zs, src = load_init(args.src_init)
    zs2, dst = load_init(args.dst_init)
    assert zs == zs2, "the two atom_init files cover different elements"
    src_dir, dst_dir = Path(args.src_dir), Path(args.dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    val_is_test = False
    if (src_dir / "val.pt").exists() and (src_dir / "test.pt").exists():
        v = torch.load(src_dir / "val.pt", map_location="cpu", weights_only=False)
        t = torch.load(src_dir / "test.pt", map_location="cpu", weights_only=False)
        vs = v["samples"] if isinstance(v, dict) else v
        ts = t["samples"] if isinstance(t, dict) else t
        val_is_test = len(vs) == len(ts) and all(
            a[2] == b[2] and torch.equal(a[0][0], b[0][0]) and torch.equal(a[0][1], b[0][1])
            and torch.equal(a[0][2], b[0][2]) and torch.equal(a[1], b[1]) for a, b in zip(vs, ts))
        print(f"[convert] val.pt identical to test.pt: {val_is_test}", flush=True)
        del v, t, vs, ts

    for name in ["test", "val", "train"]:
        if name == "val" and val_is_test:
            if (dst_dir / "val.pt").exists():
                os.remove(dst_dir / "val.pt")
            os.link(dst_dir / "test.pt", dst_dir / "val.pt")
            print("[convert] val.pt -> hard link to test.pt", flush=True)
            continue
        payload = torch.load(src_dir / f"{name}.pt", map_location="cpu", weights_only=False)
        is_dict = isinstance(payload, dict)
        samples, counts = convert(payload["samples"] if is_dict else payload, src, dst, zs)
        meta = {**(payload.get("metadata", {}) if is_dict else {}),
                "orig_atom_fea_len": int(dst.shape[1]), "atom_init": Path(args.dst_init).name,
                "atom_features": {"atom_init_cgcnn.json": "cgcnn", "atom_init.json": "crystalx"}.get(
                    Path(args.dst_init).name, "custom"),
                "converted_from": str(src_dir / f"{name}.pt")}
        torch.save({"samples": samples, "metadata": meta}, dst_dir / f"{name}.pt")
        n_atoms = sum(counts.values())
        print(f"[convert] {name}: {len(samples)} crystals, {n_atoms} atoms, {len(counts)} elements, "
              f"{src.shape[1]} -> {dst.shape[1]} features", flush=True)
        del payload, samples


if __name__ == "__main__":
    main()
