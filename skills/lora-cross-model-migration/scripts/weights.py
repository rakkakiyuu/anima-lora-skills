"""Audit trained Pure-DiT Anima LoRA weights: architecture, finiteness, effective energy SUM(EFF^2), norms, and SHA-256."""
import hashlib
import json
import pathlib
import struct
import sys
import numpy as np


def read_header(path: pathlib.Path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), n + 8


def load_tensor_f32(raw: bytes, off: int, info: dict) -> np.ndarray:
    i, j = info["data_offsets"]
    dtype = info["dtype"]
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype="<u2", count=(j - i) // 2, offset=off + i).astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])
    dt = {"F16": "<f2", "F32": "<f4"}[dtype]
    itemsize = 2 if dtype == "F16" else 4
    return np.frombuffer(raw, dtype=dt, count=(j - i) // itemsize, offset=off + i).astype(np.float32).reshape(info["shape"])


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: weights.py <run_dir>")
    root = pathlib.Path(sys.argv[1]).resolve()
    files = sorted((root / "weights").glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors found in {root / 'weights'}")

    num_groups = 1
    groups_path = root / "groups.json"
    if groups_path.is_file():
        gdoc = json.loads(groups_path.read_text(encoding="utf-8-sig"))
        if isinstance(gdoc.get("groups"), list) and gdoc["groups"]:
            num_groups = len(gdoc["groups"])

    audit = []
    for f in files:
        hdr, off = read_header(f)
        raw = f.read_bytes()
        meta = hdr.pop("__metadata__", {})
        if meta.get("ss_base_model_version") != "anima":
            raise ValueError(f"{f.name}: ss_base_model_version != anima")

        keys = list(hdr.keys())
        te_keys = [k for k in keys if k.startswith("lora_te")]
        adapter_keys = [k for k in keys if "llm_adapter" in k]
        if te_keys or adapter_keys:
            raise ValueError(f"{f.name}: expected Pure DiT only, found {len(te_keys)} TE and {len(adapter_keys)} adapter keys")

        up_keys = sorted(k for k in keys if k.endswith(".lora_up.weight"))
        if len(up_keys) != 280:
            raise ValueError(f"{f.name}: expected 280 DiT LoRA modules, found {len(up_keys)}")

        max_up = 0.0
        fnorms = []
        eff_norms = []
        for k, info in hdr.items():
            vals = load_tensor_f32(raw, off, info)
            if not np.isfinite(vals).all():
                raise ValueError(f"{f.name}: non-finite values in {k}")
            if k.endswith(".lora_up.weight"):
                m = float(np.max(np.abs(vals)))
                if m > max_up:
                    max_up = m
                fnorms.append(float(np.linalg.norm(vals)))

        for uk in up_keys:
            pre = uk[:-len(".lora_up.weight")]
            up = load_tensor_f32(raw, off, hdr[uk])
            dn = load_tensor_f32(raw, off, hdr[pre + ".lora_down.weight"])
            r = dn.shape[0]
            ak = pre + ".alpha"
            alpha = float(load_tensor_f32(raw, off, hdr[ak]).flat[0]) if ak in hdr else float(r)
            scale = alpha / r
            eff = scale * float(np.sqrt(max(0.0, np.trace((up.T @ up) @ (dn @ dn.T)))))
            eff_norms.append(eff)

        sum_eff2 = float(sum(x * x for x in eff_norms))
        eff2_per_group = sum_eff2 / num_groups
        min_eff2_per_group = 1.5
        status = "OK"
        if max_up > 0.035:
            status = "HIGH_PEAK"
        elif eff2_per_group < min_eff2_per_group:
            status = "LOW_ENERGY"
        row = {
            "file": f.name,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "steps": int(meta.get("ss_steps", 0)),
            "modules": len(up_keys),
            "dim": meta.get("ss_network_dim"),
            "alpha": meta.get("ss_network_alpha"),
            "finite": True,
            "mean_fnorm": round(float(np.mean(fnorms)), 4),
            "sum_eff2": round(sum_eff2, 2),
            "eff2_per_group": round(eff2_per_group, 2),
            "max_up": round(max_up, 4),
            "status": status,
            "diagnostic_only": True,
        }
        print(
            f"{row['file']:<36} steps={row['steps']:>4} mod={row['modules']} "
            f"sum_eff2={row['sum_eff2']:>6.2f} ({row['eff2_per_group']:.2f}/g) "
            f"mean_fnorm={row['mean_fnorm']:.4f} max_up={row['max_up']:.4f} [{status}]"
        )
        audit.append(row)

    (root / "weights.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Audited {len(audit)} weights -> {root / 'weights.json'}")


if __name__ == "__main__":
    main()
