"""CPU-only structural & stage-wise Frobenius/erank auditor for Anima and SDXL style LoRAs."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import safe_open


def _classify(dk: str, arch: str) -> tuple[str, str]:
    if arch == "anima":
        if "lora_te" in dk:
            return "TE", "Qwen3_TE"
        if "llm_adapter" in dk:
            return "Adapter", "LLM_Adapter"
        m = re.search(r"blocks_(\d+)_", dk)
        b = int(m.group(1)) if m else -1
        stage = "Early(0-8)" if 0 <= b <= 8 else ("Mid(9-18)" if 9 <= b <= 18 else ("Late(19-27)" if b >= 19 else "Other"))
        kind = "MLP" if "mlp" in dk else ("SelfAttn" if "self_attn" in dk else ("CrossAttn" if "cross_attn" in dk else "Other"))
        return stage, kind
    else:
        if "lora_te1" in dk:
            return "TE", "CLIP_L"
        if "lora_te2" in dk:
            return "TE", "OpenCLIP_G"
        if "down_blocks" in dk or "input_blocks" in dk:
            return "Early(Down)", "UNet"
        if "mid_block" in dk or "middle_block" in dk:
            return "Mid", "UNet"
        if "up_blocks" in dk or "output_blocks" in dk:
            return "Late(Up)", "UNet"
        return "Other", "UNet"


def audit_weight(path: Path) -> dict:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        key_set = set(keys)
        down_keys = [k for k in keys if k.endswith(".lora_down.weight")]
        if not down_keys:
            raise ValueError("No LoRA down projections found")
        family = meta.get("ss_base_model_version", "").lower()
        sdxl = any(re.search(r"_(?:down_blocks|up_blocks|mid_block|input_blocks|output_blocks)_", k)
                   for k in down_keys)
        anima = any(re.search(r"^lora_unet_(?:blocks_[0-9]+_|llm_adapter_)", k) for k in down_keys)
        if "anima" in family:
            arch = "anima"
        elif "sdxl" in family or sdxl:
            arch = "sdxl"
        elif anima:
            arch = "anima"
        else:
            raise ValueError("Unknown architecture. Expected Anima or SDXL projections.")
        mlp_ranks = []

        by_stage = collections.defaultdict(list)
        by_kind = collections.defaultdict(list)
        nan_inf = 0
        all_mods = []

        for dk in down_keys:
            uk = dk.replace(".lora_down.weight", ".lora_up.weight")
            ak = dk.replace(".lora_down.weight", ".alpha")
            d = f.get_tensor(dk).float()
            u = f.get_tensor(uk).float()
            alpha = float(f.get_tensor(ak).item()) if ak in key_set else float(d.shape[0])
            scale = alpha / d.shape[0]
            if not (math.isfinite(alpha) and torch.isfinite(d).all() and torch.isfinite(u).all()):
                nan_inf += 1
                continue
            # Flatten Conv2d if present
            if d.ndim == 4:
                d2 = d.flatten(1)
                u2 = u.flatten(1)
            else:
                d2, u2 = d, u
            frob = math.sqrt(max(0.0, float(((u2.T @ u2) * (d2 @ d2.T)).sum().item()))) * scale
            _, rd = torch.linalg.qr(d2.T)
            _, ru = torch.linalg.qr(u2)
            s = torch.linalg.svdvals(ru @ rd.T) * scale
            s2 = s * s
            p = s2 / (s2.sum() + 1e-12)
            erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
            stage, kind = _classify(dk, arch)
            if kind == "MLP":
                mlp_ranks.append(d.shape[0])
            rec = (frob, erank, float(s[0]), dk.replace(".lora_down.weight", ""))
            by_stage[stage].append(rec)
            by_kind[kind].append(rec)
            all_mods.append(rec)

    def summarize(items):
        frobs = [x[0] for x in items]
        eranks = [x[1] for x in items]
        return {
            "n": len(items),
            "frob_mean": round(sum(frobs) / len(frobs), 4),
            "frob_max": round(max(frobs), 4),
            "erank_mean": round(sum(eranks) / len(eranks), 1),
        }

    stages = {k: summarize(v) for k, v in sorted(by_stage.items())}
    kinds = {k: summarize(v) for k, v in sorted(by_kind.items())}

    early_key = "Early(0-8)" if arch == "anima" else "Early(Down)"
    late_key = "Late(19-27)" if arch == "anima" else "Late(Up)"
    early_late_ratio = None
    if early_key in stages and late_key in stages and stages[late_key]["frob_mean"] > 0:
        early_late_ratio = round(stages[early_key]["frob_mean"] / stages[late_key]["frob_mean"], 3)

    warnings = []
    if nan_inf:
        warnings.append(f"Detected {nan_inf} NaN/Inf modules - weight is corrupted.")
    if early_late_ratio is not None and early_late_ratio >= 1.05:
        warnings.append(
            f"Early/Late Frobenius ratio is {early_late_ratio:.2f} (>=1.05): early layout/pose blocks exceed late style blocks (high viewpoint hijack risk)."
        )
    # Use the actual projection rank. Effective rank measures the spectrum.
    mlp_warn = 1.45 if mlp_ranks and min(mlp_ranks) >= 64 else 0.95
    if arch == "anima" and "MLP" in kinds and kinds["MLP"]["frob_max"] > mlp_warn:
        warnings.append(
            f"Anima MLP max ||dW||_F is {kinds['MLP']['frob_max']:.3f} (>{mlp_warn:.2f}): risk of over-cooked / painterly drift; test an earlier epoch or lower inference weight."
        )
    if "LLM_Adapter" in kinds and kinds["LLM_Adapter"]["frob_mean"] > 0.45:
        warnings.append(
            f"LLM_Adapter mean ||dW||_F is {kinds['LLM_Adapter']['frob_mean']:.3f} (>0.45): adapter may be over-binding non-style priors."
        )
    if "Qwen3_TE" in kinds and kinds["Qwen3_TE"]["frob_mean"] > 0.12:
        warnings.append(
            f"Qwen3_TE mean ||dW||_F is {kinds['Qwen3_TE']['frob_mean']:.3f} (>0.12): trigger may be absorbing non-style priors."
        )

    return {
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "arch": arch,
        "modules": len(down_keys),
        "nan_inf": nan_inf,
        "early_late_ratio": early_late_ratio,
        "stages": stages,
        "kinds": kinds,
        "top5": [
            {"module": m, "frob": round(f, 4), "erank": round(e, 1), "s0": round(s0, 4)}
            for f, e, s0, m in sorted(all_mods, key=lambda x: x[0], reverse=True)[:5]
        ],
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Anima or SDXL style LoRA weights (CPU-only).")
    ap.add_argument("weight", type=Path, help="Path to .safetensors LoRA")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    res = audit_weight(args.weight.resolve())
    print(f"Weight: {res['file']}  (arch={res['arch']}, modules={res['modules']}, NaN/Inf={res['nan_inf']})")
    if res["early_late_ratio"] is not None:
        print(f"  Early/Late ratio : {res['early_late_ratio']:.3f}  (diagnostic only; verify viewpoint control visually)")
    print("  By stage:")
    for k, v in res["stages"].items():
        print(f"    {k:14s}: n={v['n']:3d} | frob mean={v['frob_mean']:.4f} max={v['frob_max']:.4f} | erank={v['erank_mean']:.1f}")
    print("  By kind:")
    for k, v in res["kinds"].items():
        print(f"    {k:14s}: n={v['n']:3d} | frob mean={v['frob_mean']:.4f} max={v['frob_max']:.4f} | erank={v['erank_mean']:.1f}")
    if res["warnings"]:
        print("  Warnings:")
        for w in res["warnings"]:
            print(f"    - {w}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if res["nan_inf"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
