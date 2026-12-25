"""Minimal stdlib-only ComfyUI HTTP client and SDXL / Anima workflow builder."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Iterable


class ComfyError(RuntimeError):
    """Raised when ComfyUI is unreachable or returns a workflow error."""


@dataclass(frozen=True)
class Lora:
    name: str
    strength_model: float = 0.8
    strength_clip: float = 0.8


class ComfyBackend:
    """Thin HTTP client for a local ComfyUI server (always bypasses system proxies)."""

    def __init__(self, port: int = 18282, host: str = "127.0.0.1"):
        self.base = f"http://{host}:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _req(self, path: str, data: bytes | None = None, timeout: float = 30.0) -> bytes:
        req = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", errors="replace")
            raise ComfyError(f"ComfyUI HTTP {exc.code} ({path}): {body[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ComfyError(f"ComfyUI request failed ({path}): {exc}") from exc

    def status(self) -> dict:
        return json.loads(self._req("/system_stats", timeout=5.0))

    def submit(self, graph: dict, client_id: str) -> str:
        payload = json.dumps({"prompt": graph, "client_id": client_id}).encode("utf-8")
        res = json.loads(self._req("/prompt", data=payload, timeout=30.0))
        pid = res.get("prompt_id")
        if not isinstance(pid, str) or not pid or res.get("node_errors"):
            raise ComfyError(f"Workflow validation failed: {str(res)[:400]}")
        return pid

    def wait_image(self, prompt_id: str, save_node: str, timeout: float = 420.0) -> bytes:
        deadline = time.monotonic() + timeout
        route = f"/history/{urllib.parse.quote(prompt_id, safe='')}"
        while time.monotonic() < deadline:
            hist = json.loads(self._req(route, timeout=15.0))
            entry = hist.get(prompt_id)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError(f"ComfyUI execution failed: {str(status)[:300]}")
                imgs = (entry.get("outputs", {}).get(str(save_node), {}) or {}).get("images") or []
                if imgs:
                    img = imgs[0]
                    qs = urllib.parse.urlencode(
                        {"filename": img["filename"], "subfolder": img.get("subfolder", ""), "type": img.get("type", "output")}
                    )
                    return self._req(f"/view?{qs}", timeout=60.0)
                if status.get("completed"):
                    raise ComfyError("ComfyUI completed without output images")
            time.sleep(0.5)
        raise TimeoutError(f"ComfyUI job {prompt_id} timed out after {timeout}s")


def txt2img(
    *,
    architecture: str,
    checkpoint: str,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    steps: int = 24,
    cfg: float = 4.0,
    sampler: str = "euler_ancestral",
    scheduler: str = "simple",
    loras: Iterable[Lora] = (),
    anima_clip: str = "qwen_3_06b_base.safetensors",
    anima_vae: str = "qwen_image_vae.safetensors",
) -> tuple[dict, str]:
    graph: dict[str, dict] = {}
    nid = 1

    def add(class_type: str, inputs: dict) -> str:
        nonlocal nid
        k = str(nid)
        nid += 1
        graph[k] = {"class_type": class_type, "inputs": inputs}
        return k

    if architecture == "sdxl":
        ckpt = add("CheckpointLoaderSimple", {"ckpt_name": checkpoint})
        model_ref, clip_ref, vae_ref = [ckpt, 0], [ckpt, 1], [ckpt, 2]
    elif architecture == "anima":
        unet = add("UNETLoader", {"unet_name": checkpoint, "weight_dtype": "default"})
        ms = add("ModelSamplingAuraFlow", {"model": [unet, 0], "shift": 3.0})
        clip = add("CLIPLoader", {"clip_name": anima_clip, "type": "stable_diffusion", "device": "default"})
        vae = add("VAELoader", {"vae_name": anima_vae})
        model_ref, clip_ref, vae_ref = [ms, 0], [clip, 0], [vae, 0]
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    for lora in loras:
        node = add(
            "LoraLoader",
            {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora.name,
                "strength_model": float(lora.strength_model),
                "strength_clip": float(lora.strength_clip),
            },
        )
        model_ref, clip_ref = [node, 0], [node, 1]

    pos = add("CLIPTextEncode", {"clip": clip_ref, "text": prompt})
    neg = add("CLIPTextEncode", {"clip": clip_ref, "text": negative})
    lat = add("EmptyLatentImage", {"width": int(width), "height": int(height), "batch_size": 1})
    samp = add(
        "KSampler",
        {
            "model": model_ref,
            "positive": [pos, 0],
            "negative": [neg, 0],
            "latent_image": [lat, 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler,
            "scheduler": scheduler,
            "denoise": 1.0,
        },
    )
    dec = add("VAEDecode", {"samples": [samp, 0], "vae": vae_ref})
    save = add("SaveImage", {"images": [dec, 0], "filename_prefix": "style_eval"})
    return graph, save
