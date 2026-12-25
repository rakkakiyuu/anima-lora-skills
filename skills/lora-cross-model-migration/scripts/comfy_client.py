"""Minimal, stdlib-only ComfyUI HTTP client and SDXL / Anima workflow builder."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Iterable


class ComfyError(RuntimeError):
    """Raised when ComfyUI is unreachable or returns a validation/execution error."""


@dataclass(frozen=True)
class Lora:
    name: str
    strength_model: float = 0.8
    strength_clip: float = 0.8


def _format_validation_error(response: dict) -> str:
    parts: list[str] = []
    node_errors = response.get("node_errors")
    if isinstance(node_errors, dict):
        for node_id, detail in node_errors.items():
            if not isinstance(detail, dict):
                continue
            class_type = str(detail.get("class_type") or f"#{node_id}")
            errors = detail.get("errors")
            if isinstance(errors, list) and errors:
                for item in errors[:3]:
                    if not isinstance(item, dict):
                        continue
                    msg = str(item.get("message") or "").strip()
                    extra = str(item.get("details") or "").strip()
                    piece = f"{msg} ({extra})" if (msg and extra) else (msg or extra)
                    if piece:
                        parts.append(f"{class_type}: {piece}")
            elif detail.get("message"):
                parts.append(f"{class_type}: {detail['message']}")
    top = response.get("error")
    if not parts and isinstance(top, dict):
        msg = str(top.get("message") or "").strip()
        extra = str(top.get("details") or "").strip()
        if msg or extra:
            parts.append(f"{msg} ({extra})" if (msg and extra) else (msg or extra))
    elif not parts and top:
        parts.append(str(top).strip())
    return "; ".join(parts[:3]) if parts else str(response)[:400]


def _format_execution_error(status: dict) -> str:
    messages = status.get("messages")
    if isinstance(messages, list):
        for entry in reversed(messages):
            if not (isinstance(entry, (list, tuple)) and len(entry) >= 2):
                continue
            kind, payload = entry[0], entry[1]
            if kind == "execution_error" and isinstance(payload, dict):
                node = str(payload.get("node_type") or payload.get("node_id") or "").strip()
                exc_type = str(payload.get("exception_type") or "").strip()
                exc_msg = str(payload.get("exception_message") or "").strip()
                first_line = next((line.strip() for line in exc_msg.splitlines() if line.strip()), "")
                if node and first_line:
                    return f"{node} ({exc_type}): {first_line}" if exc_type else f"{node}: {first_line}"
                if first_line:
                    return f"{exc_type}: {first_line}" if exc_type else first_line
                if node or exc_type:
                    return f"{node} ({exc_type})" if (node and exc_type) else (node or exc_type)
            if kind == "execution_interrupted":
                return "execution interrupted"
    status_str = str(status.get("status_str") or "").strip()
    return f"status={status_str}" if status_str else "unknown execution error"


class ComfyBackend:
    """Thin HTTP client for a local ComfyUI server (always bypasses system proxies)."""

    def __init__(self, port: int = 18281, host: str = "127.0.0.1"):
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
            raw = exc.read(8192).decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                reason = _format_validation_error(parsed) if isinstance(parsed, dict) else raw
            except ValueError:
                reason = raw or str(exc)
            raise ComfyError(f"ComfyUI HTTP {exc.code} ({path}): {reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ComfyError(f"ComfyUI request failed ({path}): {exc}") from exc

    def status(self) -> dict:
        return json.loads(self._req("/system_stats", timeout=5.0))

    def submit(self, graph: dict, client_id: str) -> str:
        payload = json.dumps({"prompt": graph, "client_id": client_id}).encode("utf-8")
        res = json.loads(self._req("/prompt", data=payload, timeout=30.0))
        prompt_id = res.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id or res.get("node_errors"):
            raise ComfyError(f"Workflow validation failed: {_format_validation_error(res)}")
        return prompt_id

    def wait_image(self, prompt_id: str, save_node: str, timeout: float = 420.0) -> bytes:
        deadline = time.monotonic() + timeout
        route = f"/history/{urllib.parse.quote(prompt_id, safe='')}"
        while time.monotonic() < deadline:
            hist = json.loads(self._req(route, timeout=15.0))
            entry = hist.get(prompt_id)
            if entry:
                status = entry.get("status", {})
                status_str = status.get("status_str")
                completed = bool(status.get("completed"))
                if status_str == "error" or (completed and status_str != "success"):
                    raise ComfyError(f"ComfyUI execution failed: {_format_execution_error(status)}")
                outputs = entry.get("outputs", {})
                node_out = outputs.get(str(save_node), {})
                images = node_out.get("images") or []
                if images:
                    img = images[0]
                    qs = urllib.parse.urlencode(
                        {
                            "filename": img["filename"],
                            "subfolder": img.get("subfolder", ""),
                            "type": img.get("type", "output"),
                        }
                    )
                    return self._req(f"/view?{qs}", timeout=60.0)
                if completed:
                    raise ComfyError(f"ComfyUI completed without output images for node {save_node}")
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
    anima_prefix: str = "",
) -> tuple[dict, str]:
    """Build a ComfyUI API workflow graph for SDXL/Illustrious or Anima."""
    if width <= 0 or height <= 0 or width % 8 != 0 or height % 8 != 0:
        raise ValueError(f"Dimensions must be positive multiples of 8, got {width}x{height}")

    graph: dict[str, dict] = {}
    nid = 1

    def add(class_type: str, inputs: dict) -> str:
        nonlocal nid
        key = str(nid)
        nid += 1
        graph[key] = {"class_type": class_type, "inputs": inputs}
        return key

    if architecture == "sdxl":
        ckpt = add("CheckpointLoaderSimple", {"ckpt_name": checkpoint})
        model_ref, clip_ref, vae_ref = [ckpt, 0], [ckpt, 1], [ckpt, 2]
        pos_text, neg_text = prompt, negative
    elif architecture == "anima":
        unet = add("UNETLoader", {"unet_name": checkpoint, "weight_dtype": "default"})
        ms = add("ModelSamplingAuraFlow", {"model": [unet, 0], "shift": 3.0})
        clip = add(
            "CLIPLoader",
            {"clip_name": anima_clip, "type": "stable_diffusion", "device": "default"},
        )
        vae = add("VAELoader", {"vae_name": anima_vae})
        model_ref, clip_ref, vae_ref = [ms, 0], [clip, 0], [vae, 0]
        pos_text = (anima_prefix + prompt) if (anima_prefix and not prompt.startswith(anima_prefix)) else prompt
        neg_text = (anima_prefix + negative) if (anima_prefix and not negative.startswith(anima_prefix)) else negative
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

    pos = add("CLIPTextEncode", {"clip": clip_ref, "text": pos_text})
    neg = add("CLIPTextEncode", {"clip": clip_ref, "text": neg_text})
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
    save = add("SaveImage", {"images": [dec, 0], "filename_prefix": "migration"})
    return graph, save
