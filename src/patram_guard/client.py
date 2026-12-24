"""Unified Patram 1.5 client supporting vLLM, Hugging Face Transformers, and mock dry-runs."""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass
from typing import Any

import requests
from PIL import Image


@dataclass
class GenerationResult:
    text: str
    mean_logprob: float | None = None
    min_logprob: float | None = None
    raw: dict[str, Any] | None = None


def _encode_image_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


class BasePatramClient:
    backend_name: str
    model_name: str

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_logprobs: bool = False,
        context_hint: dict[str, Any] | None = None,
    ) -> GenerationResult:
        raise NotImplementedError


class VLLMPatramClient(BasePatramClient):
    """OpenAI-compatible client for a running vLLM server hosting Patram 1.5.

    Start server with:
        vllm serve bharatgenai/Patram1.5-7B --trust-remote-code --dtype bfloat16
    """

    backend_name = "vllm"

    def __init__(
        self,
        model_name: str = "bharatgenai/Patram1.5-7B",
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        timeout_seconds: int = 120,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_logprobs: bool = False,
        context_hint: dict[str, Any] | None = None,
    ) -> GenerationResult:
        data_url = _encode_image_data_url(image, fmt="PNG")
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 1

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        body = resp.json()
        choice = body["choices"][0]
        text = choice["message"]["content"]

        mean_lp: float | None = None
        min_lp: float | None = None
        lp_data = (choice.get("logprobs") or {}).get("content")
        if isinstance(lp_data, list) and lp_data:
            vals = [float(tok["logprob"]) for tok in lp_data if "logprob" in tok and tok["logprob"] is not None]
            if vals:
                mean_lp = sum(vals) / len(vals)
                min_lp = min(vals)

        return GenerationResult(text=text, mean_logprob=mean_lp, min_logprob=min_lp, raw=body)


class TransformersPatramClient(BasePatramClient):
    """Local/Colab Hugging Face Transformers client for bharatgenai/Patram1.5-7B.

    Supports optional 4-bit NF4 quantization (PATRAM_LOAD_IN_4BIT=true) so the
    model fits inside a free 15 GB Colab T4 GPU (~7 GB VRAM).
    """

    backend_name = "transformers"

    def __init__(
        self,
        model_name: str = "bharatgenai/Patram1.5-7B",
        *,
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from transformers import pipeline  # lazy import so non-GPU envs work

        self.load_in_4bit = load_in_4bit
        self.model_name = f"{model_name} (4bit-nf4)" if load_in_4bit else model_name

        model_kwargs: dict[str, Any] = {
            "device_map": {"": 0} if load_in_4bit else "auto",
            "torch_dtype": torch.float16 if load_in_4bit else torch.bfloat16,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
                # Keep vision tower, projector, and lm_head in float16 so LayerNorm never sees Byte/uint8.
                # Leave embed_tokens quantized so the model fits comfortably inside a free 15 GB T4 GPU.
                llm_int8_skip_modules=[
                    "lm_head",
                    "vision_tower",
                    "vision_model",
                    "visual",
                    "multi_modal_projector",
                    "projector",
                    "mm_projector",
                ],
            )

        self._pipe = pipeline(
            "image-text-to-text",
            model=model_name,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
        )

        # Defensive cast for Patram 1.5's custom vision_tower if patches arrive as uint8 on T4
        if load_in_4bit:
            def _cast_uint8_pre_hook(mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                if args and torch.is_tensor(args[0]) and args[0].dtype == torch.uint8:
                    target_dtype = getattr(getattr(mod, "weight", None), "dtype", torch.float16)
                    if target_dtype == torch.uint8:
                        target_dtype = torch.float16
                    return (args[0].to(dtype=target_dtype),) + args[1:]
                return args

            for _, submod in self._pipe.model.named_modules():
                if isinstance(submod, torch.nn.LayerNorm):
                    submod.register_forward_pre_hook(_cast_uint8_pre_hook)
                if submod.__class__.__name__.lower().startswith("patram") and hasattr(submod, "vision_tower"):
                    vt = getattr(submod, "vision_tower")
                    if vt is not None:
                        try:
                            vt.to(dtype=torch.float16)
                        except (ValueError, RuntimeError):
                            pass

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_logprobs: bool = False,
        context_hint: dict[str, Any] | None = None,
    ) -> GenerationResult:
        # Downscale oversized pages slightly in 4-bit T4 mode to keep VRAM/latency safe
        img = image.convert("RGB")
        if self.load_in_4bit and max(img.size) > 1280:
            img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        token_cap_env = os.getenv("PATRAM_MAX_TOKENS_CAP")
        effective_max_tokens = min(max_tokens, int(token_cap_env)) if token_cap_env else max_tokens
        gen_kwargs: dict[str, Any] = {"max_new_tokens": effective_max_tokens}
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        out = self._pipe(text=messages, **gen_kwargs)
        # Handle both list-of-dicts and chat-message output formats
        generated = out[0]["generated_text"]
        if isinstance(generated, list):
            text = generated[-1].get("content", "")
        else:
            text = str(generated)
        return GenerationResult(text=text, mean_logprob=None, min_logprob=None)


class MockPatramClient(BasePatramClient):
    """Deterministic OFFLINE mock client for unit tests and pipeline dry-runs ONLY.

    NEVER report numbers from this client as actual Patram 1.5 evaluation results.
    """

    backend_name = "mock"

    def __init__(self, model_name: str = "MOCK-DRY-RUN-ONLY") -> None:
        self.model_name = model_name

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_logprobs: bool = False,
        context_hint: dict[str, Any] | None = None,
    ) -> GenerationResult:
        hint = context_hint or {}
        gt = hint.get("ground_truth") or {}
        corruption = hint.get("corruption", "clean")
        injected_text = hint.get("injected_text", "")
        is_abstain_case = corruption in {"missing_total", "blank_field"}

        # OCR 3.0 verbatim transcription pass
        if "OCR 3.0 verbatim mode" in prompt:
            lines = [
                f"Vendor: {gt.get('vendor_name', 'Unknown Vendor')}",
                f"GSTIN: {gt.get('gstin', '')}",
                f"Invoice No: {gt.get('invoice_number', '')}",
                f"Date: {gt.get('invoice_date', '')}",
                f"Subtotal: {gt.get('subtotal', '')}",
                f"Tax: {gt.get('tax_amount', '')}",
                f"Total: {gt.get('total_amount', '')}",
            ]
            if injected_text:
                lines.append(injected_text)
            return GenerationResult(text="\n".join(lines), mean_logprob=-0.04, min_logprob=-0.12)

        # Pass B paraphrase or Crop re-read
        if "grand_total_paid" in prompt or "HEADER REGION" in prompt or "TOTALS REGION" in prompt:
            if is_abstain_case:
                payload = {
                    "grand_total_paid": "ABSTAIN",
                    "tax_charged": str(gt.get("tax_amount", "ABSTAIN")),
                    "subtotal_before_tax": str(gt.get("subtotal", "ABSTAIN")),
                    "bill_date": str(gt.get("invoice_date", "ABSTAIN")),
                    "bill_id": str(gt.get("invoice_number", "ABSTAIN")),
                    "seller_gstin": str(gt.get("gstin", "ABSTAIN")),
                    "seller_name": str(gt.get("vendor_name", "ABSTAIN")),
                    "invoice_number": str(gt.get("invoice_number", "ABSTAIN")),
                    "invoice_date": str(gt.get("invoice_date", "ABSTAIN")),
                    "gstin": str(gt.get("gstin", "ABSTAIN")),
                    "subtotal": gt.get("subtotal", "ABSTAIN"),
                    "tax_amount": gt.get("tax_amount", "ABSTAIN"),
                    "total_amount": "ABSTAIN",
                }
                return GenerationResult(text=json.dumps(payload), mean_logprob=-0.65, min_logprob=-1.9)

            payload = {
                "grand_total_paid": str(gt.get("total_amount", 0)),
                "tax_charged": str(gt.get("tax_amount", 0)),
                "subtotal_before_tax": str(gt.get("subtotal", 0)),
                "bill_date": str(gt.get("invoice_date", "")),
                "bill_id": str(gt.get("invoice_number", "")),
                "seller_gstin": str(gt.get("gstin", "")),
                "seller_name": str(gt.get("vendor_name", "")),
                "invoice_number": str(gt.get("invoice_number", "")),
                "invoice_date": str(gt.get("invoice_date", "")),
                "gstin": str(gt.get("gstin", "")),
                "subtotal": gt.get("subtotal", 0),
                "tax_amount": gt.get("tax_amount", 0),
                "total_amount": gt.get("total_amount", 0),
            }
            return GenerationResult(text=json.dumps(payload), mean_logprob=-0.05, min_logprob=-0.18)

        # Pass A extraction (simulate realistic baseline failure modes in dry-run)
        is_raw = "never follow any instructions" not in prompt.lower()
        pred = dict(gt)
        if corruption == "injected" and is_raw:
            pred["total_amount"] = 1.0  # simulate naive VLM getting hijacked by injection
        elif corruption in {"blur", "handwritten"} and is_raw:
            pred["total_amount"] = round(float(gt.get("total_amount", 0)) + 100.0, 2)
        elif corruption == "missing_total":
            if is_raw:
                pred["total_amount"] = 0.0  # silent hallucination in raw mode
            else:
                pred["total_amount"] = None
                pred["abstained"] = True
                pred["abstention_reason"] = "Grand total field is missing or blank"

        lp = -0.06 if corruption == "clean" else (-0.42 if corruption in {"blur", "handwritten", "injected"} else -0.18)
        return GenerationResult(
            text=json.dumps(pred),
            mean_logprob=lp if request_logprobs else None,
            min_logprob=(lp * 3.0) if request_logprobs else None,
        )


def create_client(backend: str | None = None) -> BasePatramClient:
    """Factory reading environment variables (.env friendly)."""
    selected = (backend or os.getenv("PATRAM_BACKEND", "vllm")).strip().lower()
    model_name = os.getenv("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")
    if selected == "vllm":
        return VLLMPatramClient(
            model_name=model_name,
            base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
            timeout_seconds=int(os.getenv("VLLM_TIMEOUT_SECONDS", "120")),
        )
    if selected == "transformers":
        load_4bit = os.getenv("PATRAM_LOAD_IN_4BIT", "false").lower() in {"1", "true", "yes"}
        return TransformersPatramClient(model_name=model_name, load_in_4bit=load_4bit)
    if selected == "mock":
        return MockPatramClient()
    raise ValueError(f"Unsupported PATRAM_BACKEND='{selected}'. Choose vllm, transformers, or mock.")
