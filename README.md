# NemoChonk-95B-RTX5090-EXL3

Loopback-only OpenAI-compatible ExLlamaV3 server wrapper used by **Aktor Lab** to benchmark **NemoChonk-Nano-95B-A7B-Preview (EXL3 `sc_2.12bpw`)** on a single **RTX 5090 (32 GB VRAM)**.

## Attribution & Upstream Credits
- **Aktor Lab:** Niklas Lenz (`Nipale-ai`) and Lasse (`Maxrio9`) — on X: `@AktorLab`, `@niklaslenz_ai` & `@lasse_ai`.
- **Engine:** `turboderp-org/exllamav3` by `@turboderp_` (MIT License), pinned to `v1.7.6` (`ae654789ee8e6d836c6f9ff9f9fec0200454c850`) with upstream Split-K determinism PR #851 cherry-pick (`5a1404b779db7db78cb4f5e06faee298cc5a626f`).
- **Weights:** `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` branch `sc_2.12bpw` (`424091217de2f83c133f7bc2cd07744de0beb7ac`), quantized from `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`001e8a39c5a0559a4da5683056bcc5547f0a2a18`) under the **Mistral 5 Ecosystem Open-Weight License (2026 - Mistral)**. Text + embedded MTP weights only (vision weights excluded).

## Contents
- `wrapper/exllamav3-v176-openai-loopback.py` — pinned loopback-only OpenAI-compatible server adapter (`127.0.0.1` / `localhost` only; refuses non-loopback binds).
- `LICENSE` — MIT License (compatible with ExLlamaV3).
- `SHA256SUMS` — SHA-256 digests for all published files.

## Dependencies
- Python `3.13`
- PyTorch `2.11.0+cu128`
- `exllamav3==1.7.6` (base `ae654789ee8e6d836c6f9ff9f9fec0200454c850` + upstream Split-K determinism PR #851 `5a1404b779db7db78cb4f5e06faee298cc5a626f`)
- `aiohttp`
- `transformers`

## Benchmarked Launch Configuration (Single RTX 5090 32 GB)

Environment variables:
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export EXL3_SPARSE_KV_SYSMEM_LAYERS=1
export EXL3_QSA_HOT_TOKENS=0
```

> **Host-KV Offload Disclosure:** `EXL3_SPARSE_KV_SYSMEM_LAYERS=1` places **1 sparse KV cache layer in host system RAM** (not pure VRAM residency). Measured peak on a 32 GB RTX 5090 at 2×23,255 tokens was `30,420 MiB` VRAM (`<= 30,720 MiB` cap), `3.731 GiB` server RSS, and `0 MiB` swap.

Launch command:
```bash
.venv/bin/python -B -u wrapper/exllamav3-v176-openai-loopback.py \
  --model <PATH_TO_EXL3_MODEL_DIR> \
  --served-model-name nemochonk-nano-95b-exl3 \
  --host 127.0.0.1 \
  --port 18119 \
  --slots 2 \
  --cache_size 393216 \
  --cache_quant 8 \
  --mtp on \
  --num_draft_tokens 3
```

Key benchmarked settings:
- **Context & KV:** `2` concurrent slots × `196,608` tokens = `393,216` total tokens, `Q8` KV cache (`--cache_quant 8`).
- **Speculative decoding:** embedded 2-bit MTP head (`component="mtp"`), depth `3` (`--mtp on --num_draft_tokens 3`).
- **Sampling defaults:** `temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.005`, `presence_penalty=0.0`, `cache_prompt=false`, `chat_template_kwargs={"enable_thinking": true}`.

## Reasoning & Tool-Parsing Template Behavior
- Prompts are rendered via the model's `chat_template.jinja` (`local_files_only=True`, `trust_remote_code=False`) with `enable_thinking=True` and `reasoning_effort` in `("low", "high", "max")` (defaults to `"high"` when omitted; `"low"` is the minimum supported effort, not a no-reasoning guarantee).
- Both streaming (`ThinkingStreamSplitter`) and non-streaming (`split_reasoning_and_content`) paths extract `[THINK]...[/THINK]` and `<think>...</think>` blocks into `message.reasoning_content` (handling truncated opening tags gracefully).
- Native Mistral/NemoChonk `[TOOL_CALLS]<name>[ARGS]<json>` sequences are parsed strictly (`parse_mistral_tool_calls`: rejects non-JSON constants, duplicate keys, non-object arguments, or malformed trailing calls) into OpenAI-compatible `tool_calls`.

## Provenance & Single-Line Docstring Scrub
- Original internal benchmarked adapter SHA-256: `2de51b82d4675fd313cb75ada85320c79cba729632014d49f81f63b5b0a7e280` (`29340` bytes).
- Public copy applies a **1-line module docstring edit on line 2 only** removing an internal host label (`for RTX 5090.`).
- Zero code, logic, AST, or runtime behavior changes (`ast.dump(module.body[1:])` verified byte-identical on Python 3.13 and 3.14).
- Published adapter SHA-256: `f0537006a1b412f4f3da3abe32e1f735e2a8534f7875284c2f07f9fb9f8232d2` (`29331` bytes).
