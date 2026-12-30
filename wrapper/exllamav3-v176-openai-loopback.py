#!/usr/bin/env python3
"""Pinned loopback-only OpenAI-compatible server wrapper for ExLlamaV3 v1.7.6 for RTX 5090.

Attribution: Aktor Lab — Niklas Lenz (Nipale-ai) and Lasse (Maxrio9).
Target engine: turboderp-org/exllamav3 v1.7.6 (tag ae654789ee8e6d836c6f9ff9f9fec0200454c850).
Target model: turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 (branch sc_2.12bpw @ 424091217de2f83c133f7bc2cd07744de0beb7ac).

Security & benchmark invariants:
  - Strictly loopback-only bind (`127.0.0.1` or `localhost`). Refuses `0.0.0.0`, `::`, `::1`, or LAN IPs (exit 2).
  - Single-PID foreground server (direct start under `server.start` with `bin_sha256` pinning this script).
  - Loads ONLY text weights (`Model.from_config(config)`, 24.342 GiB) + optional embedded MTP (`component="mtp"`,
    +0.809 GiB = 25.151 GiB), automatically excluding Vision (1.190 GiB) to stay <= 30 GiB at 2x196K Q8 KV.
  - Supports `/health`, `/v1/models`, `/v1/chat/completions` (streaming & non-streaming), and `/v1/completions`.
  - Forwards the request seed to Job. Verify MTP seed behavior independently before binding.
  - Splits NemoChonk `[THINK]...[/THINK]` into `message.reasoning_content` and parses native
    `[TOOL_CALLS]<name>[ARGS]<json>` into OpenAI `tool_calls`.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import asyncio
import json
import math
import os
import re
import signal
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

PINNED_EXL3_VERSION = "1.7.6"
ALLOWED_LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost"))
THINK_BLOCK_RE = re.compile(r"\[THINK\](.*?)\[/THINK\]|<think>(.*?)</think>", re.DOTALL)
STREAM_THINK_MARKERS = {
    "[THINK]": "reasoning_content",
    "[/THINK]": "content",
    "<think>": "reasoning_content",
    "</think>": "content",
}
TOOL_CALL_RE = re.compile(r"\[TOOL_CALLS\]([^\[\]\s]+)\[ARGS\]")


def die(msg: str, code: int = 2) -> None:
    sys.stderr.write(f"[exllamav3-v176-loopback] ERROR: {msg}\n")
    sys.exit(code)


def validate_host(host: str) -> str:
    h = (host or "").strip()
    if h not in ALLOWED_LOOPBACK_HOSTS:
        die(f"non-loopback or invalid --host {host!r} refused (allowed: 127.0.0.1, localhost)", 2)
    return h


def validate_port(raw: str) -> int:
    s = str(raw or "").strip()
    if not re.fullmatch(r"[1-9][0-9]*", s):
        die(f"invalid --port {raw!r} (positive decimal integer without leading zero required)", 2)
    if len(s) > 5:
        die(f"--port out of range (1..65535): {raw!r}", 2)
    val = int(s)
    if val < 1 or val > 65535:
        die(f"--port out of range (1..65535): {val}", 2)
    return val


def validate_pos_int(name: str, raw: str, lo: int, hi: int) -> int:
    s = str(raw or "").strip()
    if len(s) > len(str(hi)) or not re.fullmatch(r"[1-9][0-9]*", s):
        die(f"invalid {name} {raw!r}", 2)
    val = int(s)
    if val < lo or val > hi:
        die(f"{name} out of range ({lo}..{hi}): {val}", 2)
    return val


def parse_cache_quant(raw: Optional[str]) -> Optional[Tuple[int, int]]:
    if raw is None or str(raw).strip().lower() in ("", "fp16", "none", "off"):
        return None
    parts = [p.strip() for p in str(raw).split(",")]
    if len(parts) not in (1, 2):
        die(f"invalid --cache_quant {raw!r} (expected single int or k,v pair like 8 or 8,4)", 2)
    vals: List[int] = []
    for p in parts:
        if not re.fullmatch(r"[2-8]", p):
            die(f"invalid --cache_quant bit width {p!r} (expected 2..8)", 2)
        vals.append(int(p))
    return (vals[0], vals[0]) if len(vals) == 1 else (vals[0], vals[1])


def split_reasoning_and_content(text: str) -> Tuple[Optional[str], str]:
    """Extract NemoChonk `[THINK]...[/THINK]` or `<think>...</think>` blocks into `reasoning_content`."""
    if not text:
        return None, ""
    reasons: List[str] = []

    def _collect(match: re.Match) -> str:
        reasons.append(match.group(1) if match.group(1) is not None else match.group(2))
        return ""

    rem = THINK_BLOCK_RE.sub(_collect, text)
    # Handle truncated response that started `[THINK]` or `<think>` without closing tag
    for open_tag, close_tag in (("[THINK]", "[/THINK]"), ("<think>", "</think>")):
        if open_tag in rem and close_tag not in rem:
            before, _, after = rem.partition(open_tag)
            reasons.append(after)
            rem = before
    reasoning = "\n".join(reasons).strip() if reasons else None
    return reasoning, rem.strip()


class ThinkingStreamSplitter:
    """Incremental delimiter-safe splitter routing text chunks to `content` or `reasoning_content`."""

    def __init__(self, *, tools: bool = False) -> None:
        self.tools = tools
        self.tool_suffix: List[str] = []
        self.pending = ""
        self.field = "content"

    def feed(self, text: str) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        if self.tool_suffix:
            self.tool_suffix.append(text)
            return out
        self.pending += text
        while self.pending:
            # From the first native call onward, only the strict JSON parser
            # may interpret markers. Never commit a partial batch.
            if self.tools and self.field == "content":
                if self.pending.startswith("[TOOL_CALLS]"):
                    self.tool_suffix.append(self.pending)
                    self.pending = ""
                    break
                if "[TOOL_CALLS]".startswith(self.pending):
                    break
            mark = next((m for m in STREAM_THINK_MARKERS if self.pending.startswith(m)), None)
            if mark is not None:
                self.field = STREAM_THINK_MARKERS[mark]
                self.pending = self.pending[len(mark):]
            elif any(m.startswith(self.pending) for m in STREAM_THINK_MARKERS):
                break
            else:
                end = next((n for n in range(1, len(self.pending)) if self.pending[n] in "[<"), len(self.pending))
                out.append({self.field: self.pending[:end]})
                self.pending = self.pending[end:]
        return out

    def flush(self) -> List[Dict[str, str]]:
        if not self.pending:
            return []
        out = [{self.field: self.pending}]
        self.pending = ""
        return out


def parse_mistral_tool_calls(content: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse native Mistral/NemoChonk `[TOOL_CALLS]<name>[ARGS]<json>` sequences into OpenAI `tool_calls`."""
    pos = content.find("[TOOL_CALLS]")
    if pos < 0:
        return content, []
    prefix_text = content[:pos].strip()
    tool_calls: List[Dict[str, Any]] = []

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-JSON constant {value}")

    def unique_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("ambiguous duplicate argument")
        return result

    # Consume the entire suffix. A marker inside a JSON string is data, and
    # any malformed call invalidates the batch, including earlier calls.
    decoder = json.JSONDecoder(parse_constant=reject_constant, object_pairs_hook=unique_keys)
    while pos < len(content):
        match = TOOL_CALL_RE.match(content, pos)
        if not match:
            return content, []
        start = match.end()
        while start < len(content) and content[start] in " \t\r\n":
            start += 1
        try:
            args, pos = decoder.raw_decode(content, start)
        except (ValueError, RecursionError):
            return content, []
        if not isinstance(args, dict):
            return content, []
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": match.group(1), "arguments": content[start:pos]},
        })
        while pos < len(content) and content[pos] in " \t\r\n":
            pos += 1
    return prefix_text, tool_calls


def parse_cli(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="exllamav3-v176-openai-loopback.py",
        description="Pinned loopback-only OpenAI server for ExLlamaV3 v1.7.6.",
        allow_abbrev=False,
    )
    p.add_argument("--version", action="store_true", help="Verify exllamav3 == 1.7.6 and exit")
    p.add_argument("--model", dest="model_dir", help="Path to local EXL3 model snapshot directory")
    p.add_argument("--served-model-name", "--model-id", dest="served_model_name", default="nemochonk-nano-95b-exl3")
    p.add_argument("--host", default="127.0.0.1", help="Loopback host ONLY (127.0.0.1, localhost)")
    p.add_argument("--port", default="18119", help="TCP port (1..65535)")
    p.add_argument("--slots", default="2", help="Maximum concurrent active sequences (1..16)")
    p.add_argument("--cache_size", default="393216", help="Total KV cache tokens across all slots")
    p.add_argument("--cache_quant", default="8", help="KV cache quantization bits (e.g. fp16, 8, 6, 4)")
    p.add_argument("--chunk_size", default="2048", help="Prefill chunk size in tokens")
    p.add_argument("--mtp", default="off", help="Embedded MTP draft head: on|auto|off|0..8 (value-taking for aktor_bench Stage A parity)")
    p.add_argument("--num_draft_tokens", default="3", help="MTP draft depth (1..8)")
    p.add_argument("--dynamic_draft_tokens", action="store_true", help="Enable dynamic draft pruning")
    p.add_argument("--gpu_split", default=None, help="Optional per-GPU GiB split (e.g. 29.5)")
    p.add_argument("--recurrent_state_fp32", action="store_true", help="Keep GDP recurrent state in FP32")
    p.add_argument("--no_warmup", action="store_true", help="Skip initial warmup")

    words = list(sys.argv[1:] if argv is None else argv)
    seen: set = set()
    for word in words:
        if isinstance(word, str) and word.startswith("--"):
            opt = word.partition("=")[0]
            key = "--served-model-name" if opt == "--model-id" else opt
            if key in seen:
                p.error(f"duplicate option {opt}")
            seen.add(key)

    args = p.parse_args(words)

    if args.version:
        return args

    if args.gpu_split is not None:
        raw_parts = str(args.gpu_split).split(",")
        try:
            parsed_split = [float(x.strip()) for x in raw_parts]
        except ValueError:
            p.error(f"invalid --gpu_split {args.gpu_split!r}")
        if not parsed_split or any(not math.isfinite(x) or x <= 0.0 for x in parsed_split):
            p.error(f"invalid --gpu_split {args.gpu_split!r}")
        args.gpu_split = parsed_split

    args.host = validate_host(args.host)
    args.port = validate_port(args.port)
    args.slots = validate_pos_int("--slots", args.slots, 1, 16)
    args.cache_size = validate_pos_int("--cache_size", args.cache_size, 1024, 2097152)
    args.chunk_size = validate_pos_int("--chunk_size", args.chunk_size, 128, 32768)
    args.num_draft_tokens = validate_pos_int("--num_draft_tokens", args.num_draft_tokens, 1, 8)
    args.cache_quant_bits = parse_cache_quant(args.cache_quant)
    mtp_raw = str(args.mtp).strip().lower()
    if mtp_raw in ("off", "none", "0", "false"):
        args.mtp_enabled = False
    elif mtp_raw in ("on", "auto", "true"):
        args.mtp_enabled = True
    elif re.fullmatch(r"[1-8]", mtp_raw):
        args.mtp_enabled = True
        args.num_draft_tokens = int(mtp_raw)
    else:
        die(f"invalid --mtp value {args.mtp!r} (expected on|auto|off|0..8)", 2)
    args.mtp = args.mtp_enabled
    if not args.model_dir:
        die("missing --model", 2)
    if args.model_dir.startswith("~/"):
        args.model_dir = os.path.expanduser(args.model_dir)
    if not os.path.isdir(args.model_dir):
        die(f"model directory not found: {args.model_dir}", 2)
    return args


def cmd_version() -> int:
    try:
        import torch  # type: ignore
        import exllamav3  # type: ignore
        from exllamav3.version import __version__ as exl_ver  # type: ignore
    except Exception as exc:
        die(f"failed importing exllamav3/torch: {exc}", 2)
    print(f"exllamav3 {exl_ver} torch {torch.__version__} cuda {torch.version.cuda}")
    if exl_ver != PINNED_EXL3_VERSION:
        die(f"expected exllamav3=={PINNED_EXL3_VERSION}, got {exl_ver!r}", 2)
    return 0


def render_chat_prompt(
    hf_tokenizer: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    reasoning_effort: Optional[str] = None,
    enable_thinking: bool = True,
) -> str:
    kwargs: Dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if tools:
        kwargs["tools"] = tools
    # This pinned template accepts low/high/max only. Omitting effort selects
    # high. Low is the minimum supported effort, not a no-reasoning guarantee.
    if not enable_thinking:
        kwargs["reasoning_effort"] = "low"
    elif reasoning_effort in ("low", "high", "max"):
        kwargs["reasoning_effort"] = reasoning_effort
    else:
        kwargs["reasoning_effort"] = "high"
    return hf_tokenizer.apply_chat_template(messages, **kwargs)


async def serve_async(args: argparse.Namespace) -> int:
    from aiohttp import web  # type: ignore
    import torch  # type: ignore
    from transformers import AutoTokenizer  # type: ignore
    import exllamav3  # type: ignore
    from exllamav3.version import __version__ as exl_ver  # type: ignore
    from exllamav3 import Cache, Config, Model, Tokenizer  # type: ignore
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant  # type: ignore
    from exllamav3.generator import AsyncGenerator, AsyncJob  # type: ignore
    from exllamav3.generator.sampler import ComboSampler  # type: ignore

    if exl_ver != PINNED_EXL3_VERSION:
        die(f"expected exllamav3=={PINNED_EXL3_VERSION}, got {exl_ver!r}", 2)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    draft_model = Model.from_config(config, component="mtp") if args.mtp_enabled else None
    if args.mtp_enabled and draft_model is None:
        raise RuntimeError("Requested MTP component is unavailable")
    max_history = args.num_draft_tokens if draft_model is not None else 0
    recurrent_dtype = torch.float if args.recurrent_state_fp32 else torch.half

    if args.cache_quant_bits is not None:
        k_bits, v_bits = args.cache_quant_bits
        cache = Cache(
            model,
            max_num_tokens=args.cache_size,
            layer_type=CacheLayer_quant,
            k_bits=k_bits,
            v_bits=v_bits,
            max_history=max_history,
            max_batch_size=args.slots,
            recurrent_dtype=recurrent_dtype,
        )
        draft_cache = (
            Cache(
                draft_model,
                max_num_tokens=args.cache_size,
                layer_type=CacheLayer_quant,
                k_bits=k_bits,
                v_bits=v_bits,
                max_history=max_history,
                max_batch_size=args.slots,
                recurrent_dtype=recurrent_dtype,
            )
            if draft_model is not None
            else None
        )
    else:
        cache = Cache(
            model,
            max_num_tokens=args.cache_size,
            layer_type=CacheLayer_fp16,
            max_history=max_history,
            max_batch_size=args.slots,
            recurrent_dtype=recurrent_dtype,
        )
        draft_cache = (
            Cache(
                draft_model,
                max_num_tokens=args.cache_size,
                layer_type=CacheLayer_fp16,
                max_history=max_history,
                max_batch_size=args.slots,
                recurrent_dtype=recurrent_dtype,
            )
            if draft_model is not None
            else None
        )

    split = args.gpu_split
    # ExLlamaV3 1.7.6 model_init.py loads independent drafts first. Cache()
    # must register with the draft before load() allocates its layer tensors.
    if draft_model is not None and not draft_model.caps.get("load_with_target"):
        before = (
            [torch.cuda.memory_reserved(i) for i in range(torch.cuda.device_count())]
            if split is not None else []
        )
        draft_model.load(
            use_per_device=split,
            progressbar=False,
            max_batch_size=args.slots,
            max_chunk_size=args.chunk_size,
        )
        if split is not None:
            # Explicit split limits cover both models. Autosplit (the S2
            # default) already accounts for the resident draft.
            torch.cuda.empty_cache()
            split = [
                max(0.0, limit - max(0, torch.cuda.memory_reserved(i) - before[i]) / 2**30)
                if limit > 0 and i < len(before) else limit
                for i, limit in enumerate(split)
            ]
    model.load(
        use_per_device=split,
        progressbar=False,
        max_batch_size=args.slots,
        max_chunk_size=args.chunk_size,
        draft_model=draft_model,
    )
    if draft_cache is not None and not draft_cache.initialized:
        raise RuntimeError("MTP draft cache was not initialized during model load")
    if not args.no_warmup:
        model.warmup(cache=cache, max_chunk_size=args.chunk_size, progressbar=False)

    exl_tokenizer = Tokenizer.from_config(config)
    hf_tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False
    )

    gen = AsyncGenerator(
        model=model,
        cache=cache,
        tokenizer=exl_tokenizer,
        max_batch_size=args.slots,
        max_chunk_size=args.chunk_size,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=args.num_draft_tokens if draft_model is not None else 0,
        dynamic_draft_tokens=bool(args.dynamic_draft_tokens),
    )

    sem = asyncio.Semaphore(args.slots)
    max_model_len = args.cache_size // args.slots

    def _build_sampler(body: Dict[str, Any]) -> Any:
        temp = float(body.get("temperature", 1.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        min_p = float(body.get("min_p", 0.005))
        pres_p = float(body.get("presence_penalty", 0.0))
        freq_p = float(body.get("frequency_penalty", 0.0))
        rep_p = float(body.get("repetition_penalty", 1.0))
        return ComboSampler(
            rep_p=rep_p,
            pres_p=pres_p,
            freq_p=freq_p,
            temperature=max(0.0, temp),
            min_p=min_p,
            top_k=top_k,
            top_p=top_p,
        )

    async def handle_health(_req: Any) -> Any:
        return web.json_response({
            "status": "ok",
            "engine": "exllamav3",
            "version": exl_ver,
            "model": args.served_model_name,
            "slots": args.slots,
            "cache_size": args.cache_size,
            "max_model_len": max_model_len,
            "cache_quant": args.cache_quant,
            "mtp": draft_model is not None,
        })

    async def handle_models(_req: Any) -> Any:
        return web.json_response({
            "object": "list",
            "data": [{
                "id": args.served_model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "aktor-lab",
                "max_model_len": max_model_len,
                "slots": args.slots,
            }],
        })

    async def _run_generation(prompt_text: str, body: Dict[str, Any], emit: Any = None) -> Tuple[str, int, int, str]:
        input_ids = exl_tokenizer.encode(prompt_text, add_bos=False, encode_special_tokens=True)
        prompt_tokens = int(input_ids.shape[-1])
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 32768)
        seed = body.get("seed")
        seed_int = int(seed) & 0x7FFFFFFF if seed is not None else None
        stop_conds: List[Any] = [exl_tokenizer.eos_token_id]
        raw_stop = body.get("stop")
        if isinstance(raw_stop, str) and raw_stop:
            stop_conds.append(raw_stop)
        elif isinstance(raw_stop, list):
            stop_conds.extend([str(x) for x in raw_stop if x])

        sampler = _build_sampler(body)
        chunks: List[str] = []
        completion_tokens = 0
        finish_reason = "stop"

        async with sem:
            async_job = AsyncJob(
                gen,
                cache_salt=None if body.get('cache_prompt') is True else uuid.uuid4().hex,
                input_ids=input_ids,
                max_new_tokens=max_tokens,
                sampler=sampler,
                seed=seed_int,
                stop_conditions=stop_conds,
                decode_special_tokens=True,
            )
            finished = False
            try:
                async for res in async_job:
                    if res.get("stage") != "streaming":
                        continue
                    txt = res.get("text") or ""
                    if txt:
                        chunks.append(txt)
                        if emit is not None:
                            await emit(txt)
                    tids = res.get("token_ids")
                    if tids is not None:
                        completion_tokens += int(tids.shape[-1])
                    if res.get("eos"):
                        # The terminal total includes held/stop tokens missing
                        # from visible chunks and spans requeued segments.
                        total = res.get("new_tokens", completion_tokens)
                        if type(total) is not int or total < 0:
                            raise ValueError("invalid terminal new_tokens")
                        completion_tokens = total
                        reason = str(res.get("eos_reason") or "")
                        finish_reason = "length" if "max_new_tokens" in reason else "stop"
                        finished = True
                        break
                if not finished:
                    raise RuntimeError("AsyncJob ended without a terminal event")
            finally:
                if not finished:
                    # Keep the slot even if the request is cancelled again
                    # while the generator is reclaiming the abandoned job.
                    cleanup = asyncio.create_task(async_job.cancel())
                    interrupted = False
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            interrupted = True
                    cleanup.result()
                    if interrupted:
                        raise asyncio.CancelledError
        return "".join(chunks), prompt_tokens, completion_tokens, finish_reason

    async def handle_chat(req: Any) -> Any:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"error": "invalid JSON"}, status=400)
        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            return web.json_response({"error": "messages required"}, status=400)
        ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        enable_thinking = ctk.get("enable_thinking", body.get("enable_thinking", True)) is not False
        reasoning_effort = body.get("reasoning_effort") or ctk.get("reasoning_effort")
        prompt_text = render_chat_prompt(
            hf_tokenizer,
            messages,
            tools=body.get("tools"),
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        resp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        # True incremental SSE streaming (required by speed2.py analyse_decode timing!)
        if body.get("stream"):
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(req)

            async def _send(delta: Dict[str, Any], finish: Optional[str] = None, usage: Optional[Dict[str, int]] = None) -> None:
                chunk: Dict[str, Any] = {
                    "id": resp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": args.served_model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if usage is not None:
                    chunk["usage"] = usage
                await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))

            await _send({"role": "assistant"})
            splitter = ThinkingStreamSplitter(tools=bool(body.get("tools")))

            async def _emit(text: str) -> None:
                for delta in splitter.feed(text):
                    await _send(delta)

            _, p_toks, c_toks, finish_reason = await _run_generation(prompt_text, body, emit=_emit)
            for delta in splitter.flush():
                await _send(delta)
            if splitter.tool_suffix:
                raw, calls = parse_mistral_tool_calls("".join(splitter.tool_suffix))
                if calls:
                    await _send({"tool_calls": [
                        {"index": i, **call} for i, call in enumerate(calls)
                    ]})
                    if finish_reason == "stop":
                        finish_reason = "tool_calls"
                else:
                    await _send({"content": raw})
            await _send(
                {},
                finish=finish_reason,
                usage={
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        raw_out, p_toks, c_toks, finish_reason = await _run_generation(prompt_text, body)
        reasoning, clean_content = split_reasoning_and_content(raw_out)
        final_content, tool_calls = parse_mistral_tool_calls(clean_content)
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        msg_obj: Dict[str, Any] = {"role": "assistant", "content": final_content}
        if reasoning is not None:
            msg_obj["reasoning_content"] = reasoning
        if tool_calls:
            msg_obj["tool_calls"] = tool_calls

        return web.json_response({
            "id": resp_id,
            "object": "chat.completion",
            "created": created,
            "model": args.served_model_name,
            "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
            },
        })

    async def handle_completions(req: Any) -> Any:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"error": "invalid JSON"}, status=400)
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            prompt = "".join(str(x) for x in prompt)
        if not isinstance(prompt, str):
            return web.json_response({"error": "prompt string required"}, status=400)
        raw_out, p_toks, c_toks, finish_reason = await _run_generation(prompt, body)
        return web.json_response({
            "id": f"cmpl-{uuid.uuid4().hex[:16]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": args.served_model_name,
            "choices": [{"index": 0, "text": raw_out, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
            },
        })

    app = web.Application()
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/v1/completions", handle_completions)

    runner = web.AppRunner(app)
    await runner.setup()
    # Explicitly bind ONLY validated loopback host (`127.0.0.1` or `localhost`).
    site = web.TCPSite(runner, host=args.host, port=args.port)
    await site.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await stop_event.wait()
    await gen.close()
    await runner.cleanup()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_cli(argv)
    if args.version:
        return cmd_version()
    return asyncio.run(serve_async(args))


if __name__ == "__main__":
    sys.exit(main())
