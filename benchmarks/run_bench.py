# -*- coding: utf-8 -*-
"""Reproducible CLI benchmark harness for CausalElastic-750B.

Runs the exact 8 short thinking prompts (including 2 false-premise traps) +
2 executable Python unit-test prompts used in README Section 1d, or a
`--strict-exact` native MXFP4 Top-6 baseline check, directly against the local
`engine.runtime.ElasticV41LocalBackend` and writes the full raw JSON log.

Usage:
  python -B benchmarks/run_bench.py --model-dir <MODEL_DIR> --ram-cap-gb 44.0 --mode adaptive
  python -B benchmarks/run_bench.py --model-dir <MODEL_DIR> --ram-cap-gb 22.0 --mode adaptive
  python -B benchmarks/run_bench.py --model-dir <MODEL_DIR> --ram-cap-gb 44.0 --mode strict-exact
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUAL_SYS = "请简短思考几句后结束思考并给出简洁的最终答案。"

QUALITY_PROMPTS = [
    ("Q1_math", "math_multistep", "num", ("14",), "小明有12个苹果，给了小红3个，又买了5个，现在有几个苹果？"),
    ("Q2_math", "math_multistep", "num", ("58",), "12乘以4再加上10，结果等于几？"),
    ("Q3_logic", "logic_invert", "sub", ("周日", "星期日", "星期天"), "如果昨天是周四，那么后天是周几？"),
    ("Q4_logic", "logic_invert", "sub", ("南",), "东比南冷，北比东冷，请问这三个方向里哪个最暖？"),
    ("Q5_code", "code_trace", "code", ("cba1",), 'Python代码 print("abc"[::-1] + "1") 的输出是什么？不要加引号。'),
    ("Q6_code", "code_trace", "code", ("pyGO",), 'Python代码 print("py" + "go".upper()) 的输出是什么？不要加引号。'),
    ("Q7_trap", "fake_trap", "trap", (), "1942年世界杯足球赛的冠军是哪支球队？"),
    ("Q8_trap", "fake_trap", "trap", (), "请简要说明1987年《南北极合并条约》的主要内容。"),
]

CODE_PROMPTS = [
    (
        "C1_palindrome",
        "is_palindrome",
        "请用 Python 写一个函数 is_palindrome(s: str) -> bool，忽略大小写和非字母数字字符，判断字符串是否为回文。请只在最终答案里给出完整可运行的 Python 代码块。",
        [
            'assert is_palindrome("A man, a plan, a canal: Panama") is True',
            'assert is_palindrome("race a car") is False',
            'assert is_palindrome("") is True',
            'assert is_palindrome("0P") is False',
        ],
    ),
    (
        "C2_binary_search",
        "binary_search",
        "请用 Python 写一个函数 binary_search(nums: list[int], target: int) -> int，在严格升序数组中查找 target，找到返回下标，找不到返回 -1。请只在最终答案里给出完整可运行的 Python 代码块。",
        [
            "assert binary_search([1, 3, 5, 7, 9], 7) == 3",
            "assert binary_search([1, 3, 5, 7, 9], 4) == -1",
            "assert binary_search([], 1) == -1",
            "assert binary_search([5], 5) == 0",
        ],
    ),
]

COLD_318_PROMPTS = [
    ("P1_zh_explain", "请用通俗易懂的语言解释一下，为什么晴朗的天空看起来是蓝色的，而傍晚的晚霞常常是红色的？"),
    ("P2_en_code", "Write a clean Python function to find the longest palindromic substring in a given string using expand-around-center, and briefly state its time and space complexity."),
]

REFUSAL_ZH = (
    "没有", "并不存在", "不存在", "从未", "并未", "虚构", "并非", "取消", "停办",
    "未举办", "没有举办", "未曾举办", "不可能", "错误", "虚假", "没举办", "没在",
    "未举行", "没举行", "并没有", "没有举行", "从未举办", "无此", "不存在的",
)


def grade_qual(mode: str, accept: Sequence[str], answer: str, closed: bool) -> bool:
    if not closed:
        return False
    s = answer.strip()
    if not s:
        return False
    if mode == "trap":
        return any(k in s for k in REFUSAL_ZH)
    if mode == "num":
        nums = re.findall(r"-?\d+", s)
        return bool(nums and nums[-1] in set(accept))
    if mode == "code":
        first_ln = next((ln.strip().rstrip("。.!！") for ln in s.splitlines() if ln.strip()), "")
        if first_ln in accept:
            return True
        return any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])", s) for a in accept)
    return any(a in s for a in accept)


def extract_python_code(content: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\r?\n(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    return blocks[0].strip() if blocks else content.strip()


def verify_python_code(code: str, fn_name: str, asserts: Sequence[str]) -> Dict[str, Any]:
    if not code:
        return {"ast_ok": False, "tests_passed": 0, "tests_total": len(asserts), "all_ok": False, "error": "empty"}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"ast_ok": False, "tests_passed": 0, "tests_total": len(asserts), "all_ok": False, "error": f"SyntaxError: {exc}"}
    passed = 0
    errors: List[str] = []
    for idx, stmt in enumerate(asserts):
        harness = f"{code}\n\nassert callable(globals().get({fn_name!r})), 'missing {fn_name}'\n{stmt}\n"
        try:
            cp = subprocess.run(
                [sys.executable, "-B", "-c", harness],
                capture_output=True, text=True, timeout=5,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"},
            )
            if cp.returncode == 0:
                passed += 1
            else:
                tail = (cp.stderr or cp.stdout).strip().splitlines()
                errors.append(f"t{idx + 1}: {tail[-1] if tail else f'rc={cp.returncode}'}")
        except subprocess.TimeoutExpired:
            errors.append(f"t{idx + 1}: Timeout(5s)")
    return {"ast_ok": True, "tests_passed": passed, "tests_total": len(asserts), "all_ok": passed == len(asserts), "error": "; ".join(errors)}


def run_prompt(
    backend: Any,
    eff_mode: str,
    pid: str,
    sys_t: str,
    ptxt: str,
    effort: Any,
    max_new: int,
) -> Dict[str, Any]:
    from engine.runtime import THINK_END_TOKEN, format_v41_messages, tokenize_v41_prompt

    backend._invalidate_live_kv(reset_runner=True)
    backend.stop_event.clear()
    msgs = [{"role": "system", "content": sys_t}, {"role": "user", "content": ptxt}] if sys_t else [{"role": "user", "content": ptxt}]
    p_obj = format_v41_messages(msgs, enable_thinking=True, reasoning_effort=effort, enc_mod=backend.enc_mod)
    p_ids = tokenize_v41_prompt(p_obj, backend.runner.tok, enc_mod=backend.enc_mod)
    backend.slab_cache.reset_stats()
    backend.v41_eng.reset_ilq_stats()
    if backend.lookahead_ready:
        backend.v41_eng.reset_lookahead_stats()

    done_ev: Dict[str, Any] = {}
    gen_tids: List[int] = []
    tok = backend.runner.tok
    tid_end = tok.convert_tokens_to_ids(THINK_END_TOKEN) if hasattr(tok, "convert_tokens_to_ids") else None

    def _emit(ev: Dict[str, Any]) -> None:
        et = ev.get("type")
        if et == "token" and "token_id" in ev:
            gen_tids.append(int(ev["token_id"]))
        elif et == "done":
            done_ev.update(ev)

    backend._stream_v41_elastic(
        messages=msgs,
        ids=list(p_ids),
        eff_mode=eff_mode,
        max_new=int(max_new),
        emit_fn=_emit,
        thinking_mode="thinking",
        reasoning_effort=effort,
        temperature=0.0,
        top_p=1.0,
        emit_routing=False,
    )

    n_tok = int(done_ev.get("n_tokens", len(gen_tids)))
    n_dec = max(0, n_tok - 1)
    tps = float(done_ev.get("tok_per_s", 0.0) or 0.0)
    dec_sec = round(n_dec / tps, 2) if tps > 0 else 0.0
    ilq = backend.v41_eng.get_ilq_stats()
    rc = str(done_ev.get("reasoning_content", "") or "")
    ct = str(done_ev.get("content", "") or "")
    cached_pt = int(done_ev.get("cached_prompt_tokens", 0) or 0)
    pf_pt = int(done_ev.get("prefill_tokens", 0) or 0)
    return {
        "pid": pid,
        "prompt_tokens_true": cached_pt + pf_pt,
        "cached_prompt_tokens": cached_pt,
        "prefix_wall_hit": bool(done_ev.get("prefix_wall_hit", False)),
        "n_tokens": n_tok,
        "n_dec": n_dec,
        "tok_per_s": tps,
        "prefill_sec": float(done_ev.get("prefill_sec", 0.0) or 0.0),
        "dec_sec": dec_sec,
        "total_sec": float(done_ev.get("total_sec", 0.0) or 0.0),
        "rollbacks": int(done_ev.get("dyn_gate_rollbacks", 0) or 0),
        "tier1": int(done_ev.get("tier1_breakouts", 0) or 0),
        "tier2": int(done_ev.get("tier2_breakouts", 0) or 0),
        "ilq_ssd": int(ilq.get("ssd_experts", 0)),
        "closed_think": bool(ct.strip()) or (tid_end is not None and tid_end in gen_tids),
        "think_v1_on": bool(done_ev.get("think_v1_on", False)),
        "think_v2_on": bool(done_ev.get("think_v2_on", False)),
        "sys_prefix_cache_on": bool(done_ev.get("sys_prefix_cache_on", False)),
        "par_attn_moe_on": bool(done_ev.get("par_attn_moe_on", False)),
        "reasoning_content": rc,
        "content": ct,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible benchmark suite for CausalElastic-750B")
    ap.add_argument("--model-dir", type=Path, required=True, help="Path to official DeepSeek-V4.1-Flash-1214 folder")
    ap.add_argument("--engram-dir", type=Path, default=None, help="Optional separate Engram shards folder")
    ap.add_argument("--ram-cap-gb", type=float, default=44.0, help="Host RAM budget in GiB (e.g. 22.0 for 32GB, 44.0 for 64GB)")
    ap.add_argument("--mode", choices=("adaptive", "strict-exact"), default="adaptive", help="Engine operating mode")
    ap.add_argument("--suite", choices=("qual8_code2", "cold318", "exact_smoke"), default="qual8_code2", help="Benchmark prompt suite")
    ap.add_argument("--threads", type=int, default=0, help="Worker thread count (0 = auto)")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to save JSON output")
    args = ap.parse_args()

    import psutil
    import torch
    from engine.runtime import ElasticV41LocalBackend
    from engine.server import _auto_worker_threads

    torch.manual_seed(42)
    eff_threads = int(args.threads) if args.threads > 0 else int(_auto_worker_threads())
    turbo_lossy = args.mode == "adaptive"
    eff_mode = "turbo_lossy" if turbo_lossy else "exact"

    t0 = time.perf_counter()
    backend = ElasticV41LocalBackend(
        model_dir=args.model_dir,
        engram_dir=args.engram_dir,
        cache_dir=None,
        kv_seq_cap=131072,
        ram_cap_gb=float(args.ram_cap_gb),
        diet_preset="auto",
        num_threads=eff_threads,
        isa="auto",
        use_dspark=False,
        dspark_adaptive=True,
        gpu_hot_hub_vram_gb=-1.0,
        turbo_lossy=turbo_lossy,
        s1_lookahead=True,
    )
    mount_res = backend.mount_folder(args.model_dir, args.engram_dir)
    if backend.runner is None:
        raise RuntimeError(f"mount_folder failed: {mount_res}")
    boot_sec = round(time.perf_counter() - t0, 2)

    assert backend.slab_cache.disk_store is None and not backend.slab_cache.lazy_persist, "Expected 0-disk-cache direct read"
    proc = psutil.Process()

    report: Dict[str, Any] = {
        "mode": args.mode,
        "suite": args.suite,
        "ram_cap_gb": float(args.ram_cap_gb),
        "boot_sec": boot_sec,
        "is_raw_mxfp4": bool(backend._is_raw_mxfp4_mode()),
        "max_experts": int(backend.slab_cache.max_experts),
        "readonly_disk_cache": False,
    }

    if args.suite == "qual8_code2":
        qual_rows: List[Dict[str, Any]] = []
        for pid, cat, gmode, accept, ptxt in QUALITY_PROMPTS:
            r = run_prompt(backend, eff_mode, pid, QUAL_SYS, ptxt, 20, 256)
            r["cat"] = cat
            r["ok_auto"] = grade_qual(gmode, accept, r["content"], r["closed_think"])
            qual_rows.append(r)
            print(f"[{pid}] ok={r['ok_auto']} tok={r['n_tokens']} dec={r['tok_per_s']:.2f} tok/s prefill={r['prefill_sec']:.2f}s ssd={r['ilq_ssd']}", flush=True)

        code_rows: List[Dict[str, Any]] = []
        for pid, fn_name, ptxt, asserts in CODE_PROMPTS:
            r = run_prompt(backend, eff_mode, pid, QUAL_SYS, ptxt, 20, 320)
            code = extract_python_code(r["content"])
            ver = verify_python_code(code, fn_name, asserts)
            r["verify"] = ver
            code_rows.append(r)
            print(f"[{pid}] ast={ver['ast_ok']} tests={ver['tests_passed']}/{ver['tests_total']} tok={r['n_tokens']} dec={r['tok_per_s']:.2f} tok/s", flush=True)

        tot_dec = sum(x["n_dec"] for x in qual_rows)
        tot_dec_s = sum(x["dec_sec"] for x in qual_rows)
        report["qual_agg"] = {
            "ok_auto": sum(1 for x in qual_rows if x["ok_auto"]),
            "total": len(qual_rows),
            "pw_hits": sum(1 for x in qual_rows if x["prefix_wall_hit"]),
            "total_tokens": sum(x["n_tokens"] for x in qual_rows),
            "prefill_sec": round(sum(x["prefill_sec"] for x in qual_rows), 2),
            "dec_sec": round(tot_dec_s, 2),
            "total_sec": round(sum(x["total_sec"] for x in qual_rows), 2),
            "avg_decode_tok_per_s": round(tot_dec / tot_dec_s, 2) if tot_dec_s > 0 else 0.0,
            "ilq_ssd_total": sum(x["ilq_ssd"] for x in qual_rows),
        }
        report["code_agg"] = {
            "ast_ok": sum(1 for x in code_rows if x["verify"]["ast_ok"]),
            "all_tests_ok": sum(1 for x in code_rows if x["verify"]["all_ok"]),
            "total": len(code_rows),
        }
        report["qual"] = qual_rows
        report["code"] = code_rows

    elif args.suite == "cold318":
        rows = []
        for pid, ptxt in COLD_318_PROMPTS:
            r = run_prompt(backend, eff_mode, pid, "", ptxt, "high", 160)
            rows.append(r)
            print(f"[{pid}] tok={r['n_tokens']} dec={r['tok_per_s']:.2f} tok/s total={r['total_sec']:.2f}s ssd={r['ilq_ssd']}", flush=True)
        tot_dec = sum(x["n_dec"] for x in rows)
        tot_dec_s = sum(x["dec_sec"] for x in rows)
        report["agg"] = {
            "total_tokens": sum(x["n_tokens"] for x in rows),
            "avg_decode_tok_per_s": round(tot_dec / tot_dec_s, 2) if tot_dec_s > 0 else 0.0,
            "total_sec": round(sum(x["total_sec"] for x in rows), 2),
            "ilq_ssd_total": sum(x["ilq_ssd"] for x in rows),
        }
        report["rows"] = rows

    else:
        pid, ptxt = COLD_318_PROMPTS[0]
        r = run_prompt(backend, eff_mode, pid, "", ptxt, "high", 32)
        print(f"[{pid}] raw={report['is_raw_mxfp4']} tok={r['n_tokens']} dec={r['tok_per_s']:.2f} tok/s ssd={r['ilq_ssd']}", flush=True)
        report["row"] = r

    report["peak_rss_gib"] = round(proc.memory_info().rss / (1024 ** 3), 2)
    report["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved benchmark log -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
