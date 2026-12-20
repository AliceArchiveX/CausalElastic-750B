# Benchmarks & Raw Logs

This directory contains the reproducible CLI harness (`run_bench.py`) and the unmodified raw JSON logs from our local verification runs on an entry-level **8 GB consumer GPU + 64 GB RAM (capped at `22 GiB` / `44 GiB`) + single PCIe Gen4 NVMe SSD** running Windows 11 with **0 GB extra disk cache**.

## Reproducing Locally

```bash
# 64 GB RAM profile (44 GiB cap), default Adaptive mode (8 thinking + 2 Python unit-test prompts)
python -B benchmarks/run_bench.py --model-dir <MODEL_DIR> --ram-cap-gb 44.0 --mode adaptive --suite qual8_code2 --out my_44g.json

# 32 GB RAM profile (22 GiB cap), default Adaptive mode
python -B benchmarks/run_bench.py --model-dir <MODEL_DIR> --ram-cap-gb 22.0 --mode adaptive --suite qual8_code2 --out my_22g.json

# Strict exact Top-6 native MXFP4 MoE baseline (zero expert skipping, zero MoE compression)
python -B benchmarks/run_bench.py --model-dir <MODEL_DIR> --ram-cap-gb 44.0 --mode strict-exact --suite exact_smoke --out my_exact.json
```

## Included Raw Logs (`benchmarks/logs/`)

- `acc_44G.json` — 64 GB (`44 GiB` cap) default Adaptive mode on the 8 short-thinking + 2 Python coding prompts (`8/8` accuracy, `2/2` AST + unit tests, `7.22 tok/s` avg decode, `198.85 s` total wall-clock, `2,955` NVMe expert reads across `957` tokens).
- `acc_22G.json` & `smoke_ada22.json` — 32 GB (`22 GiB` cap) default Adaptive mode on the same 8+2 suite (`8/8` accuracy, `2/2` AST + unit tests, `5.78 tok/s` avg decode on merged repo `smoke_ada22.json`, `235.39 s` total wall-clock).
- `smoke_ada44.json` — Post-merge 64 GB smoke check verifying auto-loaded `data/par_comp_1214_r32.pt` and prefix cache hits (the single local absolute path in `par_comp_path` was normalized to `data/par_comp_1214_r32.pt`; all metrics and outputs are unmodified).
- `smoke_exact22.json` — Post-merge 32 GB `--strict-exact` smoke check confirming `is_raw: true` and all adaptive flags strictly OFF (`think_v1_on`, `think_v2_on`, `sys_prefix_cache_on`, `par_attn_moe_on` all `false`, `1.61 tok/s` cold first 16 tokens).
- `v2_44G.json` & `v2_22G.json` — Fixed 318-token cold-start cross-domain thinking runs (`P1_zh_explain` + `P2_en_code`, `effort=high`, `max_new=160` each).

## Honest Scope & What Is Not Benchmarked Yet

- These logs cover compact local reasoning, refusal, code-execution, and cross-domain latency suites — **not** full multi-hour academic benchmarks (such as GPQA Diamond, LiveCodeBench, or SWE-bench) against the official API.
- Why `ilq_ssd` is much smaller than `240 experts/token`: `ilq_ssd` counts **only cold NVMe disk misses**, not total experts evaluated. Most active experts are served directly from resident host RAM (`3.50 bpw` + `K256` slots) and dynamic GPU Hot-Hubs (`110` slots on 8 GB VRAM), while Adaptive mode also uses confidence-gated partial routing on high-margin tokens before escalating to Tier-1 / Tier-2 Top-6 verification.
- On an 8 GB GPU, `--strict-exact` keeps 100% of MoE expert weights in untouched native `MXFP4_RAW` with exact Top-6 routing, while `lm_head` uses mixed INT4-g128 (`92.1%`) / INT8 (`7.9%`) and `diet_balanced` quantizes `wq_b/wo_b` across `40/40` layers plus non-core `o_a`/shared experts to INT4 to fit in 8 GB VRAM (`>= 24 GB` VRAM automatically switches attention to full native `all_fp8`).
