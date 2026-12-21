# CausalElastic-750B

English | [简体中文](./README_CN.md)

**Run the official `DeepSeek-V4.1-Flash-1214` (748B / `475.26 GiB`) checkpoint directly on Windows consumer PCs from an 8 GB GPU + 32 GB / 64 GB RAM — zero third-party GGUF downloads, 0 bytes written to disk by default, and two clearly separated accuracy/speed tiers:**

- **Default Adaptive Mode (confidence-gated sparse routing + online in-RAM `3.50 bpw` transcode)**: **`4.4–5.8 tok/s`** (32 GB RAM) / **`6.4–7.2 tok/s`** (64 GB RAM) decode in thinking mode (`3.87 / 4.81 tok/s` end-to-end incl. prefill on the 8-prompt suite; `11.9–13.1 tok/s` warm flat road on 64 GB). This mode gets its speed by serving resident experts + `K256` skeletons on high-margin tokens and escalating to full Top-6 NVMe reads when confidence/mass gates trip — **64 GB holds substantially tighter parity than 32 GB** (on 32 GB, disabling gating outright drops 0-SSD parity to `68.75%` Top-1 on sudden domain jumps).
- **Strict Exact MoE Mode (`--strict-exact`, full 40-layer Exact Top-6 native `MXFP4_RAW`)**: **`1.79 tok/s`** (32 GB RAM) / **`2.48–2.55 tok/s`** (64 GB RAM) on an 8 GB GPU — zero expert skipping and zero MoE weight compression. *(Precision note: `lm_head` uses mixed INT4-g128 (`92.1%`) / INT8 (`7.9%`) to stay compact in VRAM, and on 8 GB GPUs `diet_balanced` quantizes `wq_b`/`wo_b` across all 40 layers plus non-core `o_a`/shared experts to INT4; `>= 24 GB` VRAM uses full native `all_fp8` attention. Switching to Strict mode in the Web UI automatically pauses lossy `3.50 bpw` GPU Hot-Hubs so CPU `MXFP4_RAW` routing is not mixed with lossy GPU hubs.)*
- **Strict read-only official mount, 0 GB extra disk cache by default**: Reads the untouched `475.26 GiB` official safetensors strictly read-only (`0 bytes` written to disk; online `3.50 bpw` transcoding happens in host RAM only, cold-booting in `20–34 s` offline in Airplane Mode). An optional, disabled-by-default CLI helper (`engine/build_v41_cache.py`) exists only if a user chooses to pre-build a `~221.5 GiB` disk cache to reduce cold transcode overhead.
- **Reproducible harness & raw logs included**: See [`benchmarks/run_bench.py`](./benchmarks/run_bench.py) and [`benchmarks/logs/`](./benchmarks/logs/) for the exact CLI harness and unmodified JSON run logs (measured on an entry-level 8 GB consumer GPU + 64 GB RAM capped at `22 / 44 GiB` + single PCIe Gen4 NVMe on Windows 11). Full multi-hour academic benchmarks (GPQA, LiveCodeBench, SWE-bench) vs the official API have **not** been run yet.
- **Full inference features & hardware scaling**: Full 40-layer routing, native thinking-effort control (`20 / 50 / 75 / 100`), parallel tool calling, tiered 1M context (`116.3 MiB` VRAM for 128K), instant Web UI switching (`Adaptive ↔ Preview` in 0 ms), standard OpenAI `/v1` API (OpenCode, Cline, DeepSeek Harness), and automatic GPU Hot-Hub / FP8 attention scaling on 16–80 GB GPUs and 64–512 GB workstations.

*(Note: the engine's non-uniform 40-layer residency, 7 spine layers, 14-layer parallel overlap, and `K256` periphery skeleton pool grew out of direct profiling of `748B`'s working set and intra-expert neuron structure. The repo also includes a standalone 3D live-routing viewer with a read-only `MXFP4` weight-slice microscope. Feel free to skip the anatomy details in the [Appendix](#appendix-exploratory-748b-internal-profiling-snapshots) if you only want to run the model.)*

![DeepSeek-V4.1-Flash 748B 40-Layer 15,360-Expert 3D Causal Atlas](./assets/atlas_3d_overview.png)
*▲ Standalone offline 3D Causal Atlas (`atlas/global_causal_3d_explorer_v41.html`): all 40 layers × 384 routed experts (15,360 total) plus the dual L1/L14 196B Engram rings. Connect to the local server for live chat and instant mode switching.*

---

## Three Operating Modes (Web UI Switching · Auto RAM Scaling)

The server auto-detects your host RAM (`32 / 64 / 128 / 512 GB`) and free VRAM, and exposes **3 clearly scoped modes** in the Web UI (`Adaptive ↔ Preview` share resident RAM for an **instant 0 ms switch**; switching to `Strict Original Precision` reloads resident CPU RAM slabs):

| Mode | Default | Measured Speed (8 GB Consumer GPU) | Intended Use & Honest Boundary |
| --- | :---: | --- | --- |
| **Strict Original Precision** (`exact` / `--strict-exact`) | Optional | `2.48–2.55 tok/s` (64 GB)<br>`1.79 tok/s` (32 GB) | Full 40-layer Exact Top-6 routing with zero expert skipping; switching in the Web UI reloads CPU RAM slabs to `MXFP4_RAW` and pauses lossy `3.50 bpw` GPU Hot-Hubs, while launching with `--strict-exact` also loads untouched native `4.25 bpw MXFP4` GPU Hot-Hubs (`>= 24 GB` VRAM uses full native `all_fp8` attention; `8 GB` uses `diet_balanced` INT4 on `40/40` `wq_b/wo_b` plus non-core `o_a`/shared experts, and `lm_head` uses mixed INT4/INT8; `0.0` exact match refers to parity under the same attention/head diet). **For strict baselines and ablation checks.** |
| **Dynamic-Precision Adaptive** (`turbo_lossy`) | **Default** | `5.27–6.27 tok/s` (64 GB, flat `11.9–13.1`, post-think code writeout up to `11.92`)<br>`4.07–4.95 tok/s` (32 GB, flat `6.8–8.5`)<br>Thinking-mode opt. in `1d` below (`64 GB` `6.37–7.22`, `32 GB` `4.42–5.78 tok/s` decode; 8-prompt wall-clock **`-30.5% / -33.3%`**) | **Approximate fast path for interactive chat, thinking, and coding.** Trades strict Top-6 exactness for throughput via resident `3.50 bpw` + `K256` corridors and confidence-gated NVMe escalation (**64 GB is substantially closer to exact than 32 GB**); reproduces the official `2,757`-token SVG pixel-identically (`max_abs = 0`) when continuing from the same `13.9K` thinking trace. |
| **0-SSD Circuit Preview** (`preview`) | **Off by default** | Warm short ZH **`12.59 tok/s`** (64 GB)<br>**`12.15 tok/s`** (32 GB) | Disables disk-backed gate verification (`tau=0`, pure `0-SSD`). **Only for fast smoke tests, watching 3D routing, and brief warm chat — NOT for coding or long tasks** (cold code jumps cause typos on 64 GB and early loop-stop on 32 GB). Every reply card carries a permanent watermark banner. |

### Core Mechanics (Dynamic-Precision Adaptive Mode)
- **Uniform 40-Layer High Precision + Online-Evicted Top-256 Periphery Pool (0 GB Extra Disk Cache)**: Streams official `MXFP4` shards directly and builds resident SIMD slots on the fly — **32–256 GB PCs uniformly run all 40 layers at `3.50 bpw` (`ALL_Q3_G64`: 3-bit weights + `2×fp16` scale/min per 64 weights = `28 B/64w`, `14.77 MiB`/expert, `~221.5 GiB` full model)**, carving `~16%` of full slots (capped at `400` full slots = `3,600` `K256` slots) into **9×** as many Top-256 periphery skeleton slots (`FMT_Q3_K256`, `1.64 MiB` each = exact `1/9` of a full expert; identical RAM footprint). Evicted full experts are zero-recompress compacted by online activation EMA into an isolated table used only in the S=1 fast corridor (never inside Exact / Tier 1 / Tier 2 verification). **512 GB workstations keep all 15,360 experts in untouched `4.25 bpw` native `MXFP4` (0% MoE compression)**.
- **Dynamic GPU Hot-Hubs (RAM-Matched `3.50 bpw` Default / Untouched `4.25 bpw MXFP4` in Strict Exact)**: In default adaptive mode, spare VRAM automatically fills with **RAM-matched `3.50 bpw` dynamic GPU Hot-Hubs** (**`110` slots** / `1.60 GiB` measured on 8 GB GPUs, scaling monotonically to `~365–4,833` computed slots on 12–80 GB GPUs). Between turns, hot experts promote directly from host RAM over PCIe without re-reading the SSD (`72–143` live swaps/turn, reaching **`24.9%–34.8%`** GPU hub hit rate on an 8 GB GPU). Launching with `--strict-exact` or on a `512 GB` workstation automatically uses **untouched `4.25 bpw` native `MXFP4` GPU Hot-Hubs**.
- **Two-Stage Confidence-Gated Escalation + Mass-Aware Guard + Transient `MXFP4_RAW` + Async Drip**:
  - **Fast Corridor & Token-Class Gate (baseline & post-`</think>` rules; default Adaptive adds `1d` draft gating inside `<think>`)**: Confident tokens (`margin >= 1.2`) glide on the resident corridor; baseline `0.50×tau = 0.60` punctuation relaxation applies only to pure punctuation/whitespace pairs, while **final answer / code / SVG tokens stay locked at full `tau = 1.2`**. **64 GB+ (`>= 1,800` full slots)** enables a pure `0-SSD` fast corridor (`min_k=0, mass_floor=0.0`) paired with a **mass-aware `mean_mass` guard** (`< 0.30` requires `margin >= 4.5`, `< 0.42` requires `>= 3.0`, `< 0.52` requires `>= 2.0`), shared by both `S=1` and `Suffix-PLD (S=5)` (and pausing `S=5` drafts while cold `< 0.38`). **32 GB (`< 1,800` slots)** keeps `min_k=1` + the 7-layer spine (`L0, 1, 2, 14, 15, 38, 39`) + a baseline `35%` mass floor (lowered to `0%` when default `think_fast_gate` is enabled; see `1d`).
  - **Two-Stage Escalation (Tier 1 → Tier 2)**: Gated tokens confirm with **Tier 1** (`e7=3, mid=1, mf=0.50` full-expert mass, with non-raw speculative lookahead disabled during breakouts to avoid NVMe contention), escalating to **Tier 2 Full 40-Layer Exact Top-6** only if `margin < 0.45` (confirm) or `< 0.90` (flip) — see `1d` for default `<think>` thresholds.
  - **Zero-Transcode Transient `MXFP4_RAW` Admission (2-Hit + 256-Token Decay)**: First-strike cold misses during breakouts execute transiently at untouched **`MXFP4_RAW`** (0 transcode, 0% quantization error, 0 Main RAM eviction; filtering **`61.9%–81.0%`** of one-shot misses). Only recurring 2nd-hit misses promote into `3.50 bpw` RAM, and miss counts decay (`>>= 1`) every 256 tokens so long generations never saturate.
  - **Async DMA Drip-Warming + `prompt_mass` Seeding**: One below-normal-priority thread performs pure NVMe DMA reads only; prompts with `N >= 8` take zero-eviction streaming prefill and seed their per-layer top-6 missing `prompt_mass` experts into the drip queue, batch-transcoded between tokens by the main thread.
  - **Dual-Phase Sampling Stabilizer**: Keeps official `T=1.0, top_p=0.95` inside `<think>` and tightens automatically to **`T=0.25, top_p=0.90`** once `</think>` closes; keeps **`repetition_penalty = 1.0`** in both thinking and chat modes (matching official DeepSeek-V4.1 so single-token coordinates and `.` are never penalized; runaway loops are guarded by `echo_repeat` and degenerate-loop detection).

---

## Measured Benchmarks (Entry 8 GB Consumer GPU · Single PCIe Gen4 NVMe · 0 GB Extra Disk Cache)

Every number below was measured end-to-end in isolated fresh subprocesses on Windows 11 (8 GB consumer GPU + 64 GB RAM capped at `22 / 44 GiB` + single PCIe Gen4 NVMe) directly off untouched read-only `DeepSeek-V4.1-Flash-1214` (`475.26 GiB`, 48/48 shards unmodified, **0 GB extra disk cache**). Run [`benchmarks/run_bench.py`](./benchmarks/run_bench.py) locally to reproduce, or inspect the unmodified run logs in [`benchmarks/logs/`](./benchmarks/logs/). *(Scope boundary: these are compact local accuracy, refusal, coding, and latency suites — full multi-hour GPQA / LiveCodeBench / SWE-bench evaluations against the official API have not been run yet.)*

### 1. Adaptive vs Circuit Preview vs Strict Native `MXFP4` Baseline

| Mode / RAM Profile | Resident Precision Stack (0 GB Extra Cache) | Direct Boot | 48-Token Pure `0-SSD` Parity (Post-500T Churn, vs Native Top-6) | Measured Decode Speed (150–200T Cross-Domain) | Peak RSS / VRAM | Key Stability Metrics |
| --- | --- | --- | --- | --- | --- | --- |
| **64 GB · Default Adaptive (`44G` Sealed)** | **All-40L `3.50 bpw` (`2,245` full) + `3,600` `K256` (`5,845` total)** + `110` dynamic `3.50 bpw` GPU Hubs + `0-SSD` corridor + mass-aware guard + transient `MXFP4_RAW` + Async Drip | **`33.8 s`** | Ungated **`K256=ON`**: **`Top-1 = 100.00%`** (`48/48`), **`meanKL = 0.02317`**, `maxKL = 0.301` *(**`5.39×`** lower than `K256=OFF` `0.12483`)* | **Chat SVG**: **`6.08 tok/s`** (flat **`13.08`**)<br>**Chat ZH**: **`6.27 tok/s`** (flat **`12.97`**, `TTFT 8.0 s`)<br>**Cold-Switch Think (1st 150T)**: **`5.27 tok/s`** (flat **`11.92`**, `12` flips corrected) | **`39.27 GiB`** / **`6.69 GiB`** | Sealed `<= 44.0 GiB`; dynamic GPU hub hit rate **`29.0%–32.0%`** (`78–143` swaps/turn); `0` I/O errors |
| **32 GB · Default Adaptive (`22G` Sealed)** | **All-40L `3.50 bpw` (`954` full) + `1,629` `K256` (`2,583` total)** + `110` dynamic `3.50 bpw` GPU Hubs + spine floor + transient `MXFP4_RAW` + Async Drip | **`20.2 s`** | Ungated **`K256=ON`**: **`Top-1 = 68.75%`** (`33/48`), **`meanKL = 1.16624`**, `maxKL = 5.168` *(**`2.00×`** lower than `K256=OFF` `2.33474`)* | **Chat SVG**: **`4.95 tok/s`** (flat **`7.74`**)<br>**Chat ZH**: **`4.70 tok/s`** (flat **`8.48`**, `TTFT 9.2 s`)<br>**Cold-Switch Think (1st 150T)**: **`4.07 tok/s`** (flat **`6.78`**, `7` flips corrected) | **`21.23 GiB`** / **`6.69 GiB`** | Sealed `<= 22.0 GiB`; dynamic GPU hub hit rate **`24.9%–34.8%`** (`72–143` swaps/turn); `0` I/O errors |
| **0-SSD Circuit Preview (`preview`)** | Gate disabled (`tau=0`, pure `0-SSD`; 64 GB `max_k=4` + 14L par, 32 GB `max_k=6` seq) | 0 ms switch | Smoke-test / 3D routing only; no quality guarantee | **64 GB warm short ZH**: **`12.59 tok/s`** (`TTFT 7.4 s`, fluent)<br>**32 GB warm short ZH**: **`12.15 tok/s`** (`TTFT 8.9 s`, readable) | Same as above | `0` sync SSD reads during decode (GPU hub hit `24.1%–25.2%`); **cold Python jump** *(dedicated check)*: syntax typos on 64 GB (`11.67 tok/s`), early loop-stop on 32 GB (`12` tokens) |
| **Strict Baseline (`--strict-exact`)** | All 15,360 **MoE experts 0%-compression native `MXFP4_RAW`** + full 40-layer Exact Top-6 + untouched `4.25 bpw` GPU Hubs *(8 GB uses `diet_balanced` INT4 attention)* | **`28.1 s`** | **`0.0` exact match** (same attention diet) | **`2.48–2.55 tok/s`** (64 GB) / **`1.79 tok/s`** (32 GB) | `42.3 GiB` / `6.35 GiB` | `0.0` max logit diff vs layer-outer reference |

#### 1b. Same-Thinking-Trace 14K Long-Context Fidelity Check (64 GB · Default Adaptive)
To separate thinking-budget length from engine fidelity, we prefilled the exact **`13,875`-token** official single-shot `low (50)` thinking trace (`13,987` tokens total with prompt and `</think>`) into **64 GB Default Adaptive (`44.0 GiB` sealed, 0 GB extra disk cache)** and let it generate only the final `2,757`-token SVG:
- **14K lossless prefill**: `13,987` tokens in **`426.9 s` (`32.8 tok/s`)**, first token `'<'` probability `0.99941`;
- **Answer decode speed**: `2,757` tokens in **`231.3 s` (`11.92 tok/s`, peak segment `16.66 tok/s`)**, breakout rate just **`1.6%` (`43 / 2,757`, `T2 = 14`, `T1→T2 = 1`)**, `Suffix-PLD` emitted `82.5%` (`avg 4.25`), transient exact ratio **`81.0%` (`2,386 / 2,946`)**, `PeakRSS = 43.55 GiB` / `PeakVRAM = 6.859 GiB`;
- **Exact fidelity**: strict `xml_ok = True` (`102 / 102` tags), **`0` canonical XML diff lines** (ignoring comments, whitespace, and attribute order), and **pixel-identical render (`max_abs = 0` at `1200 × 800 × 3`)** against the official 1-shot render — faithfully applying both late-thinking edits (simplified webbed feet and ground line `y=338→332`).
- *(Scope note: this 14K run was captured on the same mass-aware guard + `rep_penalty=1.0` build immediately prior to enabling dynamic GPU Hot-Hub promotion. Because the official `13.9K` thinking trace already contained the SVG draft, `11.92 tok/s` reflects post-thinking code/SVG writeout with high PLD acceptance (`82.5%`), not from-scratch thinking speed; this verifies 14K final-answer fidelity rather than from-scratch ideation speed.)*

![14K Same-Thinking-Trace Pixel-Exact SVG Comparison vs Official](./assets/pelican_14k_pixel_exact_vs_official.png)
*▲ Left: local 64 GB Default Adaptive mode (`44 GiB` sealed, `0 GB` extra disk cache) continuing from the exact official `13.9K` thinking trace (unedited SVG output). Right: official 1-shot `low (50)` render. Both renders are pixel-identical at `1200 × 800 × 3` (`max_abs = 0`; the `6,774` vs `5,975` character count difference reflects XML comments and indentation only, with `0` canonical XML diff lines).*

#### 1c. Periphery `K256` Pool Controlled A/B (After 500T Cross-Domain Churn · Frozen Cache `cache_diff=0` · Pure `0-SSD` Ungated)

| RAM Tier (Resident `K256`) | Mode | 48-Token Speed | `K256` Hits | Weight Mass | Active Experts `k` | `meanKL` (vs Native Top-6) | `Top-1` Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **64 GB** (`1,425 / 3,600`) | `K256 = OFF` | `11.15 tok/s` | `0` | `55.8%` | `3.05 / 6` | `0.12483` | `95.83%` |
| **64 GB** (`1,425 / 3,600`) | **`K256 = ON`** | **`11.20 tok/s`** (`+0.4%`) | **`2,059`** | **`66.7%`** | **`4.20 / 6`** | **`0.02317` (`5.39×` lower)** | **`100.00%` (`+4.17%`)** |
| **32 GB** (`1,629 / 1,629`) | `K256 = OFF` | `28.69 tok/s` | `0` | `6.2%` | `0.37 / 6` | `2.33474` | `52.08%` |
| **32 GB** (`1,629 / 1,629`) | **`K256 = ON`** | **`25.21 tok/s`** (`-12.1%`) | **`5,110`** | **`29.2%`** | **`3.08 / 6` (`8.3×`)** | **`1.16624` (`2.00×` lower)** | **`68.75%` (`+16.67%`)** |

#### 1d. Thinking-Mode Engineering Optimization (System-Prompt Prefix Cache + Tiered Gating · 0 GB Extra Disk)

Profiling cold thinking-mode turns exposed two pure systems bottlenecks: repeated cold SSD prefill of the shared system prompt on every new short question, and overly strict rollback gating inside `<think>` drafts (`64.5%–75.0%` of rollbacks re-emitted the exact same top-1 token). Default Adaptive mode now enables three **pure inference-engineering optimizations** (in `engine/runtime.py` and `engine/kernels/prefix_wall.py` — **`0` C++ edits, `0` model pruning, `0` extra external files, `0 GB` extra disk cache**; `--strict-exact` keeps **all flags OFF with zero pollution**):

- **System-prompt prefix cache (`sys_prefix_cache`)**: After turn 1 prefill, slices the even-aligned KV prefix before `<｜User｜>` with zero extra prefill pass (guarded by `total_len <= 128`; restores in `~1.6–1.9 ms`), cutting 8-prompt prefill latency by **`55.5%–56.0%`**. *(Disabled on `--strict-exact` due to minor floating-point variance from resetting `score_state` / split reduction vs full recompute.)*
- **Draft-only fast gate (`think_fast_gate v1`)**: Inside `<think>` only, relaxes the synonym rollback margin (`1.2 → 0.55`), lowers the Tier-2 flip escalation threshold from `0.90` to `0.50`, and skips redundant Tier-2 3rd passes when Tier-1 already confirms the fast-path token (protected tokens with `margin < 0.25` still escalate). Digits, arithmetic/code operators, truth/negation words, multi-byte UTF-8 fragments, and `</think>` stay strictly protected at `1.2`. On 32 GB (`22G`), also lifts the flat-road `mass_floor = 0.35` forced disk read. **After `</think>`, the final answer restores `100%` original strict serial gating.**
- **Wide-RAM tier boost (`max_experts >= 1,800`, e.g. 64 GB / `44G` only)**: Inside `<think>` only, adds `p1_fast` gating, curbs blind `corridor_guard` rollbacks and spine retry width (`edge_top_n: 3 → 2`), skips Tier-2 on non-protected Tier-1 flips, and enables 14-layer `par_attn_moe` overlap (auto-loading bundled `data/par_comp_1214_r32.pt`, reverting to serial immediately after `</think>`). Kept OFF by default on tight-RAM 32 GB (`22G`) profiles to prevent excessive draft-length inflation (`+44.4%` with `v2+par`) and repetition.

**1) 8 finished short thinking prompts + 2 Python coding prompts (`effort=20`, incl. 2 false-premise traps; isolated subprocesses):**

| Profile | Build | 8-Prompt Acc (Traps) | 2 Python (`ast` / Asserts) | Prefix Hits | 8-Prompt Prefill | 8-Prompt Decode | 8-Prompt Total Wall-Clock | Decode `tok/s` |
| --- | --- | :---: | :---: | :---: | ---: | ---: | --- | --- |
| **64 GB (`44G`)** | Baseline | `8/8` (`2/2`) | — | `0/8` | `147.26 s` | `136.29 s` | `286.03 s` | `5.50` |
| **64 GB (`44G`)** | **Optimized** *(v1+v2+pw+par)* | **`8/8` (`2/2`)** | **`2/2` (`8/8`)** | `7/8` | **`65.50 s` (`-55.5%`)** | `131.53 s` (`-3.5%`) | **`198.85 s` (`-87.18 s, -30.5%`)** | **`7.22` (`+31.3%`)** |
| **32 GB (`22G`)** | Baseline | `8/8` (`2/2`) | — | `0/8` | `175.31 s` | `174.88 s` | `352.84 s` | `4.13` |
| **32 GB (`22G`)** | **Optimized** *(v1+pw)* | **`8/8` (`2/2`)** | **`2/2` (`8/8`)** | `7/8` | **`77.09 s` (`-56.0%`)** | **`156.29 s` (`-10.6%`)** | **`235.39 s` (`-117.45 s, -33.3%`)** | **`5.78` (`+40.0%`)** |

**2) Fixed `318`-token cold-start cross-domain thinking (ZH explain + EN Python, `effort=high`, `max_new=160` each):**
- **64 GB (`44G`, full stack incl. prefix cache)**: `3.62 → 6.37 tok/s` (**`+76.0%`**, `8.55 tok/s` on ZH), total wall-clock `130.69 → 81.98 s` (**`-37.3%`**), `ilq_ssd` reads `5,492 → 2,022` (**`-63.2%`**), peak RSS `37.59 GiB`.
- **32 GB (`22G`, `v1` standalone, before prefix cache)**: `2.71 → 4.42 tok/s` (**`+63.1%`**), total wall-clock `165.39 → 120.27 s` (**`-27.3%`**), `ilq_ssd` reads `9,182 → 5,471` (**`-40.4%`**), peak RSS `20.94 GiB`.

> *Attribution & scope*: All raw logs for this section are included in [`benchmarks/logs/`](./benchmarks/logs/) (`acc_44G.json`, `acc_22G.json`, `smoke_ada22.json`, `smoke_ada44.json`, `smoke_exact22.json`, `v2_44G.json`, `v2_22G.json`). Note that `ilq_ssd` counts **cold NVMe expert misses only** (not total active experts — most active experts are served from resident RAM + GPU Hot-Hubs, alongside Adaptive confidence-gated partial routing on high-margin tokens). `Decode tok/s` is `(total_tokens - 8) / decode_s` excluding TTFT/prefill (end-to-end throughput incl. prefill is `4.81 / 3.87 tok/s`; total wall-clock includes `~1.8–2.6 s` of per-turn overhead/wait). Most of the 8-prompt wall-clock reduction comes from prefix caching (`93.8%` on 64 GB, `83.6%` on 32 GB of saved time), while draft lengths rose (`757 → 957` tokens `+26.4%` on 64 GB, `731 → 912` `+24.8%` on 32 GB); broader academic benchmarks (GPQA / LiveCodeBench) are left to future work. These speedups are **pure inference-engineering optimizations**, separate from the interpretability findings in the Appendix below.

> **Honest performance notes**:
> - All speeds above use **zero extra disk cache** in fresh isolated subprocesses directly off official safetensors (`TTFT ~8.0–9.2 s` for a 21-token prompt, `~16.4–20.1 s` for a 61-token prompt; `6.69 GiB` is peak allocated PyTorch VRAM). With dynamic GPU Hot-Hub promotion active, **64 GB strictly outperforms 32 GB on every single metric**: Chat SVG `6.08` vs `4.95`, Cold-Switch Think `5.27` vs `4.07`, Chat ZH `6.27` vs `4.70`, Preview `12.59` vs `12.15 tok/s`, flat road `11.9–13.1` vs `6.8–8.5 tok/s`, and ungated 48-token `meanKL` roughly **`50×` lower** (`0.02317` vs `1.16624`). *(Optional: no prebuilt cache is needed; users with ample spare NVMe can pre-fold `~221.5 GiB` via `engine/build_v41_cache.py` and pass `--cache-dir` at launch to cut cold-turn transcode overhead — see Quickstart.)*
> - **Why 32 GB ungated `SVG48` reads `68.75%`**: that probe intentionally disables all gating and disk reads immediately after a 150-token Chinese science turn — right when the `110` dynamic GPU Hot-Hubs have just warmed to Chinese (`34.8%` hit rate) — before abruptly jumping back to English SVG. With only `954` full slots (`~6.2%` of all experts) on 32 GB, the warm-domain bias lowers ungated `0-SSD` parity (whereas 64 GB's `2,245` full slots + `K256` hold `100.00%` / `meanKL = 0.02317`). In default adaptive mode, the confidence gate and mass-aware guard catch most abrupt domain switches (`8/8` + `2/2` on the `1d` suite), though margin gating is heuristic rather than a mathematical guarantee and cold domain jumps on 32 GB can still occasionally slip a high-confidence wrong token (use `--strict-exact` when deterministic zero-skip routing is required).
> - **About DeepSeek-V4.1 native thinking length & efficiency**: The official thinking process is oriented around repeatedly calling tools to inspect and revise its work (and even in tool-free single-shot prompts, it drafts, checks, and revises repeatedly inside `<think>`), which makes its thinking traces inherently very long — even at `low (50)`, single-shot prompts can spontaneously think for over `13,875` tokens (and `20,000–35,000+` on harder tasks). While this ultra-long thinking does improve output quality to a degree, generating such a long trace in a single turn also lowers the model's practical working efficiency. Uncapped thinking on an entry-level 8 GB GPU can take tens of minutes to over an hour before the final answer begins (this reflects the model's native thinking length, not a stalled engine). To balance quality and efficiency, the Web UI provides a **Thinking Soft Cap (`2K / 4K / 8K / Unlimited`) with realistic wait-time guidance** (default: `effort=50` + `4K` soft cap): short tasks finish untouched, complex tasks smoothly close `</think>` at a sentence boundary so final answers complete un-truncated, and the OpenAI API also accepts `max_thinking_tokens` (and lower `reasoning_effort`).

---

### 2. Exact Prefill & Multi-Turn KV Reuse (`0.0` Max Logit Diff)

| Optimization | Measured Workload | Baseline | Optimized | Speedup / Restore | Logit Max Abs Diff | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Layer-by-Layer Streaming Prefill** (auto for `N >= 8`) | `1,177`-token long prompt | `254.73 s` (`4.62 tok/s`) | **`42.17 s`** (`27.91 tok/s`) | **`6.04×`** | **`0.0`** (`16/16` exact) | `0` RAM cache evictions; flat RSS on both short and long prompts |
| **Causal Light-Cone 19-Layer Skip (`L21..L39`)** | `3,200`-token needle-in-a-haystack | `149.97 s` (`21.34 tok/s`) | **`108.88 s`** (`29.39 tok/s`) | **`1.38×`** (`~1.67×` at 8K, up to **`~1.90×`** on 32K–128K+) | **`0.0`** (window KV & `16/16` exact) | Exploits the 4-source KV topology to skip `29.36%` of cold NVMe reads; both buried codes (`ORBIT-9183`, `ZENITH-4627`) retrieved verbatim |
| **4-Source-Layer Prefix KV + Engram Hash Wall** | `1,536t` prefix + `64t` suffix (128-aligned) | `59.66 s` cold prefill | **`11.36 s`** (`1.59 ms` restore) | **`5.25×`** | **`0.0`** (`16/16` exact) | Snapshot uses just **`6.82 MiB`** host RAM (bounded `<= 256 MiB`) |
| **4-Source-Layer Prefix KV + Engram Hash Wall** | `1,536t` exact prefix hit (`0` suffix) | `~47 s` cold prefill | **`1.67 ms`** RAM restore | **Cache hit** (avoids cold prefill) | **`0.0`** | Arbitrary `1,500t+64t` boundary also gets `4.96×` append / `1.93 ms` cache restore |

---

### 3. Hardware Scaling & Upgrade Guide: **More VRAM Drives Speed, More RAM Elevates Stability & Precision** (`--diet auto --gpu-hubs-gb -1`)

A plain-English rule of thumb for hardware scaling (`8 GB` is the measured entry baseline; `12–80 GB` entries list the default `3.50 bpw` dynamic GPU Hot-Hub slot counts computed by `resolve_gradient_hardware_plan`, with per-turn promotion budgets scaled proportionally — with more VRAM and host RAM, more experts stay resident, attention precision steps up, disk reads drop, and both speed and parity approach strict original precision):
- **Want higher speed → upgrade GPU VRAM first**: Every extra VRAM tier automatically packs hundreds to thousands more **RAM-matched `3.50 bpw` dynamic GPU Hot-Hubs** onto the GPU (`110` measured on 8 GB → `~365` on 12 GB → `~601` on 16 GB → `~950` on 24 GB → `~1,504` on 32 GB), swapping hot experts live from host RAM between turns to slash CPU bottlenecks. *(Note: only `8 GB + 32/64 GB` is benchmarked directly on-device; higher tiers are calculated from the allocator. Pairing a large GPU with a slow NVMe or `32 GB` RAM can still bottleneck during cold cross-domain disk reads; larger VRAM shines most once hot experts are cached and on the warm flat road.)*
- **Want higher coverage & steadier speed → both 32 GB and 64 GB run uniform all-40L `3.50 bpw`; 64 GB doubles capacity & unlocks `0-SSD`**: A 32 GB PC already runs uniform all-40L `3.50 bpw`; upgrading to 64 GB RAM more than doubles total resident slots (`954 + 1,629` → `2,245 + 3,600`), unlocks the pure `0-SSD` fast corridor, lifts post-churn ungated `0-SSD` `Top-1` from `68.75%` to `100.00%` (`meanKL` drops `1.16624` → `0.02317`, `~50×` lower), and lifts warm flat road from `6.8–8.5` to `11.9–13.1 tok/s`.

| GPU VRAM | Default Attention Diet / Dynamic `3.50 bpw` GPU Hot-Hubs | Scaling Behavior |
| --- | --- | --- |
| **8 GB** (entry consumer GPU) | `diet_balanced` / **`110` slots measured** (`1.60 GiB`, allocator est `95`) | Live measured peak allocated `VRAM 6.69 GiB`; `24.9%–34.8%` dynamic hit rate |
| **12 GB** (e.g. RTX 3060 / 4070) | `diet_balanced` / **`~365` slots** (`5.26 GiB`, `~3.3×` hubs) | Dedicates 100% of extra +4 GB VRAM straight into dynamic GPU Hot-Hubs for immediate speedup |
| **16 GB** (e.g. RTX 4070 Ti Super / 4080) | `diet_plus_ob_fp8` / **`~601` slots** (`8.67 GiB`, `~5.5×` hubs) | Spends ~15% of extra VRAM upgrading `wo_b` to FP8, 85% expanding dynamic GPU Hot-Hubs |
| **24 GB** (e.g. RTX 3090 / 4090) | `all_fp8` (`>= 22.5 GiB` threshold) / **`~950` slots** (`13.70 GiB`, `~8.6×` hubs) | Full native FP8 attention + nearly 1,000 dynamic GPU Hot-Hubs |
| **32 GB** (e.g. RTX 5090) | `all_fp8` / **`~1,504` slots** (`21.69 GiB`, `~13.7×` hubs) | Dramatically cuts CPU/NVMe traffic |
| **48–80 GB** (Workstation / DC) | `all_fp8` / **`~2,614–4,833` slots** (`37.69–69.69 GiB`) | `~17%–31%` of all 15,360 experts dynamically resident on GPU (native `4.25 bpw MXFP4` under `--strict-exact`) |

Host RAM budgets scale monotonically as well:
- **32 GB PC** (`--ram-cap-gb 22.0`): Hard-sealed `<= 22.0 GiB` (`21.23 GiB` peak measured), uniform all-40L `3.50 bpw` **`954` full + `1,629` `K256` periphery slots** + `110` dynamic GPU hubs, `20.2 s` direct boot, `4.07–4.95 tok/s` baseline cross-domain (`6.8–8.5 tok/s` flat road; `4.42–5.78 tok/s` with `1d` thinking opt.).
- **64 GB PC** (`--ram-cap-gb 44.0`): Hard-sealed `<= 44.0 GiB` (`39.27 GiB` short-bench peak, `43.55 GiB` on 14K context), uniform all-40L `3.50 bpw` **`2,245` full + `3,600` `K256` periphery slots** + pure `0-SSD` fast corridor + `110` dynamic GPU hubs, `33.8 s` direct boot, `5.27–6.27 tok/s` baseline cross-domain (`11.9–13.1 tok/s` flat road, `11.92 tok/s` post-thinking SVG writeout; `6.37–7.22 tok/s` with `1d` thinking opt.).
- **128–256 GB PC**: Scales all-40L `3.50 bpw` slots to `6,000–15,360`, pushing `S=1` steadily toward the zero-miss compute ceiling (`12–15+ tok/s`).
- **512 GB Workstation** (`--ram-cap-gb 0` auto-detect): Automatically detects high RAM and preloads all 15,360 untouched **0%-compression `MXFP4_RAW`** experts directly in RAM.

---

## Appendix: Exploratory 748B Internal Profiling Snapshots

> **Scope & reproducibility note**: This appendix and the bundled offline 3D Atlas (`atlas/global_causal_3d_explorer_v41.html`) are **static exploratory profiling snapshots** from prior research runs. They are decoupled from the inference engine (the runtime never reads circuit or atlas coordinates from the HTML; it only uses `data/routing_prior_v41.npz`, online EMA, and fixed spine layers). Standalone scripts to reproduce these exploratory ablations are not bundled in this repository yet. Note also that the bundled HTML records two expert-activity counts (`11,588` vs `14,589` active experts) from two different prompt-set census passes, and `N=120` `L14 Engram` gate separation reflects N-gram familiarity/OOD differences on real vs fabricated terms rather than a general-purpose truthfulness classifier. All measurements below were run via **exact `0%`-MoE-compression native `MXFP4_RAW` layer-outer streaming on an 8 GB consumer GPU** (`diet_balanced` attention + mixed INT4/INT8 `lm_head`). The repository ships zero synthetic preview weights — the WebGL weight microscope displays no numbers until a local official checkpoint is mounted.

> **Plain-language summary**:
> - **Equal-budget ablation (`6,912` neurons)**: in math, zeroing the top-3 specialist experts outright flips `0/4` held-out math prompts; locking the irregular cross-layer `U1` universal core (`0.21%` = `1,336` neurons) and zeroing the exact same `6,912` neurons spread across `71` experts flips `2/4` math prompts (`12×4+10: '58'→'52'`, `15×3-10: '35'→'5'`). Pooled across all `4` single-domain ablations (`16` held-out prompts, `15/16` baseline), it flips `3/15` target prompts while keeping `45/45` pooled off-target prompt-evaluations unchanged (`171.26×` aggregate selectivity vs `13.55×` whole-expert).
> - **Mixed-use inside a single expert (`48×48` map)**: `L25.E290` (`2,304` neurons) concurrently holds `464` code-associated, `470` Chinese-word-associated, and `147` universal-core neurons rather than serving a single domain exclusively.
> - **Unsupervised overlapping structure**: on zero-backward direct attribution across active `L20–L24` experts, a signed overlapping hypergraph forms `12/12` same-domain overlap edges without domain labels and identifies opposing-sign neurons inside experts.
> - Exact metrics and coordinate tables follow below.

### A. 748B Intra-Expert Single-Neuron Decoupling vs Strict 1:1 Whole-Expert Ablation (`L20–L29` · `U1` Core)

To test **intra-expert `2,304`-neuron surgery** directly against **whole-expert zeroing**, we evaluated `L20–L29` (10 layers, `32` calibration / `16` disjoint held-out short operational prompts; `code_trace` uses `print(...)` with no quote artifacts, `15/16` baseline accuracy) across **`281` active experts (`647,424` neurons; `58` shared `≥3`-domain experts = `133,632` neurons)**. We lock a cross-layer global `U1 1%` universal core (`core_score = min_4 / (1 + cv_4)` — just **`0.21%` = `1,336` neurons** of the full active pool) and run strict 1:1 equal-budget ablations (`K = 4,608` = 2 experts, `K = 6,912` = 3 experts) against 6 whole-expert baselines *(figures below carry Chinese labels with exact numbers summarized in the captions and table)*:

![748B U1 Core Distribution and 0.21% Lock Ablation](./assets/fig1_u1_core_and_ablation.png)
*▲ Left: the `1,336`-neuron `U1` core is sharply irregular across layers — `99.9%` (`1,335`) sit in `L20–L26` (peak `L23 = 419`), dropping to `0 / 0` at `L28–L29`. Center/Right: at `K = 6,912`, locking just `0.21%` keeps target KL flat (`0.4061 → 0.4095`) while slashing off-target KL **`6.7×`** (`0.0161 → 0.0024`; `zh_word_ops` **`73.4×`**), lifting selectivity from `25.15×` to **`171.26×`**.*

![748B Neuron-Level Surgery vs Strict 1:1 Whole-Expert Ablation](./assets/fig2_neuron_vs_whole_expert.png)
*▲ At `K = 4,608` (`144.60×` vs `3.09×`) and `K = 6,912` (`171.26×` vs `13.55×`), neuron-level `AllPool DiffMean 1%` flips **`3/15`** target answers with **`45/45` zero off-target regressions** (`12×4+10: '58'→'52'`, `15×3-10: '35'→'5'`, 3rd char of `"科学技术": '技'→'术'/'学'`), while all 6 whole-expert baselines produce **`0/15` flips**. In math, deleting the top-3 specialist experts outright (`L25.E172 / L26.E196 / L29.E222`, `6,912` neurons) yields only `tGD = +4.03`, `tKL = 0.0032` (`0` flips); picking the same `6,912` neurons across **71 experts** (`2,413` from those 3 + `4,499` from 68 others) yields **`tGD = +10.48`, `tKL = 1.1399` (math selectivity `207.5×`, `2/4` flips, `0` collateral)**.*

![748B Three Representative Experts 48x48 Neuron Anatomy](./assets/fig3_three_star_experts_anatomy.png)
*▲ `48×48 = 2,304` role-clustered neuron maps for 3 representative experts (`K = 6,912`): `L25.E172` (2-domain math specialist: `core = 0`, `math = 1,000`); `L25.E290` (4-domain shared: `core = 147`, `code = 464`, `zh = 470`, `code ∩ zh = 75`, `Jaccard 8.7%` — reported as raw count without unverified semantic claims); `L23.E251` (universal hub holding **`16.5%` = `220 / 1,336`** of the entire 10-layer `U1` core, evenly split across domains `109 / 109 / 135 / 140`).*

| Budget `K` (Experts) | Method | Target KL | Off-Target KL | Selectivity | Target / Off `gap` Drop | Target / Off Kept |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| `4,608` (2) | **`AllPool_DiffMean_1pct` (`0.21%` lock)** | **`0.3740`** | `0.0026` | **`144.60×`** | **`+4.91` / `+0.38`** | **`12/15` (3 flips) / `45/45`** |
| `4,608` (2) | `WholeExpert_Top2_Diff` (specialist) | `0.0013` | `0.0004` | `3.09×` | `+0.73` / `+0.05` | `15/15` (0 flips) / `45/45` |
| `4,608` (2) | `WholeExpert_Top2_Hub` (shared hub) | `0.0025` | `0.0025` | `1.00×` | `+1.10` / `+1.10` | `15/15` (0 flips) / `45/45` |
| `6,912` (3) | **`AllPool_DiffMean_1pct` (`0.21%` lock)** | **`0.4095`** | **`0.0024`** | **`171.26×`** | **`+5.16` / `+0.48`** | **`12/15` (3 flips) / `45/45`** |
| `6,912` (3) | `AllPool_DiffMean_0pct` (unlocked) | `0.4061` | `0.0161` | `25.15×` | `+5.46` / `+0.90` | `12/15` (3 flips) / `45/45` |
| `6,912` (3) | `WholeExpert_Top3_Diff` (specialist) | `0.0061` | `0.0005` | `13.55×` | `+1.71` / `+0.17` | `15/15` (0 flips) / `45/45` |
| `6,912` (3) | `AllPool_Random_1pct` (random) | `0.0005` | `0.0056` | `0.09×` | `+0.01` / `+0.14` | `15/15` (0 flips) / `45/45` |

> **Honest caveats**: (1) Only `3/15` (`2` math + `1` ZH word op) flipped top-1; after removing quote artifacts, `code_trace` baseline gaps sit in softmax saturation (`+10.16 ~ +14.50`), so its KL reads `0.0004` even though saturation-free `gap` drop leads whole-expert `+3.88` vs `+1.11` (`4/4` domains won on `tGD`). (2) Without 40-layer backprop on `748B`, the strongest zero-backward recipe is `U1 0.21%` core lock + `DiffMean` on a compact `32` train / `16` held-out short-op suite; broader benchmarks are left to future work.

### B. Global 748B Anatomy Highlights (with Honest Caveats)

1. **`N=120` Length-Matched Bilingual Blind Fact-vs-Fiction Benchmark (`40` cal / `80` blind)**:
   `60` real + `60` fake (`30+30` EN, `30+30` ZH; mean length `22.12` vs `22.43` tokens, length baseline `AUROC = 0.5437`).
   - **Pre-registered zero-parameter scalar**: a single-stream `L14 Engram` gate drop reaches **`AUROC = 0.9437`** (`95% CI [0.888, 0.982]`; EN **`0.9875`**, ZH **`0.9775`**, length-reversed `n=74` **`0.9379`**, exact-equal `n=62` **`0.9532`**) — beating surface softmax entropy (`0.8131`) with zero learned parameters.
   - **Out-of-sample `DiffMean` probe**: **`1.0000 [1.0, 1.0]` across all 11 consecutive layers `L18–L28`** (real `[-10.50, +1.70]` vs fake `[+1.86, +23.98]`, zero overlap) — even when the model confidently hallucinates out loud at **`93.97%–99.91%`** probability (e.g., *Versailles* for a fake treaty, *Albert Einstein* for *chromobaric effect*, with `L22` scores `+8.15` / `+7.36`).
   - **Small-sample self-correction**: earlier `N=16` scalar norm peaks at `L22` did **not** replicate at `L22` on `N=80` (`L22 -da = 0.5700`, `+dr = 0.4475`); across the full 40-layer scan, the true scalar peaks sit at `L21 +dr` (`0.9575`) and `L28 -da` (`0.9563`).
2. **4-Stream Division of Labor & Bilingual Global Workspace**:
   Comparing 16 EN–ZH parallel pairs reveals a pronounced division of labor across the 4 parallel residual streams in the middle layers (nearly an order-of-magnitude gap between the strongest and weakest cross-language streams), before the shared expert surges **`12×`** at `L39` (`34.90 → 423.48`). *Correction*: permanently zeroing certain secondary streams appears nearly benign on ultra-confident (`98–99.99%`) prompts (`KL = 0.0029–0.059`), but **also breaks** on lower-confidence (`73–86%`) prompts (`KL = 3.57–3.92`), confirming the streams are not simply redundant.
3. **`L1` vs `L14` `Engram` Split & `15,360`-Expert Census**:
   - `L1` and `L14` `Engram` exhibit distinct default write distributions across the parallel residual streams. Wiping Engram leaves STEM/code virtually untouched (`KL = 0.0000–0.0007`), concentrating impact in humanities/social domains (**Law/Society `0.7959 / 0.1511`**, **History/Geo `0.2056 / 0.0153`**, **Literature/Poetry `0.1359 / 0.0209`**).
   - Across `15,360` experts, **`14,589` (`95.0%`)** fired: `1,638` hubs (`10.7%`), `7,818` bridges (`50.9%`), `5,133` specialists (`33.4%`), `771` dormant (`5.0%`). Logit-lens on 48 blind prompts shows sharp crystallization at **`L35`** (`L00–14: 0/48 → L30: 5/48 → L35: 32/48 → L39: 48/48`). Among static router pairs with cosine `≥0.70`, only **`53/886` (`6.0%`)** ever co-activated; at `≥0.80` (`12` pairs total), `5/12` (`41.7%`) co-activated.
4. **`8×8` Orthogonality, Intra-Hub Partitioning & U-Shaped Working Set**:
   - **Phase 1B `8×8` strict blind matrix** (`40` non-hub specialists/domain): **`8/8` diagonal max**, **`33.00×`** diag/off ratio (`0.11814 vs 0.00358`), **`132.7×`** over random active non-hub (`0.00089`). *(Note: `BIO_MED` diagonal is `0.00004` due to `99.999%`-confident blind prompts, still strictly above all `0.0` off-diagonals.)*
   - **5 true answer-token circuits** (`F01–F05`, continuous `|Δg|` edges, pinned at the top of the 3D atlas): *Tiangong Kaiwu* **`289.6×`**, *Wu Jingzi* **`257.6×`**, quadratic root `20.4×`, fake battle `8.2×`, poetry `7.7×` — cleanly separated from the `48` broad-domain first-token routing census circuits (`C01–C48`).
   - **~90% disjoint intra-hub neuron sub-circuits** (`L24.E027` pairwise Top-256 Jaccard `6.9%–13.5%`, mean `10.3%`, i.e. `86.5%–93.1%` disjoint) and the **40-layer U-shaped working set** (`L0 = 220` → `L25/L28 = 81` → `L39 = 175`) motivate the engine's non-uniform resident allocation and periphery skeleton pool.

---

## Prerequisites & Honest Constraints

1. **NVMe SSD required**: You need space for the ~`475 GB` official checkpoint (~`286 GB` backbone + ~`189 GB` L1/L14 196B Engram tables; backbone and Engram can live on separate drives, with **0 GB extra disk cache required**). HDDs or SATA SSDs will bottleneck cold expert streaming and Engram lookups.
2. **Single-stream local workstation server**: Not a multi-tenant cloud cluster. Set coding-agent `max_concurrency = 1` and HTTP `timeout >= 300s`.
3. **128K & 1M Context Reality**:
   - Defaults to **128K (`131,072`) GPU-resident context** using only **`116.3 MiB` VRAM**; `--ctx-len 1048576` enables **1M tiered context** using `175 MiB` VRAM + `720 MiB` host RAM on **64 GB+ PCs (`--ram-cap-gb >= 34.0`)**, or spilling contexts above `128K` to temporary NVMe files in `%TEMP%` (`~720 MiB` `np.memmap`) on **32 GB PCs (`--ram-cap-gb < 34.0`)**.
   - Thanks to V4.1's Top-512 sparse attention and multi-turn incremental KV reuse, **decode speed stays virtually flat even as a session grows to 128K–1M tokens** (only newly typed tokens are prefilled each turn). However, single-NVMe prefill throughput (`~30–55 tok/s`) makes consumer PCs ideal for **incremental multi-turn accumulation**, not instant one-shot cold ingestion of a 1M-token book (which requires a 256–512 GB RAM workstation or multi-GPU VRAM cluster).
4. **Disk Writes, Windows `pagefile.sys`, & NVMe Thermals**:
   - The official `475 GB` checkpoint folder is **strictly read-only** (`GENERIC_READ` / `"rb"`, `0 bytes` written). Default `<= 128K` runs write `0` cache files (note: combining `--dspark` with `--cache-dir` writes `~4 GiB` of draft cache under `<cache_dir>/dspark_cache`, and 32 GB `--ctx-len > 131072` spills KV to `%TEMP%`).
   - Host RAM slabs are allocated via `VirtualAlloc` (not `VirtualLock`-pinned) and MoE shard reads go through the Windows OS file cache. **Close heavy browsers/IDEs so free RAM stays comfortably above your `--ram-cap-gb`**, otherwise Windows may swap anonymous memory to `pagefile.sys` on your system SSD. For sustained heavy runs, ensure your M.2 NVMe has a heatsink to avoid controller thermal throttling.
5. **What is fast vs slow**:
   - **Fast**: Multi-turn chat and coding loops (millisecond Prefix KV + Engram Wall restores), warm dynamic-precision adaptive decode with `L+2` Lookahead, and long-document Streaming + Causal Light-Cone prefill.
   - **Slow**: First-turn cold domain switches and `--strict-exact` 0%-compression baseline streaming bound by single-NVMe bandwidth (`~1.79–2.55 tok/s`).

---

## Quickstart (Direct Official Read · Zero Extra Cache)

**Platform & hardware support**: `v1.0` **supports Windows x64 + NVIDIA RTX 30/40/50 (Ampere `sm_80+` with native BF16) + AVX2-capable x64 CPU (2013+, AVX-512 recommended) only**. RTX 20 / GTX 16 GPUs and Linux/macOS are not supported (a startup preflight checks this automatically). *Note: the optional Web UI (`atlas/global_causal_3d_explorer_v41.html`) is currently Chinese-only; the CLI and OpenAI API are English/model-native.*

Requirements: Python 3.11+, **CUDA-enabled PyTorch >= 2.7** (required for `torch.float8_e8m0fnu`; `cu124` wheels stop at 2.6 — **use `cu128` or `cu126`**), NVMe SSD. *(Tested on `PyTorch 2.9.1+cu128` + `triton-windows 3.8.0`. Important: on Windows, plain `pip install torch` pulls CPU-only wheels — install CUDA PyTorch first, and do NOT pass `--upgrade` in step 2.)*

```bash
git clone https://github.com/AliceArchiveX/CausalElastic-750B.git && cd CausalElastic-750B
# 1. Install CUDA-enabled PyTorch >= 2.7 first (cu128 recommended; cu126 for older drivers)
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. Install remaining dependencies (omit --upgrade; if triton-windows conflicts, match 2.7->3.3 / 2.8->3.4 / 2.9->3.5+)
pip install -r requirements.txt
# 3. Launch (open http://127.0.0.1:8787/ from the local server rather than file:// for live actions)
python -B -m engine.server --model-dir <MODEL_DIR> --engram-dir <OPTIONAL_ENGRAM_DIR> --ram-cap-gb 44.0 --threads 0 --gpu-hubs-gb -1
```

Notes:
- Omit `--engram-dir` if all 48 official shards are in one folder. You can also set `DEEPSEEK_MODEL_DIR` / `DEEPSEEK_ENGRAM_DIR` (or launch without `--model-dir` and pick your folder in the Web UI).
- Use `--ram-cap-gb 22.0` on 32 GB machines. Add `--strict-exact` for 0%-compression native `MXFP4` Top-6 baseline parity.
- **Context Window**: Defaults to **`128K` (`131,072` tokens, 100% GPU-resident in `116.3 MiB` VRAM)** and natively supports **`1M` (`1,048,576` tokens)** by appending `--ctx-len 1048576` to the launch command (and setting your Agent client's Context Window to `1048576`). Note: enabling tiered 1M context adds slight per-step gather overhead and may modestly reduce speed (and spills beyond 128K to a temporary `%TEMP%` page file on 32 GB machines), so it is not recommended on lower-spec setups unless needed.
- On Windows, double-click a launcher in the repo root (all default to the Dynamic-Precision Adaptive Engine, auto-size VRAM, and support one-click Web UI mode switching):
  - **`启动_智能内存自适配.bat` (Recommended · All Hardware)**: auto-detects any `8 GB+` GPU and `32–512 GB` RAM (e.g., `48 / 64 / 96 / 128 GB` automatically scale to `~68%` of host RAM).
  - `启动_32G低内存模式_22G封顶.bat` (manual `22 GiB` cap for `32 GB` PCs or multitasking; **keep `>= 23–24 GB` FREE RAM before launching** — the engine logs a console warning and shrinks its pool if free RAM is lower).
  - `启动_64G宽幅高速模式_44G封顶.bat` (manual `44 GiB` cap for `64 GB` PCs; recommend `>= 46 GB` free RAM).
  - *(Optional/advanced: no prebuilt cache is needed for default zero-disk direct boot. To pre-fold an `ALL_Q3_G64` offline cache manually, run `python -B -m engine.build_v41_cache --model-dir <MODEL_DIR> --cache-dir <CACHE_DIR> --scheme ALL_Q3_G64 --layers 0..39` — uses `~221.5 GiB` extra NVMe and must be passed via `--cache-dir` or entered in the Web UI to take effect.)*
- Default local endpoints:
  - 3D Causal Circuit Explorer & Live Chat: `http://127.0.0.1:8787/`
  - OpenAI / Agent API: `http://127.0.0.1:8787/v1`

---

## OpenAI API & Coding Agent Setup (OpenCode / Cline / DeepSeek Harness / Claude Code)

The server loads the checkpoint's official `encoding/encoding.py` read-only *(note: this executes Python code from the mounted model directory — only mount trusted official checkpoints)* and supports DeepSeek-V4.1 `reasoning_effort` (`20`, `"low"`/`50`, `"high"`/`75`, `"max"`/`100`, or any integer `1..100`), streamed `delta.reasoning_content`, native DSML parallel `tool_calls`, and multi-turn Prefix KV reuse.

- **Base URL**: `http://127.0.0.1:8787/v1` (bound to `127.0.0.1` only; rejects cross-origin browser `POST` requests and remote UNC paths)
- **API Key**: any non-empty string (e.g., `local-readonly`)
- **Models**: mounted folder name, `deepseek-v4.1-flash`, or `causal-elastic-750b`. To match official DeepSeek-V4.1, `/v1/chat/completions` **always runs in native thinking mode** (default `reasoning_effort` is `high (75)` when omitted; Web UI defaults to `50`).
- **Required client settings**: `timeout >= 300s` and `max_concurrency = 1` (concurrent requests while busy return HTTP `429`). For interactive coding agents, enable `stream=True` and pass `extra_body={"reasoning_effort": 50, "max_thinking_tokens": 4096}` — uncapped `high (75)` thinking on hard prompts can run for tens of minutes before emitting the first `content` token. *(Install `pip install openai` separately to run the snippet below.)*

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local-readonly", timeout=300.0)
resp = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Write an O(1) Python LRU cache with unit tests."}],
    extra_body={"reasoning_effort": 50},
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

- **OpenCode / Cline / Roo Code / Continue**: Choose **OpenAI Compatible**, set Base URL `http://127.0.0.1:8787/v1`, any API key, and context window `131072` (up to `1048576` via `--ctx-len`).
- **Claude Code**: Point a lightweight local OpenAI bridge (`claude-code-router` or `litellm`) at `http://127.0.0.1:8787/v1` with `concurrency = 1` and `timeout >= 300s`.

---

## Offline Verification Checklist (Verify in Airplane Mode)

1. **Enable Airplane Mode / unplug Ethernet**: The server binds `127.0.0.1:8787` only, with zero outbound calls or cloud fallback. Restart offline and run coding, reasoning, and tool-call prompts end-to-end.
2. **Verify read-only integrity**: Check `GET http://127.0.0.1:8787/api/health` for `readonly_verified: true` and `sha256_fingerprint` (hashes `config.json` and `model.safetensors.index.json`); confirm your official metadata/index files are untouched.
3. **Watch Task Manager & `nvidia-smi`**: Run multi-turn prompts across domains in `22.0 GiB` or `44.0 GiB` sealed mode and verify flat host RSS below the cap and single-GPU VRAM stability.
4. **Inspect live weights**: Open `http://127.0.0.1:8787/` and click any of the 15,360 stars to decode real `MXFP4 + UE8M0` decimals straight off your local shards (`/api/slice`; zero synthetic numbers are shown before mounting).

---

### Bundled Binaries & Data Files (SHA256 Verification)

- **Prebuilt Windows native kernels** (can be rebuilt from source via `engine/cpp/build_v41_dlls.bat` using MSVC 2022 and `engine/cpp/elastic_moe_v41.cpp`):
  - `engine/bin/elastic_moe_v41_avx2.dll` (`523,264 B`): `SHA256 = 99bc35f0707124942691cfe0cf6afc84c6a5f0f36330278f1a80a8c94a7b20c9` *(verified 0 AVX-512 / EVEX instructions via `dumpbin /disasm`)*
  - `engine/bin/elastic_moe_v41_avx512.dll` (`593,408 B`): `SHA256 = 1507fba18825b59a0c65d39baa8c285800111cec9e04a2cb859e33f14009f141`
- **Bundled lightweight data assets** (all `.pt` files load with `weights_only=True`; `.npz` loads with `allow_pickle=False`):
  - `data/par_comp_1214_r32.pt` (`24.54 MiB`): compact 405-token calibrated linear + scalar-momentum compensation tables used only inside `<think>` for optional 14-layer parallel `Attn || MoE` on 64 GB Adaptive mode (disabled in answers and `--strict-exact`); `SHA256 = 28ea39d7280ba11cb7c02d6335bd33ef0ebac22b3322bdc02d0b1c57d71add53`.
  - `data/routing_prior_v41.npz` (`1.06 MiB`): expert routing frequency priors for cold-start / domain-switch warming; `SHA256 = a832464f2906a0ec5920d499bd4ae547387d709ee8a22f9953a68b1ad7a864e5`.

---

## Independent Research & Licensing

This is an independent solo research project. This repository releases the inference engine and baseline anatomy findings; further research built on `748B` single-neuron decoupling will be shared separately at a later stage.

The code in this repository is open-sourced under the [MIT License](./LICENSE) (**free for personal, academic, and commercial use** with attribution).

**Third-party weights notice**: This repository does not include or redistribute any DeepSeek-V4.1-Flash model weights or embedding-table excerpts. Your locally mounted official checkpoint remains governed by DeepSeek's respective official model license.
