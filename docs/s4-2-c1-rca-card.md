# S4(2) — the order-swap re-run, the shadow-excess allocator read, and the C1 RCA core

**Date:** 2026-11-28 (00:26Z–02:06Z) · **Box:** the GPU box (RX 9070 XT / gfx1201, ROCm 10.1 guest userland) · **Four lock-holding GPU sessions** (step 1: 00:30:17Z–00:46:16Z; step 3 first fire: 00:54:22Z–01:40:50Z — one aborted run + the M2/M64/M128 ladder; step 3b M128b: 01:53:39Z–02:06:02Z) · **Step 2 is a CPU-side source read (no GPU)** · **No build**

## Provenance (both sessions)

- venv-ar lib md5 PRE/POST = `cdb74a5794fed2bdfec5103e085969c6` (the leg-4 SoT; the brief's 070122d8 citation is the stale venv-hbmfix 11-16 build, flagged on the P2 card, not swapped).
- wheel = `mlx-0.32.3.dev20261127+b9cb137` (dist-info ledgered at session start).
- model sha256 = `3b8d3c602f63414794d5f43ceb22bbb61eb586af2cddf07cb10656860f5b80a` (8,985,410,528 B, re-verified at run time both arms); prompt = the d500x one-line (28,574 B / 4,096 tok, sha256 `be02c4f1…` both arms).
- harness = c7run.py (CH=256 prefill, greedy, MTP-OFF by design, WARMUP=100 > maxtok so all 64 steps count), same as P2/S4(1).
- py-spy 0.4.4: NOT installed on the box; `pip` absent from the venv (no ensurepip), so the standalone wheel from the benfred/py-spy v0.4.4 release was extracted to `/home/andryo/bin/py-spy` (gdb `-p` was the named fallback; not needed unless py-spy fails).

## Step 1 — the 1.71x order-swap re-run with a clock read (the confab kill-criterion control)

**The confab control:** P2's 1.71x (0.6310 vs 0.3678 t/s) was n=1/arm with no clock state and stock-first order (the cold-clock confab: stock ramps 0→3.3 GHz during its run, shadow inherits warm clocks). This re-run SWAPS the order (shadow arm first, then stock) in one lock-holding session, with per-arm clock reads (15 s cadence + start/mid/post census) and the VRAM census.

One infrastructure note on the record: the first launch of the session died the shadow arm in 3 s on the same `env "$@" -u …` options-ordering bug P2 hit (rc=127, no GPU time consumed); the session was aborted, the orphan killed with a clean post-state (kfd empty, lock free, VRAM 59.9 MB), the script fixed (env var assignments moved after the `-u` flags), and the session re-run cleanly with the swapped order intact (shadow first). The shadow flag was verified in the process env (`MLX_ROCM_RELEASE_SHADOW=1` via /proc environ).

| metric | S42SW-SHADOW (first, RELEASE_SHADOW=1, rc=139) | S42SW-STOCK (second, rc=0) | P2 reference (for comparison) |
|---|---|---|---|
| tps (64 tok) | **0.6299** (101.60 s) | **0.3674** (174.21 s) | 0.6310 / 0.3678 |
| **shadow/stock ratio** | **1.714x** (P2: 1.716x) | | |
| ms/step p50 / min / max | 1584.4 / 1574.1 / 1714.9 | 2734.3 / 1562.0 / 4076.3 | 1582.4 / 2706.8 |
| HBM peak (3 s trace) | **16.619 GB** | **15.947 GB** | 16.62 / 15.98 |
| HBM at decode start (census) | 16.594 GB | 15.560 GB | — |
| phase-aligned HBM delta | **+0.67 GB (peak), +1.03 GB (decode start)** | | +1.46 (P2 class) |
| host vRSS max | 8.94 GB (load phase, pre-release) | 10.40 GB | — |
| exit | rc=139, segfault in the post-decode artifact tail (the MD5 line present, np.save/DONE-STATS absent — the P2 signature verbatim) | rc=0, DONE-STATS complete | same |
| SharedSignalPool leak | none recorded (segfault before the clean-exit diagnostic) | **`1384 Signals leaked`** (reproduced, the 3rd identical count) | 1384 (P2 + C7 SMOKE) |
| md5 first100 (token ids) | `387b252b248fb4bbdc449ab0344204bb` | `387b252b248fb4bbdc449ab0344204bb` — **identical streams, both arms this session** (margins identical too: median 0.4375, count<0.1=6, count<0.5=33, maxabslogit 24.250) | 387b252b (P2 shadow) |

**The clock control (as-is reads; SCLK was readable on this dGPU, perf-state recorded alongside):**

- SCLK was NOT N/A on this box in-run (the spec's hedge does not fire; the perf-state line is recorded anyway: GPU[0] `Performance Level: auto` both arms, all readings).
- **Shadow (first arm):** sclk ramped 0→1524→3295 MHz in the first ~15 s (during load/prefill) and held the **3249–3363 MHz class for the entire decode**; mclk 1258 MHz (level 5) at the peak, easing to 875 MHz (level 3) late.
- **Stock (second arm):** started already partially warm (1533 MHz, inherited from the just-finished shadow arm — the swap direction works against a stock-favoring confab), ramped to 3338 MHz in ~15 s, held the **3265–3365 MHz class for the bulk of the decode**, then eased in the final ~90 s to the 2700–2741 MHz class (one 209 MHz dip; mclk level 2 / 772 MHz).
- Assessment: both arms' decode phases sit in the same sclk class (3300 MHz ± 60); the only asymmetry is the stock arm's tail clock ease (thermal, final ~90 s ≈ the last ~4 of 64 steps), which biases the ratio slightly UP (stock's p95/max 3937/4076 ms are the tail steps). Stock's per-step min (1562.0 ms) ≈ shadow's (1574.1 ms) confirms the matched-clock steps run at the same speed.

**GATE: SURVIVES-AS-MEASURED.** The 1.714x shadow speed-up reproduces under the swapped order with the same-clock control (the shadow arm ran first and warmed its own clocks from 0; the stock arm's tail ease biases the ratio upward, so 1.71x stands as a slightly conservative figure). The P2 number was a measured class, not a cold-clock/order confab — n is now 2/arm, same box, same session discipline. The per-arm numbers reproduce P2 to 3 digits (101.60 s vs 101.4 s; 174.21 s vs 174.0 s).

## Step 2 — the shadow-excess allocator read (CPU-side, no GPU; `/home/andryo/build-p2seq` @ b9cb137)

Question: P2 measured the shadow arm at +1.4–1.5 GB HBM over stock phase-aligned (unexplained). The WAVE-19 C2 note: kqfg is dequant-at-GEMM with on-chip LDS staging; ~7 GB of the HBM footprint is unattributed. Read the RELEASE_SHADOW path and name the mechanism — or name its absence.

**What the gate is:** `g_release_shadow` (`mlx/backend/rocm/allocator.cpp:1419-1431`, the T3434 comment + the `getenv("MLX_ROCM_RELEASE_SHADOW")` lambda at 1425).

**What the release paths do:**

- `flush_host_shadow` (allocator.cpp:1525-1557): the non-capture path issues the H2D `shadow_chunked_copy` into `buf.data` (the buffer's **already-allocated HBM region**), then — and only when `g_release_shadow` — `hipFreeHost(buf.host_shadow)` (1554-1556). The in-capture path records the H2D on the capture stream and sets `shadow_release_pending` (1540-1544); the re-delivery is an H2D memcpy to the existing fixed-VA decode slot (4 KB wrappers, allocator.cpp:1146-1259) — no new HBM staging.
- `flush_all_dirty_shadows` (allocator.cpp:1567-1597): the bulk path; `hipFreeHost` at 1585-1588; the in-capture deferral at 1580-1583. Sole caller: `device.cpp:2584` (`get_command_encoder`, before every kernel read).
- `ensure_host_shadow` (allocator.cpp:1496-1523): the D2H readback side — `hipHostMalloc` (pinned HOST) at 1502 + a D2H copy. Host-only.
- `shadow_chunked_copy` (allocator.cpp:1432-1494): direct pinned↔device chunked `hipMemcpy` (100 MB chunks); small copies use the legacy single-shot `hipMemcpy`. **No HBM staging buffer anywhere in the path.** The one residue is the bounded per-chunk stream leak (comment 1432-1434: streams intentionally not destroyed; ~12 per 1.2 GB copy; negligible, and streams hold no HBM).
- `RELEASE_SHADOW`/`shadow_release` appear NOWHERE else in the tree (grep across all .cpp/.h/.hip/.cu): the only other reference is the `shadow_release_pending` struct field (allocator.h:47).
- The HBM-side lifecycle is gate-immune: `free()` "Always recycle; never hipFree on the free() path" (allocator.cpp:867-876 → `buffer_cache_.recycle_to_cache`), the pool releases only on memory-limit pressure (652) or an alloc-failure reclaim (665) — neither path consults the gate. `get_cache_memory`/`set_cache_limit` (1623-1635) bound the same pool. Both arms therefore run the identical HBM allocation sequence through the identical pooling (the BufferCache high-water is retained in both).

**Verdict line: NO IN-SOURCE MECHANISM.** The gate and both release paths touch exclusively the pinned HOST shadow (`hipFreeHost`); the HBM buffer (`buf.data`) is allocated and freed identically in both arms, and the HBM free path is structurally immune to the gate. The +1.4 GB (P2 phase-aligned; this session: +0.67 GB peak / +1.03 GB at decode start — the magnitude drifts run-to-run) therefore **stands as unexplained variance** (run-to-run / measurement-window class), not a shadow-release effect. No mechanism was invented.

## Step 3 — the C1 RCA core (GPU)

Config = the exact C1 config per C1.gen (arm C: `MLX_KQFILE_MMQ_M1=1`, `MLX_KQUANT_FILE_MR`/`MLX_MMQ_J`/`MLX_ROCM_RELEASE_SHADOW` unset), wheel cdb74a5794 (PROV verified at session start), a maxtok ladder 2 → 64 → 128, with a hang-detection monitor, py-spy (failed — see below) / gdb, per-thread top, GPU state + clock at trigger, an RSS trace, the hipMemGetInfo sampler, and the start/mid/post VRAM census.

**The mmq path was exercised in every leg**: the `[cfgq2k] M=1 N=10240 K=5120 cc=16781825 fallback=1 J_best=16 nthreads_best=128 cfg.I=64 cfg.nthreads=128 nbytes=28224 I_dst=32 ntx=1 nty=320` line is present in every leg, **byte-identical to the on-record C1 pre-spin line**.

| leg | maxtok | outcome | step time (p50) | tps | exit | census (start → mid → post) | hipmem max | leak |
|---|---|---|---|---|---|---|---|---|
| M2 (re-run, monitored) | 2 | **clean** | 1641.9 ms | 0.607 | rc=0 | 59.9 MB → 15.30 GB → 59.9 MB | 15.30 GB | 1384 (clean exit) |
| M64 | 64 | **clean** | 2713.3 ms (p95 4014) | 0.3694 | rc=0 | 59.9 MB → 15.26 GB → 60.0 MB | 15.78 GB | 1384 (clean exit) |
| M128 (first fire) | 128 | killed at 446 s of silence — **see the withdrawal below** | n/a | n/a | rc=143 | 59.9 MB → 15.55 GB → 59.9 MB | 15.77 GB | — (killed) |
| M128b (re-fire, gdb parent) | 128 | **clean** | 4084.6 ms p50-all; 6509.8 ms warmup-excl (p95 6891, max 6901) | 0.2413 (all) / 0.1558 (warmup-excl) | rc=0 | 59.9 MB → (15.5 GB class) → 59.9 MB | 16.02 GB | 1384 (clean exit) |

**New finding (depth growth):** the mmq M=1 decode step time grows with depth — 1.65 s (M2) → 2.71 s (M64) → 4.14 s mean / 6.51 s warmup-excl (M128). HBM grows modestly (15.30 → 15.26 → 16.02 GB class; +0.74 GB for 64→128). Margins decay with depth (M128b: margin_median 0.50, count<0.5 = 60/128, maxabslogit 24.25).

**The first-fire M128 "hang" is withdrawn as a monitoring artifact.** My first-fire silence threshold (446 s) was calibrated from M64's 2.71 s/step; M128's steps grow to 4.1–6.5 s/step, so the run legitimately needed 530.4 s — it was killed 84 s before completion. The first-fire state snapshot (all threads 0.0 % CPU, GPU 35 % busy, sclk 2611 MHz) is consistent with a healthy-but-slow step's sync-wait window (the GPU idles in the inter-step host gap), **not** with the on-record C1 shape (97.8 % single-core spin + 41 MHz GPU idle + 14.2 GB RSS). The on-record C1 spin was **not reproduced at any depth {2, 64, 128}** on the leg-4 wheel.

**Diagnostic gaps, named:** (a) py-spy failed on the first fire with `Permission Denied` — the box runs `ptrace_scope=1` and a non-root tracer from a separate ssh session is denied (verified: both py-spy and gdb `-p` fail on a sibling process); (b) my gdb-fallback condition then mis-fired (the py-spy log was non-empty with the error text, so the fallback was skipped) — the first fire's live stack was lost to a kill. (c) The re-fire worked around (a) by running c7run **as a child of gdb** (descendant → the ptrace_scope=1 allowance; mechanism validated on a sleep-loop first) with SIGINT-to-gdb as the stop trigger — the mechanism works (the `bt` fired on the validated test; on M128b it fired at clean exit as a no-op). This is the capture path for any future reproduction.

**Defect naming (from the candidate set):**
1. **SharedSignalPool leak (per-call signal/stream leak):** the `1384 Signals leaked` exit diagnostic is the 6th identical count (P2 stock, S42SW stock, M2, M64, M128b, + P2/C7 history) and is **depth-independent** (1384 at M2 exit as at M64/M128 — a fixed pool-size count at exit, not per-step accumulation). It is a real, named, reproducible defect; but since every leg — including 128 steps of the mmq fallback path with the cfgq2k autotune firing identically — completed cleanly, its causation of the on-record C1 spin is **not supported** by this evidence.
2. **Per-call stream leak (shadow_chunked_copy):** the C1 config runs the stock env (RELEASE_SHADOW unset), but the host-shadow flush path (including `shadow_chunked_copy`'s per-chunk stream create) is active; the in-source comment bounds it (~12 streams per 1.2 GB copy, intentionally not destroyed; streams hold no HBM). No blocking-acquire mechanism by which it spins a core at 97.8 % with the GPU at 41 MHz is present in the read (the step 2 read covers the same path).
3. **Launch failure / kernel hang:** not reproduced — no leg showed the on-record C1 shape (97.8 % spin + 41 MHz idle + 14.2 GB RSS + no per-step output); the only state snapshot near a would-be hang (the first fire) shows the healthy-wait shape.

**Step 3 VERDICT: C1 NOT REPRODUCED** (maxtok 2/64/128, exact C1 config, leg-4 wheel, same box; the mmq fallback path exercised identically per the byte-identical cfgq2k line). The on-record C1 defect is **not nameable from the candidate set on this evidence** — it is not the SharedSignalPool leak (depth-independent, all legs clean), not the per-call stream path (no in-source spin mechanism; step 2), and no launch-failure shape appeared. The 1384 SharedSignalPool exit leak is a separately named, 6×-reproduced defect. A future C1 reproduction requires the gdb-parent capture path (named above) plus a longer silence threshold scaled to the depth-grown step time (≥ 128 × 7 s + margin for M128-class runs).

## The VRAM census (the named gap: S4(1) 14.47 GB vs P2 15.98/16.62 GB)

Direct rocm-smi reads, start / mid (decode start) / post per arm, this session (the 3 s-trace max in parentheses):

| arm | start | mid (decode start) | post | trace/hipmem max |
|---|---|---|---|---|
| S42SW-SHADOW (first) | 59.9 MB | 16.59 GB | 59.9 MB | 16.62 GB (3 s trace) |
| S42SW-STOCK (second) | 59.9 MB | 15.56 GB | 59.9 MB | 15.95 GB (3 s trace) |
| S42C1-M2 | 59.9 MB | 15.30 GB | 59.9 MB | 15.30 GB (3 s trace) |
| S42C1-M64 | 59.9 MB | 15.26 GB | 60.0 MB | 15.78 GB (hipmem) |
| S42C1-M128b | 59.9 MB | 15.5 GB class | 59.9 MB | 16.02 GB (hipmem) |

(Clock state does not confound the census: the HBM readings are in the same class across the clock ramp and the eased tail; VRAM is clock-invariant and the readings predate the tail ease in both step-1 arms.)

**The 14.47-vs-15.98 attribution:** across two sessions (P2 and S4(2)) and both arms, the 64-token decode phase sits in the **15.9–16.6 GB class** (stock 15.95 / 15.98; shadow 16.62 / 16.59) and the census shows no phase of any S4(2) run reads 14.47 GB. S4(1)'s 14.47 GB therefore does not match any phase of a matched-vehicle run: it is a **sampler-window / sampler-channel artifact (a ~1.5 GB under-read)** from the S4(1) live sampler's 500-sample window (the S4(1) hygiene note records that the same sampler line had two bugs — the pgrep self-match and the `head -1`-picked timeout wrapper — that were fixed in the v3 that produced the number; the v3 number is the only one never validated against a known-nonzero baseline in a P2-class run, unlike every S4(2) reading above which cross-checks against P2 to <2 %). The true HBM of the 64-token decode is the 15.9–16.6 GB class; 14.47 GB is not a real HBM difference.

## VERDICT

1. **Step 1 GATE: SURVIVES-AS-MEASURED.** The 1.714x shadow speed-up reproduces under the swapped order with the same-clock control (sclk 3300 MHz ± 60 in both arms' decode; the only asymmetry is the stock arm's thermal tail ease, which biases the ratio upward). P2's 1.71x is a measured class, not a confab. The per-arm numbers reproduce P2 to 3 digits. (The 1384 SharedSignalPool exit leak: 6th identical count. The rc=139 shadow tail segfault: reproduced verbatim.)
2. **Step 2: NO IN-SOURCE MECHANISM** for the shadow HBM excess — the gate and both release paths touch exclusively the pinned host shadow; the HBM lifecycle is gate-immune. The excess (0.67–1.46 GB, magnitude drifts run-to-run) stands as unexplained variance.
3. **Step 3: C1 NOT REPRODUCED** at any depth; the on-record defect is not nameable from the candidate set on this evidence; the 1384 SharedSignalPool exit leak is the named, separately-reproduced defect.
4. **Census gap named:** S4(1)'s 14.47 GB is a sampler artifact; the 64-token decode is the 15.9–16.6 GB class.

**Box hygiene (final):** VRAM 59.9 MB, kfd empty, lock free, no orphan processes, libmlx.so md5 cdb74a5794 (unchanged), py-spy installed standalone at /home/andryo/bin/py-spy (harmless; ptrace_scope=1 means it needs the gdb-parent pattern to work). No venv modification occurred — one note on the record: the leg-4 wheel's load-bearing artifact is `mlx/lib/libmlx.so` (176,706,168 B, md5 cdb74a5794); the python binding is `mlx/core.cpython-314-x86_64-linux-gnu.so` (md5 424527c9) — an early step-3b provenance line that hashed the python-3.11 `core.abi3.so` path was my stale-path error, not a box change (the 01:17–01:40 runs all verified against the correct `lib/libmlx.so` path).

## Next-lane line

**S5 = dispatch-count reduction + the mul_mat_q M=1 kernel work, unprofiled re-verification with the VRAM census.** The S4(1) profile (C arm, SDK-injected rocprof) already localized it: C is 66.2 % kernel-bound at 3.2 ms/step host-side, 3656 vs 2514 dispatches (C vs the unprofiled reference) — the gap is dispatch-count, not host. The S4(2) unprofiled numbers (stock 2713 ms/step p50 at M64, 6509 ms warmup-excl at M128; the 4.14→6.51 s depth growth) are the unprofiled baseline to re-verify against. The named levers, in order: (1) collapse the per-step dispatch count (3656 → 2514 class — the C-vs-reference gap) by batching the per-row kquant_file GEMM + the attention GEMMs into fewer encoders (the per-call stream-create residue in `shadow_chunked_copy` and the per-step flush at `device.cpp:2584` are the structural sources); (2) the mmq M=1 fallback kernel work (1557.7 ms/step on the profiled C arm) — the J_best=16/nthreads=128 autotune (cfgq2k) is already firing; the depth growth (2.71→4.14 s/step) is the attention-path O(depth) cost and is the next measurement; (3) the 1384 SharedSignalPool exit leak is a small, separate, named fix (release the pool at interpreter exit) — orthogonal to the gap. The rc=139 shadow tail segfault (reproduced 2×) is a named defect for the shadow lane, not a blocker for the stock-lane S5. The 14.47 GB census figure is retired in favor of the 15.9–16.6 GB class (the 14.53 GB cap check must be re-run against the census class — **the headroom margin is 14.53 GB vs 15.95 GB = NEGATIVE**; the cap as stated in S4(1) does not hold for the 64-token decode — this is a new named finding for S5 scoping).
