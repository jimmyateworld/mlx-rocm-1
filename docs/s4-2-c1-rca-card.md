# S4(2) — the order-swap re-run, the shadow-excess allocator read, and the C1 RCA core

**Date:** 2026-11-28 (00:26Z–01:2xZ) · **Box:** the GPU box (RX 9070 XT / gfx1201, ROCm 10.1 guest userland) · **Two lock-holding GPU sessions** (step 1: 00:30:17Z–00:46:16Z; step 3: 00:54:22Z–) · **Step 2 is a CPU-side source read (no GPU)** · **No build**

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

[pending: the C1 reproduction at maxtok=2, arm C (the exact C1 config per C1.gen: `MLX_KQFILE_MMQ_M1=1`, `MLX_ROCM_RELEASE_SHADOW` unset), py-spy dump on hang, RSS/hipMemGetInfo trace, the defect named from the candidate set]

## The VRAM census (named gap from the t3616 ruling: S4(1) 14.47 GB vs P2 15.98/16.62 GB)

[pending: the per-arm start/mid/post census lines from all three GPU-using steps, and the named 14.47-vs-15.98 attribution]

## VERDICT

[pending]

## Next-lane line

[pending: the S5 scope confirmation — dispatch-count reduction (3656 → ~2514 class), the mul_mat_q M=1 kernel work (1557.7 ms/step), unprofiled re-verification of the gap with the VRAM census]
