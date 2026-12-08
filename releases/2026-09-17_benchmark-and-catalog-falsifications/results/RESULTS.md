# Release 2026-09-17 — Structured Historical Results Ledger

**Cohort:** `2026-09-17_benchmark-and-catalog-falsifications`  
**Historical Study Dates:** April 26 & September 17, 2026  
**Public Clean-Room Compilation:** December 7, 2026

| Study Surface | Key Verified Numbers | Disposition & Executable Proof |
|---|---|---|
| Normalized-State Cycle Detector Control | `0/200` (`0.0%`) random-DAG false alarms, **and `0` alarms on `k=2, 3, 6` loops** (`|H| in [0.9903, 1.003]`) | Scorecard test invalidated (`0.0%` sensitivity); reproducible via `code/verify_scorecard_controls.py` |
| `1,024D` Linear/Bilinear AND-Probe Control | In-sample (`n=2000, p=2048/3072`): `0.6445 / 0.6810` (`< 0.752` all-zero); random labels `0.6335 / 0.6560`; held-out `0.5300 / 0.5530`; identified (`n=20K, d=64`) `0.7567 / 0.8340` | Exposed `p > n` overfitting; established `n >> p` held-out probe requirement |
| Coordinate-Pruning Basis-Rotation Control | Sparse axis-aligned (`50/1024`, `sigma=12`): `0.3569 -> 1.0000` (tied by raw variance); `sigma=1`: `0.9766` @ `0%`; dense rotated `sigma=0.5`: `0.8945` invariant (`0%..10%`) | Scorecard test invalidated under orthogonal rotation |
| `117`-Tool Multi-Server MCP `cl100k_base` Audit | `legacy-full` (`117` tools): `21,429 B` / `4,531` tok -> `voice` (`20`): `823` (`-81.8%`), `research` (`27`): `1,011` (`-77.7%`), `default` (`36`): `1,318` (`-70.9%`), `coding` (`44`): `1,644` (`-63.7%`) | Lower-bound static reduction verified; dynamic LLM selector turns kept opt-in due to uncached-token & latency overhead |
