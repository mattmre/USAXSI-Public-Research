# Release 2026-07-26 — Structured Historical Results Ledger

**Cohort:** `2026-07-26_routing-composition-and-legendre-shells`  
**Historical Study Dates:** July 23–26, 2026  
**Public Clean-Room Compilation:** December 7, 2026

| Study | Primary Workload / Surface | Key Verified Numbers | Disposition & Executable Proof |
|---|---|---|---|
| `oracle-headroom-and-embedding-routing` | `4` BEIR corpora x `3` encoder families (`720` obs, `240` query groups, `12` cells) | Forward `0.528364`, Reverse proxy `0.460307`, Oracle `0.571265` (`+0.042901`); Logistic `0.000000`, 5-NN `-0.001561` / `-0.001754`; `19/21` dual-read features | Router family retired; dataset quarantined from confirmatory reuse |
| `composition-diagnostics-and-permutation-limits` | `31` deterministic counterexample & calibration tests | `4`-block `p_min = 1/24 = 0.041667 > 0.025`; `+0.3` endpoint w/ `0.1` reversal; `rho = 0.8` w/ `8.212429x` peak gain; `0.292893` orthogonal triangle slack | Establishes `B >= 5` block requirement & pseudospectral transient bounds |
| `two-leading-shells-and-decoder-ties` | `32p` codewords of length `8p` (`p > 7, p == 3 mod 4`); `p in {11, 19, 31}` exhaustive check | `7` wrong-type shells (`56` @ `(7p-1)/2`, `8` @ `(7p+7)/2`); `2,016` leading pairs; `336/336` integer ties vs `117/336` `float64` FFT ties (`3.33e-16` roundoff) | Analytic proof closed; unrounded `float64` FFT tie linkage falsified (`code/verify_legendre_shells.py`) |
