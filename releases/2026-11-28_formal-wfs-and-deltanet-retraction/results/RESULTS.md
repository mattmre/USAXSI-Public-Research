# Formal & Empirical Results Summary — Release `2026-11-28`

Machine-readable data: [`nov28_release_results.json`](nov28_release_results.json).

## 1. Machine-Checked Formal Suite (`code/formal/ChelatedFormal/`)

- **Lean 4 Modules & Theorems:** `12` modules containing **`105` theorem declarations** (`+ 12` private helper lemmas), `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only.
- **External Kernel Check (`nanoda_bin 0.4.32`):** **`25,792`** exported declarations verified with zero typechecker errors.

## 2. Preprint Results & Boundaries

| Preprint (`2026-11-28`) | Verified Quantitative Results | Matched-Baseline Boundary |
| :--- | :--- | :--- |
| [`proof-carrying-incremental-wfs`](../papers/proof-carrying-incremental-wfs/manuscript.md) | `0` mismatches across `1,270,000` dynamic WFS checkpoints ($N \in \{1\text{K}, 5\text{K}, 10\text{K}\}$); `0/492` forgeries accepted; `EK5-PCC` mean size/latency: **`94.1 B` / `0.0198 ms` @ `5K` nodes** and **`88.9 B` / `0.0237 ms` (`0.20%` p95 work) @ `10K` nodes**; `OpenAlex` 1-hop notices leave **`81.73%` (`528 / 646`)** of `>= 2`-hop citing works unflagged. | `SQLite WITH RECURSIVE` (`0.093 ms` @ `5K`) ties on monotone acyclic DAGs (`1,020/1,020`) but scores `0.0%` recall on unfounded positive cycles and stratified negations. |
| [`operator-exact-deltanet-retraction`](../papers/operator-exact-deltanet-retraction/manuscript.md) | Operator-exact Chunked-WY state surgery (`6.5e-9` error) on `Qwen3.5-2B-Base` drops `RetractBench` `P4` hidden-state probe AUROC from `1.0000` to **`0.5661`** (vs. `1.0000` / `86.7%` leak for prompt notices). | When mutable spans can be reordered to the prompt tail, prefix-cache truncation achieves `0.5000` AUROC and `0.00000` KL in `74.1 ms` (`2.0×` faster). |
| [`simpler-baselines-and-falsification`](../papers/simpler-baselines-and-falsification/manuscript.md) | Four mechanisms retired in `fp32` by conventional baselines: `QSCCI` vs. nuisance-balanced `CAA` (`n = 260`), `ZeroMu` vs. `CenteredProcrustes`, `CSLS` vs. 2-parameter affine calibration (`90.8%–95.8%` recovery), and learned exfiltration overlays vs. deterministic `0.167%`-FPR DLP (`<= +0.5 pp`). | Establishes simpler conventional baselines as mandatory defaults across all four tasks. |
