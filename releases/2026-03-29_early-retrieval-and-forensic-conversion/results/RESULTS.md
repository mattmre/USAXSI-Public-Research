# Release 2026-03-29 — Structured Historical Results Ledger

**Cohort:** `2026-03-29_early-retrieval-and-forensic-conversion`  
**Historical Study Dates:** September 6, 2025 – March 29, 2026  
**Public Clean-Room Compilation:** December 7, 2026

| Study | Primary Workload / Surface | Key Verified Numbers | Disposition & Boundary |
|---|---|---|---|
| `embedding-adaptation-sweep-audit` | MTEB SciFact (`5,183` docs, `300` queries, 768D `nomic-embed-text`), `3^4 = 81` cells | `0 / 81` > `0.586686` baseline (best `0.586052`, `-0.000634`); `51 / 81` at `0.18696` (`LR >= 0.1`) | Negative result; isolated mutable-corpus & window-IDCG harness defects |
| `forensic-capture-and-message-scale-validation` | Seeded (`seed=42`) WhatsApp/Slack/Discord RSMF + EDRM/Concordance round-trip | `4`-worker batch `48.34 s -> 30.84 s` (`1.57x`); writer `1.61 s -> 0.55 s` (`2.93x`); `1,458 msg/s` @ `50K`; `27/27` round-trip | Validated batch/writer; **retracted** iterator-wrapper streaming claim (full-document replay) and fixed `tracemalloc` window (`84.9 MB` @ `10K`, `228.4 MB` @ `100K`) |
