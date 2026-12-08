# Release 2026-07-19 — Structured Historical Results Ledger

**Cohort:** `2026-07-19_transfer-actuation-and-on-device-forensics`  
**Historical Study Dates:** March 6 – July 19, 2026  
**Public Clean-Room Compilation:** December 7, 2026

| Study | Primary Workload / Surface | Key Verified Numbers | Disposition & Boundary |
|---|---|---|---|
| `retrieval-repeatability-and-transfer` | SciFact + NFCorpus (`all-MiniLM-L6-v2` + `all-mpnet-base-v2` teacher, `alpha in {0.3, 0.5, 0.7}`) | SciFact `0.601228 -> 0.623871` (`+0.022643` @ `0.3`), NFCorpus `0.489323 -> 0.484713` (`-0.004609`) | Non-promotion enforced via conjunctive per-task gate despite `+0.009017` pooled mean |
| `retrieval-gate-actuation-audit` | SciFact `200`-query & `50`-query ordered prefix (`all-MiniLM-L6-v2`) | Reformulation `0/200` & `0/50` fires; Mask `200/200` & `50/50`; MRR `0.606552 -> 0.523980` (`200`), `0.725190 -> 0.581857` (`50`) | Isolated forced wrapper centering confound; mandated bit-exact zero-fire parity tests |
| `on-device-asr-quantization-survival` | LibriSpeech `test-clean` (`n=300`, RTX 3090 DirectML) & JFLEG `dev` (`n=100`) | INT8 `2.61%` WER @ `8.05x` RTFx (`0` fails, `7.01x` GPU/CPU on `72 s`); FP16 panic @ clip `175`; 3B GEC `0.0564 -> 0.7322` GLEU (`274 ms`) | Withheld partial FP16 WER; proved native GGUF chat-template binding critical |
| `near-duplicate-cascade-and-ocr-resolution-forensics` | 300-DPI 2-page OCR canary (CPU + RTX 3080) & `100`-query synthetic cascade (`50` pairs, `15` decoys) | `960 px` `0.125668` CER -> `1536 px` `0.000` CER (`0.7999 s` GPU, `76.21 MiB` build ctx, `31/31` air-gap packs); cascade MRR `0.668 -> 0.692`, `R@5` `0.686 -> 0.857`, hard `P@k` `0.20 -> 0.60` | Caught CPU container on GPU queue; disclosed empty `4x32` MinHash bands on short text |
