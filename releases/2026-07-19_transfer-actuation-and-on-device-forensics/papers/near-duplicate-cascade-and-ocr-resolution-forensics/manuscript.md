# Detector-Resolution Line Drops, Silent CPU Fallbacks, and Near-Duplicate Cascade Calibration in Offline Forensic Document Pipelines

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-05-22 to 2026-07-19 (`Cohort 2026-07-19`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-07-19_transfer-actuation-and-on-device-forensics`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/near-duplicate-cascade-and-ocr-resolution-forensics/](https://usaxsi.com/research/papers/near-duplicate-cascade-and-ocr-resolution-forensics/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics)

## Abstract

Air-gapped document-triage systems in legal and investigative workflows combine optical character recognition (OCR) with multi-signal near-duplicate retrieval (dense embeddings, lexical BM25, and MinHash locality-sensitive hashing). Both stages are vulnerable to silent configuration and harness bugs that look benign under relaxed thresholds. We present two empirical post-mortems conducted between May and July 2026 on controlled synthetic fixtures. First, when a two-page 300-DPI OCR canary failed with a page-1 normalized Character Error Rate (CER) of **\(0.125668\)** (\(94\) edits across \(748\) expected characters), we refused a proposal to relax the CER gate from `0.0` to `0.02` and traced the failure to PaddleOCR's default `960`-pixel long-side detector limit [1], which omitted an entire 94-character line (`8` lines detected in `2.609 s`). Raising the detector long-side resize limit to **`1536` pixels** recovered all `9` lines (`0.000` CER on both `748`-char page 1 and `131`-char page 2 in `3.008 s` CPU; `2500 px` over-split titles into `10` lines in `4.014 s`). Auditing the distributed worker topology simultaneously revealed that "GPU" queues pointed to a Python container carrying CPU `paddlepaddle`; rebuilding a fail-closed CUDA 12.6 / cuDNN 9.5.1 worker (shrinking build context from `~1 GiB` to `76.21 MiB`) achieved `0.000` CER in **`0.7999 s`** (page 1) and **`0.1875 s`** (page 2) on an RTX 3080 Laptop GPU (`285 MiB` VRAM) with `31/31` qualified air-gapped language preloads (`3` unsupported codes explicitly excluded). Second, on a 100-query near-duplicate cascade fixture (`50` pairs, `15` decoys), wiring real MiniLM cosine + Okapi-BM25 + \(4\times 32\) MinHash improved MRR from `0.668` to `0.692`, Recall@5 from `0.686` to `0.857`, and hard-tier Precision@\(k\) from `0.20` to `0.60`—verified non-mocked by Jaccard-impossible negative decoy cosines (`-0.0372`) and BM25 scores `> 1.0` (`~13.5`)—while openly disclosing an initial `1.0` decoy false-positive keying defect and zero incremental MinHash collisions on short paragraphs.

---

## 1. Introduction: Refusing Threshold Relaxation in Forensic Pipelines

When an automated verification canary fails in an enterprise document pipeline, teams face an immediate temptation: widen the error tolerance (for instance, raising an allowed Character Error Rate ceiling from `0.00` to `0.02`, or accepting binary `{0.0, 1.0}` stand-in scores in a fusion calibrator) so release velocity continues uninterrupted. In evidentiary document processing, however, a \(12.6\%\) single-page character drop or a CPU container silently impersonating a GPU worker represents an unrecoverable loss of custodial completeness or cluster throughput.

This report consolidates two clean-room engineering investigations from Summer 2026 demonstrating why **fail-closed hardware/metric gates** uncover root-cause defects that threshold relaxation would have buried permanently.

---

## 2. Investigation I: OCR Detector Resolution and Silent CPU Fallback

### 2.1 Why `960 px` Dropped an Entire 94-Character Line

Standard two-stage OCR pipelines first run a differentiable binarization (DBNet) text detector [2] on a downsampled page image whose longest dimension is clamped to \(L_{\max}\), followed by sequence recognition (SVTR/CRNN) over detected bounding boxes [1]. For a US Letter page rasterized at \(300\;\mathrm{DPI}\) (\(2550 \times 3300\) pixels), clamping the vertical axis to PaddleOCR's default \(L_{\max} = 960\) compresses vertical stroke height by a factor of \(3300 / 960 = 3.4375\times\):

\[
h_{\mathrm{det}}(L_{\max}) = h_{\mathrm{source}} \cdot \min\!\left(1,\, \frac{L_{\max}}{\max(W, H)}\right).
\]

On our tracked two-page synthetic canary (`748` normalized characters on page 1, `131` on page 2), the source raster and searchable-PDF foreground both preserved every glyph (\(0.99893\) and \(0.99930\) render similarity), yet page 1 failed with `edit_distance = 94` (\(\mathrm{CER} = 94 / 748 = 0.125668\)). Rather than punctuation noise, DBNet at \(960\;\mathrm{px}\) emitted zero bounding box for one complete 94-character line.

Table 1 details the controlled detector-resolution sweep on CPU alongside the rebuilt fail-closed CUDA 12.6 GPU worker proof (NVIDIA RTX 3080 Laptop GPU, Compute Capability `8.6`, `16,384 MiB` VRAM, PaddlePaddle-GPU `3.0.0`, PaddleOCR `2.9.1`).

| Execution Surface & Detector Long-Side Limit | Page-1 Lines Found | Page-1 Chars / Edits / CER | Page-2 Chars / Edits / CER | Direct Inference Time | Engineering Verdict |
|---|---:|---|---|---:|---|
| CPU Container @ `960 px` (stock default) | `8` (1 line omitted!) | `654 / 94 / 0.125668` | `131 / 0 / 0.000` | `2.609 s` (p1) | **FAIL** — full 94-char line dropped |
| **CPU Container @ `1536 px` (qualified default)** | **`9` (exact)** | **`748 / 0 / 0.000`** | **`131 / 0 / 0.000`** | **`3.008 s` (p1)** | **PASS** — lowest exact-grouping limit |
| CPU Container @ `1920 px` | `9` (exact) | `748 / 0 / 0.000` | `131 / 0 / 0.000` | `3.369 s` (p1) | Redundant latency (`+12.0%` vs `1536`) |
| CPU Container @ `2500 px` | `10` (title over-split) | `748 / 0 / 0.000` | `131 / 0 / 0.000` | `4.014 s` (p1) | Over-segments large header glyphs |
| **Fail-Closed GPU Worker @ `1536 px` (RTX 3080)** | **`9` (exact)** | **`748 / 0 / 0.000`** | **`131 / 0 / 0.000`** | **`0.7999 s` (p1) / `0.1875 s` (p2)** | **`3.76×` faster p1; `285 MiB` VRAM** |
| Distributed Broker Path (RabbitMQ + Celery + PG16) | `9` (exact) | `748 / 0 / 0.000` | — | `3.727 s` end-to-end | Fixed queue-ready & nodename healthcheck |

### 2.2 Catching the Silent CPU Container & Offline Air-Gap Limits

Auditing the container orchestration recipes exposed a classic infrastructure blind spot: the `ocr_gpu` queue reserved NVIDIA devices via Docker Compose, but its image installed the CPU-only `paddlepaddle` wheel, silently falling back to CPU execution without throwing an error. We enforced a **fail-closed GPU entrypoint** requiring (i) CUDA-compiled Paddle (`cpu` package absent), (ii) visible `gpu:0`, and (iii) an exact on-device tensor arithmetic probe (`14.0 == 14.0`) before accepting broker traffic, while trimming `.dockerignore` build context from `~1 GiB` to `76.21 MiB`. With Docker networking completely disabled (`--network none`), `31/31` qualified language packs preloaded offline (`45/45` offline API routes green), while three unsupported PaddleOCR 2.9.1 language codes (`el`, `fi`, `kn`) were explicitly documented as excluded rather than claiming unverified 34-pack coverage.

---

## 3. Investigation II: Anti-Rigging Forensics in Near-Duplicate Cascade Retrieval

In large document reviews, near-duplicate and conceptual-paraphrase triage combines lexical shingling/MinHash [3], BM25 [4], and dense bi-encoder cosine similarity [5] via Reciprocal Rank Fusion (RRF) or calibrated score fusion [6]. During an initial May 22, 2026 offline evaluation over a 100-query synthetic benchmark (`50` true pairs across easy/medium/hard paraphrase tiers plus `15` off-topic decoys), two harness defects surfaced: (i) an identifier-keying bug initially drove decoy false-positive rate to `1.0` with identical outputs across three threshold presets; and (ii) the calibration harness initially pooled a pure-stdlib Jaccard overlap stand-in (\(\in [0, 1]\)) rather than real dense and BM25 magnitudes.

Table 2 reports the corrected June 13–19, 2026 cascade evaluation over a memory-capped (`512 MiB`) ephemeral Qdrant vector store and in-memory Okapi-BM25 + \(4 \times 32\) MinHash engine (with shingle parameters byte-pinned between evaluator and worker).

| Metric / Diagnostic Check | Character/Lexical N-Gram Baseline | Dense (MiniLM) + Okapi-BM25 + MinHash Cascade | Forensic Verification & Honest Caveat |
|---|---:|---:|---|
| Mean Reciprocal Rank (MRR) | `0.668` | **`0.692`** | `+0.024` MRR lift on 100-query synthetic suite |
| Precision@5 (`P@5`) | `0.480` | **`0.600`** | `+12.0 pp` top-5 precision |
| Recall@5 (`R@5`) | `0.686` | **`0.857`** | `+17.1 pp` top-5 recall |
| Hard-Paraphrase Tier `P@k` | `0.200` | **`0.600`** | **`3.0×` lift** where lexical overlap vanishes |
| Decoy False Positives @ 5 | `0.190` | `0.200` | Comparable decoy floor (`+0.010`) |
| **Anti-Stand-In Magnitude Proof** | Jaccard bounded to `[0, 1]` | Cosine **`-0.0372`** (`doc_decoy`); BM25 **`~13.5`** | Physically impossible under `[0, 1]` Jaccard relabeling |
| **MinHash `4×32` LSH Band Activity** | — | **`0` band collisions on short paragraphs** | \(P(\text{band}) = J^{32} \approx 0\); live fusion carried `['dense', 'lexical']` |

**Why negative cosines and \(J^{32}\) matter:** Checking that `doc_decoy` produced a negative MiniLM cosine (`-0.0372`, while paraphrase `doc_b1` ranked `#1` at `0.9829`) and Okapi-BM25 exceeded `1.0` (`~13.5`) provides an algebraic proof that real neural and BM25 engines executed rather than a rescaled `[0, 1]` Jaccard mock. At the same time, because short distinct synthetic paragraphs have low shingle Jaccard \(J\), a 4-band, 32-row-per-band LSH scheme fires with probability \(1 - (1 - J^{32})^4 \approx 0\) [3], meaning the MinHash branch contributed zero live magnitudes on this short-text fixture—a coverage boundary we disclose explicitly rather than claiming three-signal lift.

---

## 4. Scope Boundaries

Both studies were executed on controlled, public-safe synthetic fixtures (`2`-page 300-DPI canary PDF and `100`-query synthetic paraphrase/decoy corpus) on single-node workstation GPUs (RTX 3080 Laptop 16 GB). They establish deterministic pipeline correctness, detector-resolution bounds, fail-closed GPU verification, and score-fusion calibration integrity; multi-host terabyte-scale cluster throughput and degraded third-generation fax/microfilm CER require dedicated corpus benchmarks.

---

## References

[1] Y. Du et al., "PP-OCR: A practical ultra lightweight OCR system," *arXiv preprint arXiv:2009.09941*, 2020.

[2] M. Liao, Z. Wan, C. Yao, K. Chen, and X. Bai, "Real-time scene text detection with differentiable binarization," in *Proc. AAAI*, 2020, pp. 11474–11481.

[3] A. Z. Broder, "On the resemblance and containment of documents," in *Proc. Compression and Complexity of Sequences*, IEEE, 1997, pp. 21–29.

[4] S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Found. Trends Inf. Retr.*, vol. 3, no. 4, pp. 333–389, 2009.

[5] W. Wang et al., "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Proc. NeurIPS*, 2020, pp. 5776–5788.

[6] G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal rank fusion outperforms condorcet and individual rank learning methods," in *Proc. ACM SIGIR*, 2009, pp. 758–759.
