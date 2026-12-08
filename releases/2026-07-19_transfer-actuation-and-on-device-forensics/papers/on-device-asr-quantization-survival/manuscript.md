# INT8 Survives, FP16 Crashes: Deployment-Survival Forensics for On-Device Speech Recognition and Local Grammar Post-Processing

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-06-05 to 2026-07-09 (`Cohort 2026-07-19`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-07-19_transfer-actuation-and-on-device-forensics`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/on-device-asr-quantization-survival/](https://usaxsi.com/research/papers/on-device-asr-quantization-survival/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-07-19_transfer-actuation-and-on-device-forensics)

## Abstract

Deploying local, air-gapped speech-to-text (ASR) and grammatical error correction (GEC) pipelines on workstation GPUs and CPUs exposes runtime survival modes that leaderboard evaluations rarely test. We report a deployment-survival study conducted in June–July 2026 on an NVIDIA RTX 3090 (24 GB, ONNX DirectML execution provider) and local CPU runtime over deterministic subsets of LibriSpeech `test-clean` (\(n = 300\) utterances, \(2{,}198.5\;\mathrm{s}\) audio [1]) and JFLEG `dev` (\(n = 100\) four-reference sentences [2]). In speech recognition, INT8-quantized FastConformer-RNNT (`parakeet-v3-int8` [3], [4]) completed all \(300/300\) utterances with **\(2.61\%\) corpus Word Error Rate** (\(154 / 5{,}907\) word edits; \(2.97\%\) mean-clip WER) at **\(8.05\times\) real-time** (`0` failures), achieving a \(7.01\times\) DirectML speedup over CPU on a \(72\;\mathrm{s}\) recording (\(4{,}577\;\mathrm{ms}\) vs. \(32{,}066\;\mathrm{ms}\)) with byte-identical transcripts and \(283\;\mathrm{ms}\) median / \(412\;\mathrm{ms}\) p95 CPU turn latency (\(n = 30\)). By contrast, the higher-precision **FP16 variant (`parakeet-v3-fp16`) panicked deterministically at utterance \(i = 175\)** (\(\approx 27\;\mathrm{s}\)) with an out-of-bounds tensor index inside RNNT decoding; we refuse to report partial-subset WER. In local GEC, a Q4\_K\_M 3B Llama-3.2 fine-tune initially collapsed to **\(0.0564\) GLEU** with \(55/100\) guardrail fallbacks when served under a generic ChatML+SYSTEM prompt, then jumped to **\(0.7322\) GLEU** (\(274\;\mathrm{ms}\) median latency, `0` fallbacks) once re-wired to its native header template without a system turn—outperforming both a fine-tuned 0.5B model (\(0.6399\) GLEU, \(196\;\mathrm{ms}\)) and stock `Qwen2.5-0.5B-Instruct` Q4\_K\_M (\(0.6131\) GLEU, \(178\;\mathrm{ms}\)) [5].

---

## 1. Introduction: Why Higher Precision and Larger Models Fail Silently on Edge Runtimes

On-premise forensic transcription, clinical dictation, and air-gapped voice interfaces require two sequential local inference stages: an acoustic-phonetic transducer mapping 16 kHz mono audio into raw lexical tokens [3], [4], followed by a low-latency language-model post-processor correcting disfluencies and orthography [2], [6]. Conventional wisdom assumes two monotonic scaling rules:

1. **Precision Monotonicity:** An FP16 ONNX export should match or exceed the stability and accuracy of its INT8-quantized counterpart.
2. **Parameter-Scale Monotonicity:** Replacing a 0.5B instruction model with a 3B domain-tuned GEC checkpoint should immediately improve GLEU [7] inside a shared OpenAI/Ollama chat endpoint.

When we benchmarked both stages end-to-end on real workstation hardware (June 3–5 and July 9, 2026), both assumptions broke in illuminating ways—not because of intrinsic weight quality, but because of **long-sequence tensor-indexing bugs in the FP16 runtime path** and **chat-template framing mismatches in local GGUF serving**.

---

## 2. Evaluation Protocol, Metrics, and Hardware

### 2.1 Speech Recognition Harness (`LibriSpeech test-clean`, \(n = 300\))

Three hundred utterances totaling \(2{,}198.5\;\mathrm{s}\) (\(36.64\;\mathrm{min}\)) were sampled with a fixed deterministic seed from LibriSpeech `test-clean` [1] and transcoded to 16 kHz mono PCM WAV. Corpus-aggregate Word Error Rate (WER) and amortized real-time factor (\(\mathrm{RTFx}\), including cold call-0 model initialization) are defined over edit distance \(e_i = \mathrm{Lev}(w_i^{\mathrm{hyp}}, w_i^{\mathrm{ref}})\) and reference word count \(N_i\):

\[
\mathrm{WER}_{\mathrm{corpus}} = \frac{\sum_{i=1}^{300} e_i}{\sum_{i=1}^{300} N_i}, \qquad \mathrm{RTFx} = \frac{\sum_{i=1}^{300} T_{\mathrm{audio}, i}}{T_{\mathrm{load}} + \sum_{i=1}^{300} T_{\mathrm{infer}, i}}.
\]

Execution ran in compiled Rust release binaries via ONNX Runtime with the DirectML execution provider on an NVIDIA GeForce RTX 3090 (24 GB VRAM), paired with multi-segment streaming and CPU latency profiles.

### 2.2 Grammatical Error Correction Harness (`JFLEG dev`, \(n = 100\))

The first \(100\) source sentences of JFLEG `dev` [2] (4 human reference corrections per sentence) were evaluated at temperature \(T = 0\) through the live local HTTP chat post-processor accompanied by a deterministic length/conversational-refusal guardrail. Quality is measured via mean four-reference sentence GLEU [7], which rewards reference-matching edits while penalizing uncorrected source n-grams (so echoing an erroneous input unchanged receives a low score).

---

## 3. Empirical Results

### 3.1 ASR Precision Survival, GPU-vs-CPU Scaling, and Streaming Amortization

Table 1 reports the complete acoustic recognition and latency measurements across June 5 and July 9, 2026.

| Evaluation Dimension | Model & Execution Backend | Sample / Duration | WER (Edits / Words) | Speed / Latency | Failures & Forensic Note |
|---|---|---|---|---|---|
| **300-Clip Benchmark** | `parakeet-v3-int8` (DirectML GPU) | `n = 300` (`2,198.5 s`) | **`2.61%`** (`154 / 5,907`; `2.97%` mean-clip) | **`8.05×` RTFx** | `0` failures; full completion |
| **300-Clip Benchmark** | `parakeet-v3-fp16` (DirectML GPU) | Aborted @ `i = 175` (`~27 s`) | **Withheld** (`0.091` 1-clip smoke) | Aborted | **Deterministic RNNT `index < dim` panic** |
| **Long-Clip Parity** | `parakeet-v3-int8` (DirectML vs. CPU) | `72.0 s` recording | Byte-identical transcript | `4,577 ms` GPU vs. `32,066 ms` CPU (`7.01×`) | `109 s` cold load; `1.0×` on `0.56 s` clip |
| **Incremental Streaming** | Segment-pipelined vs. batch post-release | `32` segs (`279` words) | `279 / 279` word parity | `11,968 ms → 518 ms` post-release | Overlap hides work during speech; total compute unchanged |
| **Single-Segment Turn** | Segment-pipelined vs. batch post-release | `1` segment | Exact parity | `4,716 ms → 600 ms` post-release | Pre-allocated warm session |
| **CPU-Only Interactive** | `parakeet-v3-int8` (CPU, 2026-07-09) | `n = 30` interactive turns | Verified | **p50 `283 ms` · p95 `412 ms`** | Downstream polish used rule fallback |

**Why FP16 crashed while INT8 survived:** Isolating utterance `i = 175` (LibriSpeech utterance ID `2961-960-0000`, a ~27-second, ~60-word reading) reproduced the exact out-of-bounds dimension assertion (`assertion failed: index < dim` inside the Rust `ndarray` tensor runtime) in a single-line manifest under `parakeet-v3-fp16`, whereas `parakeet-v3-int8` transcribed the identical recording cleanly at `2.0%` WER. Publishing WER over clips `1..174` would selectively censor long utterances where RNNT time-step buffers overflow; we therefore record FP16 status strictly as `CRASHED`. Notice also the honest streaming distinction: reducing post-speech release latency from `11,968 ms` to `518 ms` across 32 segments shifts encoder work concurrently beneath active speech rather than reducing total FLOPs.

### 3.2 GEC Model Scaling vs. Chat-Template Mis-Wiring

Table 2 compares local grammar post-processing models on JFLEG-100 (`T = 0`).

| Model Checkpoint & Quantization | Prompt Template Wiring | JFLEG GLEU | Warm Latency (Median / Mean) | Scored / Fallbacks | Unchanged Source Echoes |
|---|---|---:|---|---:|---:|
| **3B Llama-3.2 GEC (`Q4_K_M`)** | **Native Llama-3 header (`text → corrected`, no SYSTEM)** | **`0.7322`** | `274 ms / 294 ms` | `100 / 0` | `24 / 100` |
| **0.5B Fine-Tuned Qwen2.5 (`F16`)** | ChatML + GEC `SYSTEM` prompt | `0.6399` | `196 ms / 330 ms` | `100 / 0` | `27 / 100` |
| **Stock `Qwen2.5-0.5B-Instruct` (`Q4_K_M`)** | ChatML + GEC `SYSTEM` prompt | `0.6131` | **`178 ms / 185 ms`** | `100 / 0` | `37 / 100` |
| *3B Llama-3.2 GEC (`Q4_K_M`, initial run)* | *Mis-wired generic ChatML + `SYSTEM` prompt* | *`0.0564`* | *`248 ms / 267 ms`* | *`45 / 55`* | *`0 / 45`* |

**The \(13\times\) GLEU swing (`0.0564 -> 0.7322`) on identical weights:** Under generic ChatML with a system instruction—the exact template required by the 0.5B Qwen2.5 models [5]—the 3B Llama-3.2 fine-tune [8] treated ungrammatical inputs as conversational prompts, replying *"I'm sorry, but I don't understand. Can you please clarify?"* and triggering our deterministic guardrail fallback on `55/100` sentences. Inspecting the GGUF's embedded `tokenizer.chat_template` revealed that the checkpoint had been fine-tuned without a system message using `<|start_header_id|>text<|end_header_id|>` to `<|start_header_id|>corrected<|end_header_id|>`. Restoring its native template elevated GLEU to `0.7322` (`+9.23` GLEU points over the 0.5B fine-tune at `+78 ms` median latency) with zero guardrail rejections.

---

## 4. Scope Boundaries and Deployment Rules

1. **Subset Scope:** Figures reflect fixed deterministic subsets (`n = 300` LibriSpeech `test-clean`, `n = 100` JFLEG `dev`) on a single RTX 3090 workstation rather than full-corpus leaderboard runs or noisy far-field telephony corpora.
2. **Template-Bound Model Packaging:** Multi-model local serving catalogs must bind every GGUF/ONNX digest to its exact `tokenizer.chat_template` hash and run a 10-sentence behavioral canary before benchmark admission; comparing models across a shared generic `SYSTEM` wrapper measures template mismatch rather than model capacity.

---

## References

[1] V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, "LibriSpeech: An ASR corpus based on public domain audio books," in *Proc. IEEE ICASSP*, 2015, pp. 5206–5210.

[2] C. Napoles, K. Sakaguchi, and J. Tetreault, "JFLEG: A fluency corpus and benchmark for grammatical error correction," in *Proc. EACL*, 2017, pp. 229–234.

[3] D. Rekesh et al., "Fast Conformer with linearly scalable attention for efficient speech recognition," in *Proc. IEEE ASRU*, 2023, pp. 1–8.

[4] A. Graves, "Sequence transduction with recurrent neural networks," *arXiv preprint arXiv:1211.3711*, 2012.

[5] A. Yang et al., "Qwen2.5 technical report," *arXiv preprint arXiv:2412.15115*, 2024.

[6] C. Bryant, Z. Yuan, M. R. Qorib, H. Cao, H. T. Ng, and T. Briscoe, "Grammatical error correction: A survey of the state of the art," *Comput. Linguist.*, vol. 49, no. 3, pp. 643–701, 2023.

[7] C. Napoles, K. Sakaguchi, M. Post, and J. Tetreault, "Ground truth for grammaticality correction metrics," in *Proc. ACL-IJCNLP*, 2015, pp. 588–593.

[8] A. Dubey et al., "The Llama 3 herd of models," *arXiv preprint arXiv:2407.21783*, 2024.
