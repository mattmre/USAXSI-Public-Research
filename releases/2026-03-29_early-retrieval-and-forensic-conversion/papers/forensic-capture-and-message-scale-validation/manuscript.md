# Hash-Chained Web Capture Provenance and Short-Message Format (RSMF) Scale Validation: Parallel Speedups, Round-Trip Fidelity, and Retracting a Replay-Bound Streaming Claim

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2025-09-06 to 2026-03-29 (`Cohort 2026-03-29`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-03-29_early-retrieval-and-forensic-conversion`  
**Canonical Web Edition:** [https://usaxsi.com/research/papers/forensic-capture-and-message-scale-validation/](https://usaxsi.com/research/papers/forensic-capture-and-message-scale-validation/)  
**Source & Results Archive:** [https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-03-29_early-retrieval-and-forensic-conversion](https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-03-29_early-retrieval-and-forensic-conversion)

## Abstract

Evidentiary web captures and modern short-message e-discovery collections (WhatsApp, Slack, Discord) impose dual engineering requirements: cryptographic chain-of-custody verification from acquisition to production, and predictable memory/latency scaling when converting chat exports into Relativity Short Message Format (RSMF) [1], [2] and EDRM/Concordance load files [3]. We report an integrated provenance specification and empirical scale-validation study combining our September 2025 fail-closed web-capture hash-manifest architecture with March 2026 seeded synthetic RSMF conversion benchmarks. Across \(8 \times 5{,}000\)-message multi-file workloads (\(40{,}000\) events), 4-worker parallel batch conversion reduced wall-clock time from \(48.34\;\mathrm{s}\) to \(30.84\;\mathrm{s}\) (\(1.57\times\) speedup) while lowering per-process peak Python heap from \(128.95\;\mathrm{MB}\) to \(60.77\;\mathrm{MB}\). An additive streaming RSMF writer processed \(10{,}000\) attachment-backed events in \(0.55\;\mathrm{s}\) at \(7.40\;\mathrm{MB}\) peak heap versus \(1.61\;\mathrm{s}\) and \(16.45\;\mathrm{MB}\) for the standard writer (\(2.93\times\) faster), while \(27/27\) Concordance DAT/OPT and EDRM XML round-trip checks passed. Crucially, our post-feature code and runtime audit uncovered and **retracted two overstated internal claims**: (i) migrated streaming-iterator parser methods yielded zero latency or memory advantage at \(10{,}000\) messages (WhatsApp \(7.23\;\mathrm{s}\) vs. \(6.89\;\mathrm{s}\); Slack \(4.07\;\mathrm{s}\) vs. \(4.09\;\mathrm{s}\)) because their base hook executed full-document parse followed by in-memory event replay; and (ii) an earlier `10K < 50 MB` memory assertion had passed only because `tracemalloc` was bracketed outside the parse window (corrected heap: \(84.9\;\mathrm{MB}\) at \(10\mathrm{K}\) and \(228.4\;\mathrm{MB}\) at \(100\mathrm{K}\)).

---

## 1. Introduction: Evidentiary Provenance Meets O(N) Parser Reality

Digital investigations and civil discovery increasingly depend on dynamic web archives and multi-participant messaging exports rather than static office documents [1], [3], [4]. Unlike conventional ETL pipelines where silent truncation or best-effort parsing is tolerated, forensic document acquisition and short-message conversion must satisfy strict evidentiary admissibility standards [5], [6]: every byte of an acquired web resource or converted RSMF 1.0/2.0 RFC 5322/ZIP package [2], [7] must link deterministically to its source hash, participant roster, and conversation timeline.

Beginning in September 2025, we specified a fail-closed cryptographic capture manifest architecture combining content-addressed SHA-256 digests, binary Merkle tree commitments [8], detached Ed25519/PKI signatures, and RFC 3161 trusted timestamping tokens [9]. In February and March 2026, we paired those provenance invariants with a local-only performance and round-trip validation campaign across short-message format parsers and load-file writers. Rather than accepting prior phase-completion summaries at face value, the March 2026 validation audited actual Python heap allocations (`tracemalloc`), inspected underlying iterator execution paths, and tested round-trip structural survival across EDRM XML and Concordance delimited load files [3].

---

## 2. Cryptographic Capture & RSMF Packaging Invariants

Let an acquired evidentiary bundle consist of \(m\) raw artifacts \((b_1, \ldots, b_m)\) with canonical metadata headers \((h_1, \ldots, h_m)\). Fail-closed provenance verification enforces a four-stage chain from raw capture to downstream review:

1. **Leaf Content Binding:** Each artifact is hashed immediately upon acquisition as \(\ell_j = \mathrm{SHA256}(\texttt{0x00} \parallel h_j \parallel \mathrm{SHA256}(b_j))\), preventing second-preimage leaf/interior node confusion [8].
2. **Merkle Root & RFC 3161 Timestamping:** Interior nodes compute \(u = \mathrm{SHA256}(\texttt{0x01} \parallel u_L \parallel u_R)\) up to root \(R_{\mathrm{capture}}\), which is bound to a detached signature and an RFC 3161 `TimeStampToken` [9]. Any missing leaf digest, timestamp mismatch, or extra unindexed attachment triggers immediate fail-closed rejection rather than partial import.
3. **RSMF Manifest & Load-File Lineage:** When chat exports are packaged into RSMF (an RFC 5322 MIME wrapper enclosing a ZIP archive payload with a JSON event manifest and extracted media attachments [2], [7]), participant IDs, conversation channels, event timestamps, and parent-reply pointers must survive round-trip export to Concordance DAT/OPT and EDRM XML [3].

Importantly, even when all cryptographic and schema checks pass—reaching an internal readiness audit score of \(92/100\) on our September 2025–June 2026 web-capture verification checklist—we withheld a "v1.0 production-certified" label wherever end-to-end throughput benchmarks or third-party custody audits remained incomplete.

---

## 3. Empirical RSMF Performance Validation and Retracted Streaming Claims

All timing and heap measurements were executed locally on Windows 10 (`10.0.26200`, Python `3.11.0`) over deterministically generated synthetic messaging fixtures (`seed = 42`) so no private custodian communications were touched.

### 3.1 Multi-Worker Batch Speedup vs. Parser Replay Fallback

Table 1 reports the three core March 24, 2026 validation experiments: multi-process batch conversion (`8` WhatsApp files \(\times\) `5,000` messages = `40,000` events), `parse()` vs. `parse_streaming()` across `10,000`-message synthetic exports for WhatsApp, Slack, and Discord, and standard `RSMFWriter` vs. `StreamingRSMFWriter` across `10,000` events with `25` binary attachments.

| Subsystem & Workload | Baseline / Sequential Path | Candidate / Streaming Path | Measured Speedup & Heap Delta | Audit Verdict |
|---|---|---|---|---|
| **Multi-File Batch** (`8 × 5,000` WhatsApp msgs) | `workers=1`: `48.34 s`, `128.95 MB` peak | `workers=4`: `30.84 s`, `60.77 MB` peak | `1.57×` faster; `-52.9%` per-worker peak heap | **Validated** (sub-linear multi-file gain) |
| **WhatsApp Parser** (`10,000` msgs) | Batch parse: `6.89 s`, `18.70 MB` peak | Iterator wrapper: `7.23 s`, `18.53 MB` peak | `0.95×` (`+0.34 s` slower); `0` streamed participants | **Streaming claim retracted** (full-document replay) |
| **Slack Parser** (`10,000` msgs) | Batch parse: `4.09 s`, `21.80 MB` peak | Iterator wrapper: `4.07 s`, `21.37 MB` peak | `1.00×` tie; `0` streamed conversations | **Streaming claim retracted** (full-document replay) |
| **Discord Parser** (`10,000` msgs) | Batch parse: `2.56 s`, `35.48 MB` peak | Iterator wrapper: `2.41 s`, `35.34 MB` peak | `1.06×` noise-level tie; full DOM retained | **Streaming claim retracted** (full-document replay) |
| **RSMF Package Writer** (`10,000` events, `25` attachments) | Standard writer: `1.61 s`, `16.45 MB`, `906,758 B` | Incremental writer: `0.55 s`, `7.40 MB`, `216,618 B` | `2.93×` faster; `-55.0%` peak Python heap | **Validated improvement** (still buffers `BytesIO` ZIP) |

**Why the "streaming parser" claim failed:** Runtime inspection revealed that all three migrated parsers inherited a base event-generator hook that invoked the batch parser first to materialize the entire RSMF document in RAM and subsequently yielded items from the in-memory event array, emitting zero incrementally streamed participant or conversation records. Consequently, memory complexity remained strictly \(\mathcal{O}(N)\) in message count \(N\):

\[
M_{\mathrm{peak}}(N) = M_{\mathrm{runtime}} + c_{\mathrm{raw}}\,N + c_{\mathrm{msg}}\,N + c_{\mathrm{event}}\,N = \Theta(N).
\]

Even the genuinely faster `StreamingRSMFWriter` (\(0.55\;\mathrm{s}\) vs. \(1.61\;\mathrm{s}\)) still assembled the JSON event manifest in memory and buffered ZIP/EML payloads via in-memory `BytesIO.getvalue()`, meaning end-to-end bounded-\(\mathcal{O}(1)\) memory was **not** achieved and had to be narrowed in documentation.

### 3.2 Scale Baselines, Memory-Window Forensics, and Round-Trip Checks

On March 29, 2026, we re-instrumented `tracemalloc` after discovering that an earlier `10K < 50 MB` unit gate had started and stopped heap tracing *outside* the main parse call. Table 2 summarizes the corrected scale-tier and load-file round-trip measurements (`seed = 42`, `10` WhatsApp participants; `10` Slack channels / `20` users).

| Validation Surface | Scale / Test Count | Observed Elapsed / Throughput | Corrected Peak Python Heap | Honest Boundary / Disposition |
|---|---:|---|---|---|
| WhatsApp `5,000`-msg tier (`0.3 MB` TXT) | `5,001` events | `13.0 s` (`385 msg/s`) | `78 MB` | Validated baseline |
| WhatsApp `50,000`-msg tier (`2.9 MB` TXT) | `50,001` events | `34.3 s` (`1,458 msg/s`) | `96 MB` | Validated baseline |
| WhatsApp re-windowed `10K` / `100K` heap check | `10K` / `100K` msgs | — | `84.9 MB` / `228.4 MB` | Old `< 50 MB` @ 10K gate invalidated; `< 500 MB` @ 100K passed |
| Slack `2,000`-msg tier (`0.04 MB` ZIP) | `2,000` events | `10.7 s` (`188 msg/s`) | `74 MB` | Validated baseline |
| Slack `20,000`-msg tier (`0.4 MB` ZIP) | `20,000` events | `18.7 s` (`1,070 msg/s`) | `98 MB` | Validated baseline |
| `500K`–`5M` msg tiers (`100 MB`–`1 GB`) | Omitted (\(\Theta(N)\) bound) | — | Projected `1–2+ GB` heap | Claims above `100K` withheld under \(\Theta(N)\) parser residency |
| Concordance DAT/OPT & EDRM XML round-trip | `27` round-trip tests | `27 / 27` passed (`100%`) | — | `4` cross-vendor load-file convention gaps documented |
| Format parser registry audit | `198` registered classes | `22` enabled, `176` disabled | — | Only verified parsers enabled by default |

---

## 4. Scope Boundaries and Methodological Takeaways

1. **Synthetic vs. Custodian Corpora:** All timing and memory figures reflect deterministic synthetic fixtures (`seed = 42`) under Python `tracemalloc` (which tracks Python heap allocations rather than C-extension RSS [10]); real custodian exports containing malformed encodings or large video attachments exhibit wider variance.
2. **API Naming Is Not Algorithmic Proof:** Naming a subclass `StreamingParser` or wrapping a batch parser in a Python generator (`yield from doc.events`) creates the illusion of streaming without altering \(\Theta(N)\) memory residency. Every bounded-memory claim requires a slope test \(d M_{\mathrm{peak}} / d N \approx 0\) across at least two orders of magnitude in \(N\).
3. **Bracketed Profiler Auditing:** Memory assertions that pass suspiciously easily must be audited with deliberate synthetic allocation spikes inside the target function to prove the profiler window actually encloses execution.

---

## References

[1] Electronic Discovery Reference Model (EDRM), *EDRM Messaging and Short Message Metadata Primer*, Duke Law / EDRM Standards, 2023.

[2] Relativity ODA LLC, *Relativity Short Message Format (RSMF) 2.0 Specification*, Technical Specification, 2023.

[3] Electronic Discovery Reference Model (EDRM), *EDRM XML Interchange Schema v1.2*, Technical Standard, 2020.

[4] S. Garfinkel, "Digital forensics research: The next 10 years," *Digital Investigation*, vol. 7, pp. S64–S73, 2010.

[5] National Institute of Standards and Technology (NIST), *Guide to Integrating Forensic Techniques into Incident Response*, NIST Special Publication 800-86, 2006.

[6] P. W. Grimm, M. V. Capra, and G. P. Joseph, "Authenticating digital evidence," *Baylor Law Review*, vol. 69, no. 1, pp. 1–55, 2017.

[7] P. Resnick (Ed.), *Internet Message Format*, IETF RFC 5322, Oct. 2008.

[8] R. C. Merkle, "A digital signature based on a conventional encryption function," in *Advances in Cryptology — CRYPTO '87*, Springer, 1988, pp. 369–378.

[9] C. Adams, P. Cain, D. Pinkas, and R. Zuccherato, *Internet X.509 Public Key Infrastructure Time-Stamp Protocol (TSP)*, IETF RFC 3161, Aug. 2001.

[10] V. Stinner, *PEP 454 — Add a New tracemalloc Module to Trace Python Memory Allocations*, Python Enhancement Proposal, 2013.
