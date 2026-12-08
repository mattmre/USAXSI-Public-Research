# Storage-Resident Graphs and Near-Data Fitness: An Evidence-Bounded Architecture for Retrieval, Routing, and Candidate Evaluation

**Authors:** USA Nexus Super Intelligence (XSI)  
**Study Conducted / Cohort Date:** 2026-08-26 (`Cohort 2026-08-26`)  
**Public Clean-Room Compilation Date:** 2026-12-07  
**Release Cohort:** `2026-08-26_dense-retrieval-and-evidence-substrates`  
**Canonical Web Edition:** https://usaxsi.com/research/papers/storage-resident-graphs/  
**Source & Results Archive:** https://github.com/mattmre/USAXSI-Public-Research


## Abstract

Moving computation toward storage is attractive when a workload repeatedly transfers a large persistent state to compute only a small result. It is also easy to overstate: a memory-mapped file is not a computational storage device, a modeled latency is not hardware performance, and retrieving or reranking candidates is not equivalent to autoregressive language-model inference. This paper develops an evidence-bounded formulation of **storage-resident graphs and near-data fitness**. The architecture places immutable or slowly changing graph structure, embeddings, packed operators, and candidate state in a storage-oriented substrate; performs locality-preserving retrieval, pruning, or bounded scoring near that state when suitable execution hardware exists; and returns compact candidates and provenance to a host coordinator. We formalize placement as a constrained fitness problem whose benefit is the avoided host-device movement minus local read, compute, coordination, quality-loss, and operational costs. The model yields an explicit break-even condition and separates byte reduction from latency, energy, quality, and deployability claims.

We then report the exact status of the USA Nexus Super Intelligence (XSI) implementation in the reference implementation. The repository contains manifest-driven FP16 and INT8 packed graph artifacts, memory-mapped readers, a NumPy CPU backend, selective row-chunk loading, a disk-backed repository graph memory, an integrated retrieval-and-hand-authored-reranking prototype, a toy mixture-of-experts pruning branch, deterministic USB/emulator payload semantics, and device-class latency simulations. Re-execution on 26 August 2026 reproduced large byte reductions in constructed fixtures: 94.71% fewer bytes than a zero-padded legacy graph, 61.98% fewer streamed bytes in a structured sparse fixture, 75.00% fewer mapped embedding bytes with INT8 storage, and 74.75% fewer mapped bytes in the integrated fixture. The current prequantized INT8 path was slower than its FP32 control (0.6654x), causing the repository promotion evaluator to return defer and iterate. Ten repository-authored retrieval queries achieved 100% top-1 and top-3 hit rates, but this is a small, self-referential diagnostic rather than evidence of external retrieval quality. No physical computational-storage benchmark, energy measurement, production SSD result, generative model run, or scaling experiment is claimed. The principal contribution is therefore a falsifiable architecture and evaluation protocol, accompanied by an exact software baseline and explicit hardware/emulator boundary.

## Keywords

computational storage; near-data processing; storage-resident graph; approximate nearest-neighbor search; retrieval-augmented systems; candidate evaluation; memory mapping; sparse loading; graph memory; evidence-bounded benchmarking

## 1. Introduction

Modern retrieval and adaptive inference systems are increasingly limited not only by arithmetic throughput but by movement among persistent storage, host memory, accelerator memory, and distributed services. Graph indices, embedding tables, expert banks, model weights, and candidate populations can be much larger than the active state required for one query. The architectural question is consequently not “can storage replace compute?” but “which bounded operations become cheaper, safer, or more scalable when their data and execution are colocated?” The distinction is decisive. Storage media provide persistence and capacity; computational storage additionally provides a programmable processing resource coupled to storage, as standardized by SNIA and, more recently, by the NVM Express Computational Programs command set. A host-side process that memory-maps an ordinary file exercises a valuable external-memory software design, but it does not demonstrate in-device execution.

This paper calls the proposed abstraction a **storage-resident graph**. The graph is broader than a conventional adjacency structure. Nodes may identify documents, symbols, vector shards, operators, model blocks, experts, or candidate variants. Edges may encode containment, import, traversal order, routing eligibility, lineage, or dependency. Payloads remain in a persistent, manifest-addressed substrate. A query or evaluation request activates only a bounded subgraph. A placement policy selects operations that can execute close to the payload; a host coordinator retains global scheduling, exact provenance, safety gates, and expensive or unsupported computation. “Near-data fitness” denotes both (i) the scalar or vector-valued assessment of candidates near their resident state and (ii) the fitness of assigning a workload stage to that placement.

The motivating workloads are retrieval filtering, graph traversal, approximate nearest-neighbor (ANN) search, bounded reranking, sparse row selection, expert pruning, and embarrassingly parallel candidate scoring. These workloads often have high data-reduction ratios: many bytes are inspected to return a small set of identifiers, scores, or aggregates. Prior systems validate different parts of this design space. FlashGraph keeps vertex state in memory while placing edge lists on SSD and overlaps I/O with computation. DiskANN and SPANN organize billion-scale ANN search around small memory-resident routing structures plus SSD-resident data. HolisticGNN and SmartANNS use FPGA-equipped computational SSDs for graph/GNN or ANN work and explicitly retain host-device cooperation. BaM instead enables GPU-initiated on-demand access to NVMe, illustrating that “moving control toward data” need not imply running general computation inside a drive. LLM in a Flash treats flash as a capacity tier and uses selective transfer, windowing, and row-column bundling while host processors still execute the model. These are adjacent architectures, not interchangeable evidence.

USA Nexus Super Intelligence (XSI) has accumulated a software proof-of-concept spanning packed graph storage, selective loading, repository graph memory, a deterministic transport contract, and simulation. Earlier project summaries promoted this work as a research baseline while declining production or disk-resident-language-model claims. The present reconstruction goes further in two ways. First, it derives a formal placement and cost model with matched controls. Second, it re-executes the current implementation and reports both positive and negative results, including a current failure of the CPU speedup gate. This prevents historical prose or a favorable byte ratio from becoming a substitute for live evidence.

The paper makes four bounded contributions:

1. a precise architecture for storage-resident graphs with host-governed, near-data candidate evaluation;
2. a cost-and-fitness model that states when near-data placement can break even and which measurements are required to establish it;
3. an exact, reproducible record of the current USA Nexus Super Intelligence (XSI) software implementation and constructed benchmarks; and
4. a falsifiable protocol for real devices, external datasets, matched controls, failure recovery, energy, quality, and scaling.

The paper does **not** claim a novel hardware device, a deployed computational-storage service, a full language model executing on an SSD controller, or superiority to GPU-backed inference.

## 2. Related Work

### 2.1 Computational storage and standardized offload

SNIA [1] defines computational storage as architectures coupling computation and storage to offload host processing or reduce data movement. Its Architecture and Programming Model distinguishes computational storage devices, processors, arrays, functions, and associated memory. This vocabulary matters: “storage resident” describes placement of data, whereas “computational storage” additionally requires an execution resource associated with that storage. NVM Express [2] specifies a vendor-neutral Computational Programs command set for discovering, loading, activating, and executing programs against memory namespaces. These standards establish interfaces and terminology; they do not establish that a particular workload is beneficial on a particular device.

USA Nexus Super Intelligence (XSI) currently implements neither the SNIA API nor the NVMe Computational Programs command set. Its physical-device surface is an RP2040/TinyUSB mass-storage transport experiment with deterministic sector-triggered payloads. Its richer graph and retrieval computations execute as host-side Python over temporary or memory-mapped files. The standards therefore serve as a formal architectural boundary rather than evidence already satisfied.

### 2.2 External-memory graph processing

FlashGraph [3] demonstrated a semi-external graph engine in which vertex state remains in memory and edge lists reside on an SSD array. Fine-grained I/O, request merging, and overlap exploit SSD parallelism without pretending the medium is DRAM. Subsequent work [4] showed that graph partitioning strategies designed for slow disks may be inappropriate for emerging storage with improved random access, and ChunkGraph continued this line with graph-specific chunk representations for NVMe devices. These systems suggest that graph layout, access granularity, concurrency, and the division between resident and streamed state are coequal with the graph algorithm.

HolisticGNN [5] moves further toward near-storage execution. It combines GraphStore, a graph-centric storage representation; GraphRunner, a dataflow-graph execution model; and XBuilder, an FPGA acceleration layer on a computational SSD. Its measured results depend on fabricated/implemented FPGA logic and physical CSSD evaluation. The conceptual adjacency to storage-resident execution is strong, but USA Nexus Super Intelligence (XSI) does not inherit those results: it has no comparable FPGA implementation, GNN workload, dataset scale, or device measurement.

### 2.3 SSD-resident vector search and retrieval

DiskANN [6] uses a graph-based ANN index to serve billion-point datasets from a single workstation with SSD-backed data and a bounded DRAM budget. SPANN [7] instead keeps centroids in memory and stores large posting lists on disk, using query-aware pruning to reduce disk accesses. SmartANNS [8] extends the cooperative pattern to commercial SmartSSDs: host CPUs perform global shard selection, devices search local indices, and the host merges results. Its central lesson for the present theory is structural. Global coordination and small routing state need not be forced onto capacity-constrained device processors; high-volume local filtering can be placed near the resident shards.

The USA Nexus Super Intelligence (XSI) repository graph memory is much smaller and simpler. It hashes source text into fixed-width embeddings, stores nodes and edges, memory-maps the embedding matrix, blends vector, lexical, and graph scores, and uses a ten-query repository-authored evaluation suite. It is best understood as an executable interface fixture for testing layout and orchestration. It is not comparable in scale, recall methodology, or index sophistication to DiskANN, SPANN, or SmartANNS.

### 2.4 Flash-assisted model execution and low-bit CPU kernels

LLM in a Flash [10] addresses models exceeding DRAM capacity by keeping parameters in flash and loading selected parts into memory. Windowing reuses recently activated neurons; row-column bundling enlarges read chunks; a hardware-informed cost model drives design. Crucially, this is selective weight movement to a host execution environment, not evidence that commodity flash controllers perform transformer inference.

ReLU Strikes Back [11] shows that activation sparsity and reuse can reduce inference computation and transfer in suitably trained models. T-MAC [12] shows that low-bit CPU performance requires a kernel and data layout designed for mixed-precision execution; merely storing weights as INT8 does not guarantee speed. This directly explains an important USA Nexus Super Intelligence (XSI) result: prequantized INT8 halves bytes read in its tiny packed fixture but is slower than the NumPy FP32 path on the current machine. Capacity, movement, and compute efficiency are distinct objectives.

### 2.5 Accelerator-directed storage access

BaM [9] enables GPU threads to initiate fine-grained storage access without CPU initiation, improving selected data-analytics workloads. It offers a useful alternative decomposition: retain powerful accelerator computation, reduce orchestration overhead, and expose on-demand NVMe access. For storage-resident graphs, this implies at least three possible placements—host CPU plus SSD, accelerator-directed SSD access, and true near-storage compute—each requiring separate controls and evidence.

## 3. Architecture

### 3.1 Objects and execution boundary

Let a persistent directed multigraph be \(G=(V,E,P,M)\), where \(V\) is a set of addressable nodes, \(E\) is a typed edge set, \(P(v)\) is the payload or payload reference of node \(v\), and \(M\) is an immutable manifest containing shapes, encodings, offsets, hashes, lineage, and device placement. A request \(q\) produces an activation frontier \(A_q \subseteq V\), an ordered set of operations \(O_q\), and an output budget \(k\). Operations may include neighborhood expansion, vector scoring, lexical filtering, top-\(k\) selection, aggregation, sparse row fetch, bounded operator application, or candidate fitness evaluation.

The proposed runtime has four planes:

1. **Persistent plane.** Graph structure, embeddings, operator blocks, expert payloads, candidate artifacts, and immutable manifests.
2. **Local execution plane.** Operations supported by the selected storage-adjacent resource. On ordinary systems this may be host CPU code over `mmap`; on a computational SSD it may be an FPGA or device processor; on an accelerator-directed design it may be GPU-issued I/O.
3. **Coordination plane.** Global query planning, shard selection, budget assignment, result merging, retries, and timeout handling.
4. **Evidence plane.** Content hashes, request and device identifiers, operation versions, candidate lineage, bytes read and returned, latency components, energy samples, failures, and exact promotion gates.

The coordinator must not discard the lossless manifest in favor of a compressed routing signature. Local approximate scores may nominate candidates, but authoritative identity and lineage remain explicit. This prevents a storage optimization from silently becoming an evidence-integrity regression.

### 3.2 Near-data fitness

For a candidate \(c\), query \(q\), and shard \(s\), define the local evaluation vector

\[
\mathbf{f}(c,q,s) = [f_{task}, f_{retrieval}, f_{structure}, f_{safety}, f_{cost}, f_{novelty}],
\]

where components are declared before evaluation. A scalar score may be formed as \(F=\mathbf{w}^{\top}\mathbf{f}\), but the vector and component evidence must be retained. Safety, provenance, and hard constraints should be gates rather than compensable terms. Local devices may compute cheap or high-volume components and return \((id,\mathbf{f},\mathrm{proof})\); the host performs global normalization, constraint checks, and final selection. This structure fits retrieval reranking and evolutionary candidate evaluation without requiring a device to host the entire model or decision process.

### 3.3 Failure and consistency semantics

Storage-resident evaluation introduces partial failure: a device may time out after reading candidate state, return an old program version, or fail after generating only some shard scores. Each request therefore requires a unique identifier, manifest hash, program hash, shard epoch, deterministic seed where applicable, completion bitmap, and idempotent retry semantics. Results from different epochs must not be merged. A host fallback must be measured as a control rather than assumed free. If local state is mutable, updates require copy-on-write or versioned publication so readers observe one complete graph epoch.

## 4. Formal Cost and Placement Model

### 4.1 Baseline and near-data costs

For request \(q\), let \(B_S\) be bytes read from persistent media, \(B_H\) bytes crossing the storage-host boundary, \(B_A\) bytes crossing a host-accelerator boundary, and \(B_R\) result bytes. Let bandwidths be \(\beta_S,\beta_H,\beta_A\), with corresponding fixed and queueing latencies \(L_S,L_H,L_A\). Let host and local operation counts be \(C_H,C_N\), with effective throughputs \(\pi_H,\pi_N\). Let \(T_{coord}\) include dispatch, serialization, merge, and synchronization; \(T_{cache}\) include cache misses and eviction; and \(T_{fail}\) be expected retry/fallback cost.

A conventional host placement has approximate latency

\[
T_H = L_S + \frac{B_S}{\beta_S} + L_H + \frac{B_H}{\beta_H}
      + \frac{C_H}{\pi_H} + T_{cache,H}.
\]

A near-data placement has

\[
T_N = L_S + \frac{B'_S}{\beta'_S} + \frac{C_N}{\pi_N}
      + T_{coord} + L_H + \frac{B_R}{\beta_H}
      + T_{cache,N} + T_{fail}.
\]

The placement breaks even on latency when

\[
\left(\frac{B_H-B_R}{\beta_H}\right)
 + \left(\frac{B_S}{\beta_S}-\frac{B'_S}{\beta'_S}\right)
 + \frac{C_H}{\pi_H}
>
\frac{C_N}{\pi_N}+T_{coord}+T_{fail}
+\Delta L+\Delta T_{cache}.
\]

This makes two frequent errors visible. First, reducing stored or streamed bytes is insufficient if local computation, queueing, or coordination grows more. Second, a synthetic byte counter cannot estimate \(\beta\), \(L\), queueing, thermal throttling, or energy. Those require calibrated physical measurement.

### 4.2 Quality- and energy-aware placement fitness

Let \(Q_p\) be task quality under placement \(p\), \(E_p\) energy per request, \(D_p\) durable storage footprint, \(R_p\) peak resident memory, and \(X_p\) failure/recovery burden. For thresholds \(Q_{min}\), \(T_{max}\), and \(X_{max}\), define placement utility

\[
U(p)=w_T\frac{T_H-T_p}{T_H}
    +w_E\frac{E_H-E_p}{E_H}
    +w_R\frac{R_H-R_p}{R_H}
    +w_D\frac{D_H-D_p}{D_H}
    -w_X X_p,
\]

subject to \(Q_p \ge Q_{min}\), \(T_p \le T_{max}\), provenance completeness \(=1\), and \(X_p \le X_{max}\). A workload is **near-data fit** only if it satisfies the constraints and \(U(p)>0\) on a predeclared hardware and concurrency envelope. Weights must be declared by deployment objective; they cannot be selected after observing results.

For distributed candidate evaluation, include a reduction ratio

\[
\rho_q = \frac{B_R}{B_H},
\]

and an active fraction \(a_q=|A_q|/|V|\). The most promising workloads have small \(\rho_q\), small or predictable \(a_q\), bounded local operations, high shard independence, and reusable resident state. Dense autoregressive decoding with large, repeatedly changing activation state may fail these conditions even when weights reside on disk.

### 4.3 Multi-device scaling

For \(m\) devices, ideal service time is not \(T_N/m\). Let shard work be \(W_i\), effective device rates \(r_i\), imbalance \(I=\max_i(W_i/r_i) / [\sum_i W_i / \sum_i r_i]\), and merge time \(T_m(k,m)\). Then

\[
T_{N,m} \ge \max_i(W_i/r_i) + T_{dispatch}(m) + T_m(k,m).
\]

Scaling efficiency is

\[
\eta_m = \frac{T_{N,1}}{mT_{N,m}}.
\]

SmartANNS shows why global shard pruning and dynamic scheduling are needed to approach useful scaling. USA Nexus Super Intelligence (XSI)’s current multi-drive code instead computes deterministic latency from declared device profiles. It has not measured \(\eta_m\) on physical devices.

## 5. Exact USA Nexus Super Intelligence (XSI) Implementation Record

### 5.1 Repository state and provenance

### 5.2 Legacy block graph and packed artifacts

The block-graph storage prototype represents each matrix in a fixed \(512\times512\) FP16 payload followed by an eight-byte next-block pointer. This intentionally simple format zero-pads smaller matrices. The packed-graph module adds a manifest with exact shapes and offsets, unpadded FP16 or per-block-scale INT8 payloads, and a `DiskBackedPackedGraph` reader backed by `mmap`. The storage-substrate benchmark constructs three seeded matrices of shapes \(256\times128\), \(128\times64\), and \(64\times10\), then compares the fixed-size and packed paths with the same input and ReLU placement.

The re-executed fixture produced a 1,572,888-byte legacy artifact and an 83,642-byte packed artifact. Reported bytes read were 1,572,888 and 83,200, respectively: 94.68% artifact reduction and 94.71% read reduction, with `max_abs_diff` printed as 0.000000 across three blocks. This result is exact for the constructed comparison. It is dominated by removal of pathological zero padding and must not be generalized to GGUF, production model formats, real SSD traffic, or language-model inference.

### 5.3 CPU execution and selective loading

The CPU backend module defines NumPy FP32 and dynamic INT8 backends; the packed-graph executor executes packed graphs; and the CPU inference benchmark compares FP32 over FP16 storage, dynamic INT8 over FP16 storage, and prequantized INT8 storage. It uses the same three small matrix shapes, five warmups, five timing trials, and 100 repetitions per trial, reporting the median trial latency.

On the current host, FP32 latency was 0.0854 ms, dynamic INT8 0.2430 ms, and prequantized INT8 0.1284 ms. Prequantized INT8 was 1.8930x faster than dynamic INT8 but only 0.6654x as fast as FP32. It read 41,600 bytes versus 83,200 for FP32, with maximum absolute difference 0.002579. Thus the storage encoding reduced bytes while failing the storage-latency acceptance criterion that prequantized INT8 equal or exceed FP32 speed. This negative result is consistent with T-MAC’s broader finding that low-bit speed depends on specialized kernels and layouts rather than quantized storage alone.

The sparse row-chunk executor selects active row chunks and maintains a small `SparseChunkCache`. Its benchmark is deliberately structured: the first \(256\times128\) matrix contains an identity submatrix; the streamed \(128\times512\) block is larger; 32 synthetic inputs activate four positions in a repeating pattern; chunk size is eight rows and cache capacity eight chunks. The matched dense and sparse paths use the same INT8 artifact, backend, input sequence, and outputs. The run reported 98,304 dense versus 37,376 sparse bytes per token, a 61.98% reduction; 0.2110 versus 0.1808 ms average latency; 28 cache hits, 36 misses, 68 chunks loaded; and maximum absolute difference 0.000806. This validates implementation semantics under a favorable constructed sparsity pattern. It does not establish natural activation sparsity or flash performance.

### 5.4 Repository graph memory

The repository-graph memory module ingests Python files into file and symbol nodes, adds containment and local-import edges, hashes text into fixed-width embeddings, and writes graph metadata plus FP32 or INT8 embeddings. The query path blends normalized vector similarity, lexical coverage, and graph-aware reranking. `DiskBackedRepoGraphMemory` opens the serialized embedding array using NumPy `mmap_mode="r"`. This is disk-backed addressability through the operating system page cache, not guaranteed physical I/O per query and not device-side compute.

The ten-query evaluation fixture declares ten queries, each written to name one expected implementation path. The repository-graph memory benchmark ingests only the storage-graph prototype directory and excludes names containing `benchmark`, `test_`, `README`, or `__pycache__`. The 26 August run created 143 nodes and 306 edges. FP32 mapped bytes were 146,432; average query latency was 0.7315 ms; all ten expected files appeared first and within the top three. The compression comparison reduced mapped bytes from 146,432 to 36,608 (75.00%) while preserving 10/10 top-1 and top-3 outcomes; observed average query latency increased from 0.6943 to 0.7375 ms.

These perfect rates are a diagnostic of a tiny, self-describing code corpus. Query wording directly overlaps filenames and implementation vocabulary. There are no distractor repositories, paraphrase strata, independently written questions, graded relevance judgments, or held-out query authors. No external retrieval conclusion follows.

### 5.5 Integrated retrieval and reranking

The integrated retrieval-and-reranking runtime combines repository graph retrieval, a small packed INT8 reranker graph, and sparse execution. The reranker is deterministic and hand-authored rather than learned. Final ordering remains retrieval-dominant. The integrated runtime benchmark uses the same ten evaluation cases and reports retrieval, inference, total latency, bytes read, mapped bytes, Python heap, and top-\(k\) outcomes.

The current run reported 1.9690 ms average retrieval latency, 1.1253 ms average inference latency, 3.1097 ms average total latency, approximately 62 end-to-end queries per second including runtime construction/ingestion, 662 packed-artifact bytes read per query, 146,913 mapped bytes, 58.33 KiB peak traced Python heap, and 10/10 top-1 and top-3 outcomes. With INT8 repository embeddings, mapped bytes fell from 146,913 to 37,089 (74.75%); average total latency rose from 3.1355 to 3.3416 ms; traced peak heap was essentially unchanged (58.44 versus 58.60 KiB); and the ten outcomes remained unchanged.

This runtime retrieves and reranks source locations. It does not generate answers, execute an LLM, evaluate answer faithfulness, or measure a production repository workload.

### 5.6 MoE and candidate-evaluation adjacencies

The expert-pruning prototype provides a disk-backed toy expert-bank format, routed expert execution, and norm-based expert pruning. The benchmark reduced a 2,025-byte four-expert artifact to a 1,122-byte two-expert artifact (44.59%), reduced bytes read from 704 to 384 (45.45%), and changed the output by L2 distance 0.305674. No task-quality measure interprets that shift, and the branch is not integrated with a real MoE model.

The device-latency simulator models deterministic device-class latency and offers shard-local candidate evaluation and ANN aggregation. The device-profile specification declares simulated parameters for RP2040, consumer NVMe, SmartSSD, and DPU-backed storage. These are scenario inputs, not calibrated device measurements. Their principal value is interface testing and preregistering which quantities a physical campaign must replace.

### 5.7 Storage-Speed Acceptance Decision

The system-acceptance evaluator requires at least 50% storage read reduction, prequantized INT8 speedup of at least 1.0x over FP32, at least 25% sparse byte reduction, top-3 hit rate at least 0.5, integrated latency at most 10 ms, at least 50% mapped-byte reduction, and no top-3 loss under compression. On 26 August 2026, every check except `cpu_baseline_ok` passed. The evaluator returned an overall recommendation to defer and iterate without production promotion.

An earlier March promotion memo recorded an approximately 1.19x prequantized-INT8 speedup and 75% top-3 rates. The live re-execution is the controlling evidence for this manuscript. The discrepancy demonstrates why timing claims require environment capture, repeated runs, immutable artifacts, and confidence intervals. The current harness records none of CPU model, operating-system build, NumPy/BLAS implementation, power state, or background load in its output.

## 6. Matched Controls

A publishable near-data comparison must change placement while holding semantics constant. The following controls are required.

### 6.1 Storage layout control

Compare (A) a conventional production-relevant format, (B) the same payloads in the proposed manifest format without local execution, and (C) the proposed format with near-data execution. Match precision, alignment, compression, checksum, cache state, and output semantics. The existing fixed \(512\times512\) zero-padded format is useful as a regression fixture but is not an adequate sole baseline.

### 6.2 Execution placement control

Run identical compiled operations and candidate sets under: host CPU with data already warm in DRAM; host CPU with controlled cold SSD reads; host CPU over `mmap`; host CPU with explicit asynchronous I/O; accelerator-directed storage where available; and computational-storage execution. Report both steady-state and cold-start distributions. Device-local and host code must use matched numeric precision and top-\(k\) semantics.

### 6.3 Retrieval quality control

Freeze an external corpus, independently authored query set, graded relevance judgments, and train/development/test partitions. Compare a BM25 or lexical baseline, dense in-memory ANN, SSD-resident ANN without local compute, the proposed hybrid graph score, and any near-data filter. Report recall@\(k\), MRR or nDCG as appropriate, tail latency, bytes moved, and failure rate. Perfect accuracy on repository-authored queries is not an acceptance metric.

### 6.4 Candidate-fitness control

For near-data candidate evaluation, freeze candidates before placement and evaluate the same candidate bytes, seeds, evaluator versions, and scalar/vector fitness definitions on host and device. Check score parity, ranking agreement (Kendall’s τ or Spearman correlation), promotion decisions, timeout bias, and missing-result handling. Include a sham-offload control that performs serialization and dispatch but computes on the host, isolating coordination overhead.

### 6.5 Energy and reliability control

Measure wall-plug or rail-level energy over a stabilized interval, subtract declared idle baselines, and report joules/query as well as average power. Inject device reset, queue timeout, corrupted payload, stale manifest, and partial-shard failure. Verify idempotent retry, exact epoch checks, and host fallback. A system that reduces average latency but silently drops hard candidates is not fitter.

## 7. Hardware-versus-Emulator Boundary

USA Nexus Super Intelligence (XSI)’s sector-100 payload specification defines a deterministic JSON response at sector 100 for a \(4\rightarrow3\rightarrow2\) toy graph. Firmware, the file-backed emulator, host reader, and tests share this payload. The hardware-capture utility can record a device identifier, observed and expected payloads, mismatches, and optional Windows disk metadata. The repository contains a hardware-evidence runbook but no committed evidence directory or report establishing a physical RP2040 observation in the current source scan.

Accordingly, the following are supported: deterministic payload generation; emulator and host-reader semantics; software block-graph/digits-path tests; and the existence of firmware build tooling. The following are not evaluated in this study or unproven: physical trigger-sector observation for the current exact revision; real RP2040 latency, throughput, or energy; execution of the trained digits model on the RP2040; physical NVMe/SmartSSD results; storage-controller graph traversal; multi-device scaling; and any full-model language inference.

The emulator is valuable because it tests protocol shape, parsing, mismatch reporting, and deterministic replay without privileged FUSE or physical devices. It cannot supply device bandwidth, controller resource limits, DMA behavior, thermal effects, firmware contention, flash translation behavior, PCIe queueing, or energy. Those are not “implementation details”; they determine the break-even inequality in Section 4.

## 8. Results and Interpretation

The software results support three narrow statements. First, a manifest-driven exact-shape format avoids severe waste relative to USA Nexus Super Intelligence (XSI)’s legacy padded fixture while retaining numerical parity. Second, structured activation and row-chunk reuse can reduce bytes in the constructed selective-loading fixture. Third, INT8 embedding storage reduces mapped file size in the tiny repository-memory fixture without changing its ten expected outcomes.

The same results reject two broader inferences. Reduced bytes did not guarantee faster compute: the current prequantized INT8 path was slower than FP32, and INT8 repository-memory queries were slightly slower in the observed run. Moreover, `mmap` metrics describe virtual addressable file size and program-requested slices; without page-fault and block-I/O instrumentation they do not prove physical bytes read from storage. The current promotion decision is therefore to defer and iterate.

The theory of near-data fitness remains plausible because adjacent physical systems show that graph, GNN, and ANN workloads can benefit from storage-aware layout and near-data hardware. But those works establish workload- and platform-specific results. They do not validate USA Nexus Super Intelligence (XSI)’s implementation, and USA Nexus Super Intelligence (XSI)’s constructed fixtures do not reproduce their scales or controls.

## 9. Limitations and Threats to Validity

**Construct validity.** “Bytes read” is derived from payload sizes selected by software, not measured storage-bus traffic. `mapped_bytes` is file-backed mapping size, not resident set size or physical I/O. Python heap tracing omits native allocations and operating-system cache. Timing of sub-millisecond NumPy operations is sensitive to library and host state.

**Internal validity.** The storage fixture compares against an intentionally wasteful zero-padded format. Sparse inputs are constructed to activate a small repeating set. Retrieval queries explicitly contain implementation vocabulary. The hand-authored reranker and corpus are developed together. These choices are acceptable for interface tests but inflate apparent readiness.

**External validity.** There is no public external corpus result, billion-scale index, transformer generation path, production graph workload, physical computational SSD, or multi-user concurrency test. Results cannot be extrapolated to SSD controllers, SmartSSDs, LLM decoding, or general repository search.

**Statistical validity.** Most size and correctness metrics are deterministic, but latency results are single reported executions without confidence intervals or environment manifests. Ten retrieval queries cannot estimate robust quality. No hypothesis test, effect interval, or power analysis is present.

**Implementation drift.** Historical documentation reports results that differ from current execution. Some canonical overview text also predates subsequent evaluation modules. Exact commit, environment, and output artifacts must accompany any future claim.

**Operational validity.** Device programming, security isolation, signed programs, resource accounting, data protection, wear, firmware upgrades, and multi-tenant scheduling are not implemented. The current graph memory has no transactional update protocol. The evidence plane described in Section 3 is a design requirement, not a completed subsystem.

## 10. Falsifiability and Hardware Evaluation Specification

### 10.1 Preregistered hypotheses

- **H1 (movement):** for a frozen retrieval workload, near-data filtering reduces host-boundary bytes per query by at least 50% relative to matched SSD-resident host search, with recall@10 loss no greater than one percentage point.
- **H2 (latency):** at queue depths 1, 8, and 32, median and p95 end-to-end latency improve by at least 15% at one or more declared dataset scales, after including dispatch and merge; no claim is made if confidence intervals cross zero.
- **H3 (energy):** joules/query improve by at least 10% under the same quality constraint and stabilized measurement procedure.
- **H4 (candidate fitness):** device and host evaluation yield score error within a predeclared numeric tolerance and Kendall’s τ at least 0.99, with identical hard-gate decisions.
- **H5 (scaling):** four-device efficiency \(\eta_4\ge0.6\) under a balanced shard assignment; imbalance and merge overhead are reported separately.
- **H6 (recovery):** every injected timeout, reset, stale epoch, or corrupt result is detected; no partial result is promoted as complete; fallback produces an auditable terminal outcome.

Any failed hypothesis remains a reported result. H1 does not rescue H2 or H3.

### 10.2 Workloads and datasets

Use at least one public ANN corpus with published ground truth (for example SIFT1M/Deep1B at a feasible staged scale), one externally authored code-retrieval dataset with graded judgments, and one candidate-evaluation workload whose complete candidate bank can be frozen. Scale in advance across at least three footprints that cross DRAM capacity. Do not tune on the test queries.

### 10.3 Systems

Evaluate: (A) all-in-DRAM host baseline; (B) production-relevant SSD-resident host baseline such as DiskANN/SPANN or an equivalent declared implementation; (C) USA Nexus Super Intelligence (XSI) host `mmap`; (D) sham offload; and (E) physical near-data device. If E is unavailable, publish A–D as a software study and mark hardware hypotheses not evaluated in this study. Do not substitute RP2040 transport evidence for SmartSSD execution.

### 10.4 Measurement

Record device models and firmware, CPU, memory, OS, filesystem, Python, NumPy/BLAS, compiler, power governor, temperatures, queue depth, dataset hashes, program hashes, and commit. Separate ingest/build from query service. Run cold and warm regimes, randomize system order, include at least five independent process repetitions, and report median, p95, confidence intervals, bytes at relevant interfaces, page faults, block I/O, CPU utilization, device utilization, energy, and quality. Preserve raw per-query data.

### 10.5 Decision rule

The architecture advances from software baseline to hardware research baseline only if H1, H4, and H6 pass and at least one of H2 or H3 passes on a declared workload. Production promotion additionally requires external replication, security review, sustained-load testing, operational update/rollback, and evidence that the system is preferable to a simpler host solution for the target deployment. A favorable toy fixture, estimator, firmware build, or protocol replay cannot satisfy these gates.

## 11. Ethics and Impact

Near-data processing can reduce host resource demand and potentially energy, but it can also make data access and scoring less observable. Device-local filters may encode bias, omit candidates, or conceal failures before host governance sees the full population. The architecture therefore retains explicit candidate identifiers, component scores, provenance, and completion state. Sensitive graph payloads should be minimized, encrypted where supported, and governed by the same access and deletion rules as their source data. Programmable storage expands the attack surface: loaded programs, DMA, device memory, and firmware update paths require authentication and isolation. Efficiency claims should include embodied and operational costs rather than assuming that moving work to another component makes it free.

## Availability

This manuscript (`manuscript.md`), its typeset PDF (`paper.pdf`), BibTeX citation record (`citation.bib`), and the cohort scope-and-boundary summary ledger (`results/RESULTS.md` and JSON index) are openly archived under the Apache-2.0 License in the USAXSI Public Research repository (https://github.com/mattmre/USAXSI-Public-Research/tree/main/releases/2026-08-26_dense-retrieval-and-evidence-substrates) and on the canonical USA Nexus Super Intelligence research portal (https://usaxsi.com/research/papers/storage-resident-graphs/). Internal exploratory runner scripts and historical intermediate working snapshots not required to inspect the reported specifications and summary metrics are omitted from this public archive.

## 13. Conclusion

Storage-resident graphs are a credible systems direction when they are treated as a placement problem, not a slogan. Persistent graph state, embeddings, experts, or candidate populations can remain near storage; local operations can prune or score them; and a host can coordinate, verify, and merge compact results. The relevant criterion is net fitness: avoided movement and resident memory must exceed local compute, I/O, coordination, failure, quality, and operational costs.

USA Nexus Super Intelligence (XSI) currently supplies a useful software baseline for that investigation. It demonstrates packed and memory-mapped artifacts, selective row loading, graph-aware repository retrieval, deterministic transport semantics, and explicit promotion checks. It does not demonstrate physical near-data execution or disk-resident language generation. The latest live run strengthens the honesty of that boundary: substantial byte reductions coexist with a failed CPU speedup check, and the aggregate decision is to defer and iterate. Establishing near-data hardware efficacy therefore requires physical, matched, quality-constrained, and energy-instrumented evaluation.

## Publication Status

This manuscript is a **public research preprint** prepared by USA Nexus Super Intelligence (XSI). It has not been peer reviewed, accepted, or indexed by arXiv, Google Scholar, Crossref, or a scholarly venue. Repository implementation and re-executed software fixtures support only the bounded claims stated above. Author identity, affiliation, conflict-of-interest statement, funding statement, license, persistent identifier, and final venue formatting must be supplied before formal submission.

## References

1. Storage Networking Industry Association. “Computational Storage Architecture and Programming Model,” Version 1.2, 21 April 2026. https://www.snia.org/csarch
2. NVM Express, Inc. “NVM Express Computational Programs Command Set Specification,” Revision 1.3, ratified 31 July 2026. https://nvmexpress.org/specification/computational-programs-command-set/
3. D. Zheng, D. Mhembere, R. Burns, J. Vogelstein, C. E. Priebe, and A. S. Szalay. “FlashGraph: Processing Billion-Node Graphs on an Array of Commodity SSDs.” *13th USENIX Conference on File and Storage Technologies (FAST ’15)*, 2015. https://www.usenix.org/conference/fast15/technical-sessions/presentation/zheng
4. N. Elyasi, C. Choi, and A. Sivasubramaniam. “Large-Scale Graph Processing on Emerging Storage Devices.” *17th USENIX Conference on File and Storage Technologies (FAST ’19)*, pp. 309–316, 2019. https://www.usenix.org/conference/fast19/presentation/elyasi
5. M. Kwon, D. Gouk, S. Lee, and M. Jung. “Hardware/Software Co-Programmable Framework for Computational SSDs to Accelerate Deep Learning Service on Large-Scale Graphs.” *20th USENIX Conference on File and Storage Technologies (FAST ’22)*, pp. 147–163, 2022. https://www.usenix.org/conference/fast22/presentation/kwon
6. S. J. Subramanya, F. Devvrit, H. V. Simhadri, R. Krishnawamy, and R. Kadekodi. “DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node.” *Advances in Neural Information Processing Systems 32*, 2019. https://proceedings.neurips.cc/paper_files/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html
7. Q. Chen, B. Zhao, H. Wang, M. Li, C. Liu, Z. Li, M. Yang, and J. Wang. “SPANN: Highly-efficient Billion-scale Approximate Nearest Neighbor Search.” *Advances in Neural Information Processing Systems 34*, pp. 5199–5212, 2021. arXiv:2111.08566. https://proceedings.neurips.cc/paper_files/paper/2021/hash/299dc35e747eb77177d9cea10a802da2-Abstract.html
8. B. Tian, H. Liu, Z. Duan, X. Liao, H. Jin, and Y. Zhang. “Scalable Billion-point Approximate Nearest Neighbor Search Using SmartSSDs.” *2024 USENIX Annual Technical Conference*, pp. 1135–1150, 2024. https://www.usenix.org/conference/atc24/presentation/tian
9. Z. Qureshi, V. Sharma Mailthody, I. Gelado, S. Min, A. Masood, J. Park, J. Xiong, C. J. Newburn, D. Vainbrand, I-H. Chung, M. Garland, W. J. Dally, and W-M. W. Hwu. “GPU-Initiated On-Demand High-Throughput Storage Access in the BaM System Architecture.” *ASPLOS ’23*, pp. 325–339, 2023. doi:10.1145/3575693.3575748; arXiv:2203.04910.
10. K. Alizadeh, I. Mirzadeh, D. Belenko, K. Khatamifard, M. Cho, C. C. Del Mundo, M. Rastegari, and M. Farajtabar. “LLM in a Flash: Efficient Large Language Model Inference with Limited Memory.” arXiv:2312.11514, 2023. https://arxiv.org/abs/2312.11514
11. I. Mirzadeh, K. Alizadeh, S. Mehta, C. C. Del Mundo, O. Tuzel, G. Samei, M. Rastegari, and M. Farajtabar. “ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models.” arXiv:2310.04564, 2023. https://arxiv.org/abs/2310.04564
12. J. Wei, S. Cao, T. Cao, L. Ma, L. Wang, Y. Zhang, and M. Yang. “T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge.” *EuroSys ’25*, 2025. doi:10.1145/3689031.3696099; arXiv:2407.00088.
