# Job Requirements — AI Inference Engineer

**Role level:** 35 (production-serving specialist — AI Infrastructure family)
**Track:** `ai-infra-inference-engineer-learning`
**Research window:** 2026-09-08 → 2026-12-07 (last 90 days)
**Today:** 2026-12-07
**Live postings sampled this cycle:** 44 (completed)

This file documents the requirements catalog used to seed the AI Inference Engineer curriculum. Raw normalised data lives in [`.aicg/job-requirements.json`](.aicg/job-requirements.json); the planned curriculum lives in [`.aicg/curriculum-plan.json`](.aicg/curriculum-plan.json); the (empty) proposed delta for this cycle lives in [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json).

## Status — first live-posting cycle completed; curriculum unchanged

The 2026-11 bootstrap cycle authored this scaffold with zero posting evidence because `WebSearch` and `WebFetch` were permission-gated in that session. The 2026-12 cycle sampled **44 in-window postings** against the fragmented title set — `AI Inference Engineer` / `Inference Engineer` / `ML Inference Engineer` / `LLM Serving Engineer` / `Model Serving Engineer` / `Inference Optimization Engineer` / `AI Inference Platform Engineer` / `Software Engineer, Inference` / `Member of Technical Staff, Inference` — and recomputed every `requirement_themes[]` frequency against the realised sample.

Headline findings:

- **Every strong-signal theme is already covered by an existing module.** The four themes that crossed the ≥0.30 strong-signal threshold against the realised sample of 44 postings — operational fluency with named inference engines (0.50), distributed inference topologies including disaggregated prefill-decode (0.30), GPU fleet autoscaling on Kubernetes (0.32), and TTFT/TPOT/SLO/cost observability (0.36) — map to [`mod-102-inference-engine-internals`](lessons/mod-102-inference-engine-internals), [`mod-107-distributed-inference-topologies`](lessons/mod-107-distributed-inference-topologies), [`mod-109-autoscaling-fleet-and-resilience`](lessons/mod-109-autoscaling-fleet-and-resilience), and [`mod-110-observability-slo-and-cost`](lessons/mod-110-observability-slo-and-cost) respectively.
- **No net-new theme emerged.** Every requirement the sample surfaced is taught by one of the fourteen existing modules — including the tighter sub-themes (multi-LoRA serving, prefix / radix / cache-aware routing, FP4/FP6 quantization on Blackwell, cross-provider router, shadow-mode-then-canary rollouts, agent-driven inference configuration, diffusion / voice serving, Rust-based inference servers).
- **Peer boundaries held up under evidence.** Seven of the 44 postings cross-listed to the `ai-infra-performance` peer (level 35, same family) — NVIDIA AIConfigurator-for-Dynamo, NVIDIA Agent-Driven Inference Optimization, NVIDIA Senior SWE AI Inference Performance, Anthropic Performance Engineer (Inference Engine), Perplexity MoTS AI Inference Engineer, Baseten SWE Inference Performance, Nebius Staff ML Engineer Inference & Performance. The ownership rule routes them in-sample because their primary deliverable per the posting text is a running inference system, but the deep CUDA / CUTLASS / CuTe DSL / kernel-authoring responsibility is owned by the performance peer.

**Delta this cycle:** [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json) proposes ZERO modules, ZERO exercises, and ZERO projects. The research artefact for this cycle is the realised frequency table below and the posting evidence in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `postings[]`. Per the continuity-bias directive, the curriculum structure is unchanged.

## Grounding references

- **Open-source inference engines (operational depth)** — [vLLM](https://docs.vllm.ai/), [SGLang](https://docs.sglang.ai/), [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/), [NVIDIA Dynamo](https://developer.nvidia.com/dynamo), [NVIDIA Triton Inference Server](https://docs.nvidia.com/deeplearning/triton-inference-server/), [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) + [Ray LLM](https://docs.ray.io/en/latest/serve/llm/index.html), [llama.cpp](https://github.com/ggml-org/llama.cpp), [MLC-LLM](https://llm.mlc.ai/), [TGI (archived maintenance mode)](https://github.com/huggingface/text-generation-inference).
- **Foundational serving papers** — [PagedAttention / vLLM (Kwon et al. 2023)](https://arxiv.org/abs/2309.06180), [SGLang / RadixAttention (Zheng et al. 2024)](https://arxiv.org/abs/2312.07104), [SARATHI / chunked prefill (Agrawal et al.)](https://arxiv.org/abs/2308.16369), [DistServe (Zhong et al. 2024)](https://arxiv.org/abs/2401.09670), [Splitwise (Patel et al. 2024)](https://arxiv.org/abs/2311.18677), [Mooncake (Qin et al. — Moonshot AI)](https://arxiv.org/abs/2407.00079), [S-LoRA (Sheng et al. 2023)](https://arxiv.org/abs/2311.03285), [Punica (Chen et al. 2023)](https://arxiv.org/abs/2310.18547), [Speculative Decoding (Leviathan et al. 2023)](https://arxiv.org/abs/2211.17192), [Medusa (Cai et al. 2024)](https://arxiv.org/abs/2401.10774), [EAGLE (Li et al. 2024)](https://arxiv.org/abs/2401.15077), [FlashAttention (Dao et al. 2022)](https://arxiv.org/abs/2205.14135), [Megatron-LM (Shoeybi et al.)](https://arxiv.org/abs/1909.08053).
- **Quantization / model-format references** — [AWQ (Lin et al.)](https://arxiv.org/abs/2306.00978), [GPTQ (Frantar et al.)](https://arxiv.org/abs/2210.17323), [SmoothQuant (Xiao et al.)](https://arxiv.org/abs/2211.10438), [FP8 Formats whitepaper (NVIDIA / Arm / Intel)](https://arxiv.org/abs/2209.05433), [safetensors](https://huggingface.co/docs/safetensors/index), [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [Hugging Face Hub](https://huggingface.co/docs/hub/index).
- **GPU runtime and Kubernetes GPU infrastructure** — [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/), [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#cuda-graphs), [torch.compile](https://pytorch.org/docs/stable/torch.compiler.html), [NCCL](https://docs.nvidia.com/deeplearning/nccl/), [NVIDIA DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/index.html), [NVIDIA GPU Operator for Kubernetes](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/), [NVIDIA MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/), [NVIDIA MPS](https://docs.nvidia.com/deploy/mps/index.html), [NVIDIA Blackwell architecture](https://resources.nvidia.com/en-us-blackwell-architecture), [NVIDIA NIM microservices](https://docs.nvidia.com/nim/), [Kubernetes Dynamic Resource Allocation](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/), [Karpenter](https://karpenter.sh/), [Knative Serving](https://knative.dev/docs/serving/).
- **Inference API and protocol references** — [OpenAI API](https://platform.openai.com/docs/api-reference) + [OpenAI structured outputs](https://platform.openai.com/docs/guides/structured-outputs) + [OpenAI production best practices](https://platform.openai.com/docs/guides/production-best-practices), [Model Context Protocol (MCP)](https://modelcontextprotocol.io/), [HTML5 Server-Sent Events](https://html.spec.whatwg.org/multipage/server-sent-events.html), [JSON Schema](https://json-schema.org/), [Outlines](https://dottxt-ai.github.io/outlines/), [XGrammar](https://xgrammar.mlc.ai/), [FastAPI](https://fastapi.tiangolo.com/), [Pydantic](https://docs.pydantic.dev/latest/), [LiteLLM](https://docs.litellm.ai/).
- **SRE / observability / load-test** — [Google SRE Book — SLOs](https://sre.google/sre-book/service-level-objectives/), [Prometheus](https://prometheus.io/docs/introduction/overview/), [Grafana](https://grafana.com/docs/grafana/latest/), [OpenTelemetry](https://opentelemetry.io/docs/), [k6](https://k6.io/docs/), [Locust](https://docs.locust.io/en/stable/).

Every `requirement_themes[]` entry below cites at least one of these references, and every entry carries posting evidence from the 2026-12 sample under `evidence_postings[]` in [`.aicg/job-requirements.json`](.aicg/job-requirements.json).

## Methodology

1. Sourced the canonical task domains for an AI Inference Engineer (level 35, AI Infrastructure family) from the public references catalogued in `.aicg/job-requirements.json → authoritative_references`.
2. Cross-referenced the sibling [`ai-infra-performance-learning`](../ai-infra-performance-learning/.aicg/job-requirements.json) 2026-10 cycle (63 in-window postings) for the overlapping market shape — the two tracks are peer specialists in the same family and the market signal overlaps substantially.
3. Fanned `WebSearch` and `WebFetch` across the fragmented title set for the 2026-09-08 → 2026-12-07 window. Kept 44 postings whose primary deliverable is a running inference / model-serving system; cross-listed (but kept in-sample) seven postings whose primary deliverable is adjacent kernel-authoring on vLLM / SGLang / TRT-LLM / Dynamo. Filtered out pure training-pipeline roles, pure RAG / agent / product-layer roles, and kernel-source-primary roles whose public snippet did not also name serving-system operation.
4. For each requirement theme, counted the subset of sampled postings whose public snippet explicitly names the theme and recorded `frequency = n_in_sample / 44`. Frequencies therefore represent an **explicit-mention lower bound**, not the implicit full requirement surface of each role — themes that are near-universally assumed (API surface, metrics export, K8s base) are correspondingly underweighted in the public-facing frequency column.
5. Applied the **ownership rule** — assign primary coverage to the lowest-level role that genuinely requires the skill; higher-level tracks link back rather than duplicate. In particular:
   - *Sideways at the SAME level* to `ai-infra-performance` (peer, level 35, same family) — GPU / CUDA / kernel-authoring / profiling / compression at kernel-authoring quality. **This is the single most important peer boundary in the catalog.** 7 of 44 sampled postings cross-list here; the ownership rule routes them by primary deliverable (serving system vs. kernel source).
   - *Sideways at the same level* to `ai-infra-security` (peer, level 35) — adversarial-defence at the inference edge, model-extraction defence, model-weight signing. This role implements the serving-side hooks; the depth stays with the security peer.
   - *Down* to `ai-infra-ml-platform` (peer, level 30, same family) — self-service ML platform, model registry, training-serving handoff.
   - *Down* to `ai-infra-sre` (peer, level 30, same family) — SRE methodology (incident response, error budgets, DR).
   - *Down* to `ai-eval-engineer` (peer, level 30, AI Engineering family) — application-layer eval release-gate.
   - *Down* to `ai-infra-mlops` (peer, level 25, same family) — MLOps automation (CI/CD, model-registry integration).
   - *Down* to `ai-infra-engineer` (level 20) — K8s / Terraform / cloud / Docker base.
   - *Down* to `ai-infra-junior-engineer` (level 10) — engineering-craft prerequisites.
   - *Up* to `ai-infra-architect` (level 40), `ai-infra-team-lead` (level 40) — cross-stack architecture and people management.
   - *Up* to `ai-infra-senior-architect` (level 45), `ai-infra-principal-engineer` / `ai-infra-principal-architect` (level 50) — organisation-scope architecture and strategy.
   - *Out of scope* to the AI Engineering family (`llm-application-developer`, `rag-engineer`, `applied-ai-engineer` at level 25) — prompt engineering, agent design, product analytics — those tracks consume this role's inference API; this role does not deliver the application.
   - *Out of scope* to legal / compliance — licensing, data residency, regulator sign-off.

## Requirement themes → curriculum ownership

The table lists each requirement theme, its 2026-12 posting frequency (as `n_in_sample / 44`), its planned owner per the level hierarchy, and the curriculum coverage path. "Freq" is the fraction of the 44 sampled postings whose public snippet explicitly names the theme.

| # | Theme | Freq | Owner role | Coverage |
|---|---|---|---|---|
| 1 | Operational fluency with named inference engines (vLLM, SGLang, TensorRT-LLM, NVIDIA Dynamo, Triton Inference Server; TGI as historical compare-point) | **0.50** | `ai-infra-inference-engineer` (this) | [`mod-102-inference-engine-internals`](lessons/mod-102-inference-engine-internals) |
| 2 | Continuous / dynamic batching + request-scheduler internals (admission control, token-level scheduling, chunked prefill, preemption, priority) | 0.16 | `ai-infra-inference-engineer` | [`mod-103-request-scheduling-and-batching`](lessons/mod-103-request-scheduling-and-batching) |
| 3 | KV-cache management as a runtime concern — PagedAttention, RadixAttention prefix caching, copy-on-write, fragmentation, tiered KV stores (LMCache / Mooncake) | 0.14 | `ai-infra-inference-engineer` | [`mod-104-kv-cache-management`](lessons/mod-104-kv-cache-management) |
| 4 | Deploying quantized models (FP8, FP4 / NVFP4 / MXFP4 on Blackwell, INT8, INT4, AWQ, GPTQ, SmoothQuant) with accuracy-regression gates and format conversion (safetensors / GGUF / TRT-engines) | 0.14 | `ai-infra-inference-engineer` | [`mod-105-quantization-and-model-ops`](lessons/mod-105-quantization-and-model-ops) |
| 5 | Multi-model / multi-tenant / multi-adapter serving — S-LoRA / Punica multi-LoRA, cost-aware router, model co-location, dynamic weight loading, cross-provider failover | 0.20 | `ai-infra-inference-engineer` | [`mod-106-multi-model-and-adapter-serving`](lessons/mod-106-multi-model-and-adapter-serving) |
| 6 | Distributed inference topologies — TP / PP / EP as deployment topologies, disaggregated prefill-decode (DistServe / Splitwise / Dynamo), KV router, cross-node KV transfer | **0.30** | `ai-infra-inference-engineer` | [`mod-107-distributed-inference-topologies`](lessons/mod-107-distributed-inference-topologies) |
| 7 | Speculative-decoding deployment — draft-target, Medusa, EAGLE — acceptance-rate monitoring, draft-model lifecycle, when speculative hurts | 0.09 | `ai-infra-inference-engineer` | [`mod-108-speculative-decoding-ops`](lessons/mod-108-speculative-decoding-ops) |
| 8 | GPU fleet autoscaling and resilience — K8s HPA on custom inference metrics, Karpenter / Cluster Autoscaler, DRA / MIG / MPS GPU sharing, warm pools, spot resilience, scale-to-zero | **0.32** | `ai-infra-inference-engineer` | [`mod-109-autoscaling-fleet-and-resilience`](lessons/mod-109-autoscaling-fleet-and-resilience) |
| 9 | Inference-specific observability + SLO engineering — TTFT / TPOT / ITL / E2E / cache-hit / preemption, DCGM / Prometheus / Grafana / OTel, cost per 1M tokens, throughput-vs-latency Pareto | **0.36** | `ai-infra-inference-engineer` | [`mod-110-observability-slo-and-cost`](lessons/mod-110-observability-slo-and-cost) |
| 10 | Inference API design + protocols — OpenAI-compatible API, streaming (SSE / WebSocket), structured output / constrained decoding, tool calling, MCP server-side implications, retry / idempotency / backpressure | 0.07 | `ai-infra-inference-engineer` | [`mod-111-inference-api-and-protocols`](lessons/mod-111-inference-api-and-protocols) |
| 11 | Multimodal / diffusion / speech / video / VLM / reasoning-model serving | 0.07 | `ai-infra-inference-engineer` | [`mod-112-multimodal-and-emerging-serving`](lessons/mod-112-multimodal-and-emerging-serving) |
| 12 | Production safety + rollouts — canary / shadow traffic for inference, response-diff correctness, blue-green model swap, inference-specific incident response and runbooks | 0.11 | `ai-infra-inference-engineer` | [`mod-113-production-safety-and-rollouts`](lessons/mod-113-production-safety-and-rollouts) |
| 13 | Cross-functional inference-platform leadership at team scope — build-vs-buy, vendor eval, RFC authoring, SLO ritual, on-call shape, peer interfaces | 0.25 | `ai-infra-inference-engineer` | [`mod-114-cross-functional-inference-leadership`](lessons/mod-114-cross-functional-inference-leadership) |
| 14 | Position-on-the-ladder vocabulary and engine capability map | N/A (meta) | `ai-infra-inference-engineer` | [`mod-101-inference-engineering-position`](lessons/mod-101-inference-engineering-position) |
| 15 | GPU / CUDA / kernel-authoring / CUTLASS / CuTe DSL / Nsight-Compute-to-SASS depth | 0.14 (peer) | `ai-infra-performance` (level 35, same family) | Linked out — [`ai-infra-performance-learning`](../ai-infra-performance-learning/) |
| 16 | MLOps / model registry / deployment pipelines (CI/CD for ML) | 0.09 (peer) | `ai-infra-mlops` (level 25) | Linked out — [`ai-infra-mlops-learning`](../ai-infra-mlops-learning/) |
| 17 | Kubernetes / Terraform / cloud (AWS / GCP / Azure) base skills | 0.20 (lower) | `ai-infra-engineer` (level 20) | Listed in [`PREREQUISITES.md`](PREREQUISITES.md); GPU-specific extensions covered here in mod-109 |
| 18 | Inference-edge security — prompt-injection defence at the API gateway, PII / jailbreak classifier sidecars, model-extraction query-rate control, model-weight supply-chain signing | 0.00 (peer) | `ai-infra-security` (level 35) | Linked out — [`ai-infra-security-solutions`](../ai-infra-security-solutions/) + mod-111 ingress hooks |
| 19 | Application / model-eval release-gate contract | 0.00 (peer) | `ai-eval-engineer` (level 30) | Linked out — mod-113 wires the contract |
| 20 | Model-artifact handoff contract (safetensors / GGUF / TRT-engine, metadata, lineage, licence) | 0.05 (peer) | `ai-infra-ml-platform` (level 30) | Linked out — mod-105 defines the serving-side promotion contract |
| 21 | SRE methodology — incident response, error budgets, DR, chaos engineering | 0.11 (peer) | `ai-infra-sre` (level 30) | Linked out — mod-110 and mod-113 adopt the methodology for inference signals |
| 22 | Cross-platform infrastructure architecture + organisation-scope strategy | 0.09 (next-up) | `ai-infra-architect` (level 40) + above | Linked out — mod-114 feeds RFCs upward |

Strong-signal themes (freq ≥ 0.30, **bolded**): engine fluency, distributed inference topologies, GPU fleet autoscaling, and TTFT/TPOT/SLO/cost observability — all four covered by existing modules, no gap.

## Posting evidence

**44 in-window postings sampled** (2026-09-08 → 2026-12-07). Raw records with URL, employer, title, location, date, salary (when disclosed), quoted evidence, and the specific requirement theme IDs each posting cites live in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `postings[]`. The sample spans:

- **Frontier labs and model providers (level 30–50 inference IC/TL roles):** Anthropic × 7 (Staff / Senior SWE Inference Ontario, Senior Inference London × 2, Performance Engineer Inference Engine, Staff+ Cloud Inference Launch, Staff+ Inference Velocity, Staff+ ML Inference Path), xAI MoTS Inference (Grok), Perplexity MoTS AI Inference Engineer, Hyperbolic MoTS Inference, Inception MoTS Inference & Serving.
- **Inference-platform vendors:** Baseten × 3 (SWE Inference Platform, SWE Inference Performance, AI Inference Engineer), Runpod Senior ML Systems Engineer Inference, Crusoe Senior Staff Applied AI Inference, Applied Compute Inference Infrastructure Engineer, Sierra SWE Inference, CoreWeave Senior Deployment Engineer LLM Inference & Optimization, Nebius × 2 (Staff Inference & Performance, Senior LLM Inference Optimization), DigitalOcean Staff Engineer Inference Optimizations.
- **Hyperscalers and silicon vendors:** NVIDIA × 3 (Senior Inference Engineer AIConfigurator-for-Dynamo, Inference Performance Engineer Agent-Driven Inference Optimization, Senior SWE AI Inference Performance), Arm Staff SWE AI Inference Cloud (Seattle), Amazon AI Platform Engineer (Inference), Google Principal Engineer GKE for AI Inference Workloads.
- **Enterprise and consulting shops that run their own serving platform:** Hippocratic AI × 2 (LLM Inference Engineer, LLM Inference Systems Engineer), GoodData.AI Sr Inference Engineer, Saviynt AI Platform Engineer T&I, Scale AI AI Infra Engineer Serving Platform, Together AI Sr ML Engineer Voice AI, SDG Group MLOps/Platform Engineer LLM Serving & Model Routing, SatoshiLabs AI Platform Engineer (Prague), NEAR AI LLM Inference Engineer, Bellatrix AI Inference Platform Engineer, Bright Vision Model Serving Engineer, Kimchi Senior ML Engineer LLM Inference Optimization, Creandum portfolio Senior ML Inference Engineer, Zoom × 2 (Staff AI Engineer, AI Engineer), Toptal ML Inference Engineer Terminal-Bench Task Designer.

Representative quoted evidence per module:

- **mod-102 engine internals (freq 0.50)** — NVIDIA Agent-Driven Inference Optimization: "measuring and optimizing both aggregated and disaggregated serving architectures across TensorRT-LLM, SGLang, vLLM, and Dynamo"; Scale AI Serving Platform: "vLLM, SGLang, TensorRT-LLM, or text-generation-inference"; Zoom (both roles): "experience contributing to and customizing inference frameworks like vLLM, TensorRT-LLM, and SGLang".
- **mod-103 batching / scheduling (freq 0.16)** — Kimchi: "continuous batching, speculative decoding, and chunked prefill"; Creandum: "continuous batching, chunked prefill, and speculative decoding"; CoreWeave: "quantization, batching, prefix caching, KV-cache optimization, and parallelism".
- **mod-104 KV-cache management (freq 0.14)** — Hippocratic AI LLM Inference Systems Engineer: "KV-cache transfer, multi-node execution... cache-aware routing"; Bellatrix: "KV cache management, and cache-aware routing"; GoodData.AI: "KV and prefix caching".
- **mod-105 quantization and model ops (freq 0.14)** — DigitalOcean: "FP8, INT8, and experimental FP4"; Hippocratic AI: "advanced quantization techniques (FP4/FP6) to reduce model footprint while preserving quality".
- **mod-106 multi-model and adapter (freq 0.20)** — Hippocratic AI: "multi-LoRA serving systems"; Saviynt: "multi-engine LLM inference mesh (vLLM, SGLang, NVIDIA Triton)"; SDG Group: "LiteLLM router and a model garden spanning private cloud and multiple regions".
- **mod-107 distributed topologies (freq 0.30 — strong)** — NVIDIA AIConfigurator: "automatically discovers high-performance deployment configurations for large-scale LLM inference"; Hippocratic AI: "prefill/decode disaggregation... multi-node execution"; Bellatrix: "disaggregated inference".
- **mod-108 speculative decoding (freq 0.09)** — Hippocratic AI, Nebius, Kimchi, Creandum all name speculative decoding directly.
- **mod-109 autoscaling and fleet (freq 0.32 — strong)** — Anthropic Ontario: "autoscaling our compute fleet... Kubernetes and cloud infrastructure"; Arm: "Kubernetes orchestration, including controllers, operators, scheduling, resource management, networking, and workload lifecycle management"; Google Principal GKE: "GKE and Kubernetes as the premier substrate for... AI inference at massive scale".
- **mod-110 observability and SLO (freq 0.36 — strong)** — Kimchi: "attack TTFT and TPOT separately"; Creandum: "TTFT and inter-token latency separately"; Nebius: "TTFT and TPOT metrics"; Perplexity: "tight latency and cost budgets".
- **mod-111 API and protocols (freq 0.07)** — Perplexity: "Rust-based inference servers"; Hyperbolic: "customers can consume model tokens without managing GPUs"; SDG: "LiteLLM router".
- **mod-112 multimodal (freq 0.07)** — Inception: "diffusion LLMs"; Together AI Voice: "Whisper, Parakeet, Orpheus, and Kokoro"; Perplexity: "transformer-based retrieval, text-generation, and multimodal models".
- **mod-113 rollouts (freq 0.11)** — Saviynt: canonical "full model promotion lifecycle from shadow mode through canary rollout to GA"; Anthropic Ontario: "production-grade deployment pipelines for releasing new models".
- **mod-114 cross-functional leadership (freq 0.25)** — Staff+ / Principal / MoTS roles at Anthropic, Perplexity, Crusoe, Google, Hyperbolic, Baseten.

### Why the explicit-mention frequencies are an under-estimate

A posting whose public snippet only names "LLM serving engines (vLLM, SGLang, TensorRT-LLM)" and "high-throughput inference" is coded in this packet as citing engine fluency and SLO engineering only, even though it unambiguously requires continuous batching, KV-cache management, an OpenAI-compatible API, autoscaling, and rollout discipline — those are inside the job in practice but are not in the snippet. Frequencies in column "Freq" should be read as a floor, not a ceiling. The underlying job-requirements.json keeps `evidence_postings[]` on each theme so a future cycle can audit the sampling without re-running all WebSearch fan-outs.

### Title fragmentation held

The 2026-12 sample confirms the title-fragmentation hypothesis from the 2026-11 scaffold: at least 9 distinct public job titles mapped to this role, with no single title appearing in more than ~20% of the sample (Anthropic "Software Engineer, Inference" variants being the largest cluster). The ownership-rule filter (primary deliverable = serving system, not kernel source, not product) remains the deciding filter for the handful of cross-listed postings with the performance peer.

## Ownership map — quick reference

- **AI Infra Junior Engineer** (level 10) — engineering-craft prerequisites.
- **AI Infra Engineer** (level 20) — Kubernetes, Terraform, cloud (AWS / GCP / Azure), Docker, CI/CD base, observability base. **This inference engineer consumes those skills and adds GPU-specific extensions in mod-109.**
- **AI Infra MLOps** (peer, level 25) — MLOps automation (model registry, CI/CD for ML, deployment pipelines). **This inference engineer plugs rollout and rollback contracts into that peer's pipelines.**
- **AI Infra ML Platform** (peer, level 30) — self-service ML platform, model registry, training-serving handoff.
- **AI Infra SRE** (peer, level 30) — SRE methodology. **This inference engineer applies that methodology to serving incidents.**
- **AI Eval Engineer** (peer, level 30, AI Engineering family) — application-layer evaluation. **This inference engineer consumes the eval-gate contract.**
- **AI Inference Engineer** (this track, level 35) — production operation of inference engines: scheduler + batching + KV cache runtime + multi-model routing + autoscaling + SLO + cost + API protocols + rollouts.
- **AI Infra Performance Engineer** (peer, level 35, same family) — GPU / CUDA / kernel-authoring / profiling / compression craft. **This is the single most important peer boundary.** Route by primary deliverable (serving system vs. kernel source). The 2026-12 sample surfaced 7/44 cross-listed postings held in-sample on the serving-system side of the rule.
- **AI Infra Security** (peer, level 35) — inference-edge adversarial-defence and model-weight supply chain. Zero explicit snippet signal in the 2026-12 sample at this role's titles.
- **AI Infra Architect** (level 40) / **Team Lead** (level 40) — cross-platform architecture and people management. **This inference engineer feeds platform-RFC authorship upward.**
- **AI Infra Senior Architect** (level 45) / **Principal Engineer / Principal Architect** (level 50) — organisation-scope architecture and strategy. Linked out.

## Salary evidence

Six postings in the 2026-12 sample disclosed a salary range. In USD:

- NVIDIA Senior Inference Engineer, AIConfigurator for Dynamo (Santa Clara): US$184K–US$356.5K base.
- Perplexity MoTS AI Inference Engineer (SF): US$220K–US$485K base.
- Baseten AI Inference Engineer (SF): US$165K–US$330K base.
- DigitalOcean Staff Engineer, Inference Optimizations (remote): US$191.2K–US$239K base.

In GBP, both Anthropic London variants: Senior £225K–£325K; Senior/Staff £255K–£325K.

**n_with_salary_disclosed = 6, below the n ≥ 15 threshold for publishing a distribution.** Directionally the range is consistent with the sibling `ai-infra-performance-learning` 2026-10 summary (US$180K–US$500K base + equity for the kernel-authoring side) — the inference-engineer side of that market sits in the same band, with frontier-lab MoTS / Staff+ roles at the upper tail and inference-platform-vendor IC roles starting around US$165K. <!-- needs-research: n ≥ 15 salary-disclosed sample so a distribution can be published -->
