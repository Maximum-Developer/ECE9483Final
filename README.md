# 🧠✂️ Pruning Thinkers as Instructors

> **Does cheap structured attention pruning damage *reasoning* more than ordinary *knowledge* — and does it hurt *reasoning-trained models* more than their *instruct siblings*?**

A study of calibration-free **structured Grouped-Query-Attention (GQA) pruning** on large language models, examining how compression interacts with reasoning capability.

**Author:** Cao, Ke Han (Max) · New York University, School of Engineering
📧 max.cao@nyu.edu · 🆔 kc5511 · 📘 ECE-9483 Final Project

---

## 📌 TL;DR

This project prunes whole **GQA attention groups** from LLMs using a deliberately *weak* baseline — L2-magnitude scoring, no calibration data, no fine-tuning, no recovery — and measures what breaks. The headline finding:

🎯 **Reasoning tasks collapse long before general-knowledge tasks**, and the "efficiency" you supposedly buy is almost nonexistent.

---

## ❓ Research Questions

| | Question |
|---|---|
| **RQ1** 📉 | Under structured GQA-group pruning, do reasoning-heavy benchmarks degrade *faster* than general-knowledge benchmarks? |
| **RQ2** 🤔 | Are reasoning-trained / thinking-mode models *more fragile* than non-reasoning siblings under the same pruning? |
| **RQ3** ⚡ | Do the pruned attention groups buy enough 64- or 512-token inference speedup to justify the accuracy loss? |

---

## 🔬 Method in One Picture

```
Trained model ──▶ Score every GQA group ──▶ Rank ALL groups globally ──▶ Remove lowest-ranked ──▶ Evaluate
                  ‖Q‖² + ‖K‖² +              (keep ≥ 4 groups/layer)      (p10 / p20 / p30)        (no recovery)
                  ‖V‖² + ‖O‖²
```

- ✂️ **Prunable unit:** one complete GQA group (a query-head group + its shared K/V heads + matching output-projection columns) in one transformer layer
- 📏 **Score:** sum of squared L2 norms of the group's Q/K/V/O weights
- 🌍 **Selection:** scores pooled **globally** across all layers; lowest ⌊r·G⌋ groups removed, subject to a `min_groups_per_layer = 4` floor
- 🚫 **No** calibration data · **No** fine-tuning · **No** recovery training · **No** per-layer ratio search

---

## 🧪 Experiment Scale

| Metric | Value |
|---|---:|
| 🏷️ Model variants (project-labels) | **82** |
| 📊 Dataset evaluation cells | **328** |
| ❔ Individual question evaluations | **29,520** |
| 📚 Datasets per label | GSM8K (80) · ARC-Challenge (80) · MMLU-10 (100) · BBH-5 (100) = **360** |
| 🖥️ Compute | ~800 hrs NYU Greene Burst (A100-40GB) + ~600 hrs Google Colab |

**Three sub-projects:**

| Sub-project | Labels | Pruning Ratios | Purpose |
|---|---:|---|---|
| 🧱 **Qwen3 TestFinal** | 30 | 0 / 20 / 30 % | Qwen3 0.6B / 4B / 8B / 14B in think + no-think modes, plus specialized Qwen3-4B Instruct-2507 / Thinking-2507 |
| 🌐 **MultiFamily** | 36 | 0 / 10 / 20 % | Six reasoning ↔ non-reasoning family pairs for external validity |
| 🔟 **Qwen3 10Pct** | 16 | 0 / 10 % | Fills the 10 % anchor between base and the 20 % collapse region |

---

## 📈 Key Results

### 1️⃣ Reasoning tasks are the first to collapse 📉

Qwen3 same-family accuracy retention (mean across modes & sizes):

| Pruning | 🧮 Reasoning tasks | 📖 General tasks |
|---|---:|---:|
| 10 % | **26.1 %** | 54.7 % |
| 20 % | **10.8 %** | 36.4 % |
| 30 % | **5.4 %** | 28.4 % |

➡️ GSM8K is the steepest faller — down to ~21 % retention already at 10 % pruning. Reasoning loses **2–5×** more than general knowledge.

### 2️⃣ Thinking mode is more fragile than direct-answer mode 🤯

Same weights, two prompting regimes — at 10 % pruning on reasoning tasks: **no-think retains 31 %**, **think retains 21 %**. The gap is a pure inference-regime effect.

### 3️⃣ Reasoning *models* are NOT universally more fragile 🔀

Across six external families the aggregate is **basically tied** (≈26 % vs ≈28 % at p10) — but this hides strong family-specific behavior:

- 🟢 **Llama-3.1-Nemotron-Nano** reasoning checkpoint is *more* robust than its instruct sibling
- 🔴 **SmolLM3-3B** reverses the pattern
- ⚫ **Qwen2.5-Math** & **Phi-4-mini** pairs mostly collapse regardless of condition

➡️ The clean result is **task-level**, not model-level.

### 4️⃣ Pruning *separates* knowledge from reasoning 🧩

The specialized **Qwen3-4B-Instruct-2507** keeps **88.9 %** of general accuracy at 30 % pruning but only **4.3 %** of reasoning accuracy — the same ablation acts like *targeted forgetting* of multi-step reasoning.

### 5️⃣ The efficiency trade is poor ⚡❌

- 🐢 64- and 512-token throughput stay within **±2 %** of the unpruned base
- 💾 Memory savings at 30 % pruning: only **5–7.5 %**
- 🧱 Why? Attention is just **17–30 %** of total parameters — pruning it can't move the needle. The per-token bottleneck is the MLP, not attention.

---

## 📂 Repository Structure

```
📁 Pruning-Thinkers-as-Instructors/
│
├── 📄 README.md                              ← you are here
│
├── 📘 ECE9483FinalReport - Cao, Ke Han (Max).pdf   ← 📌 the final report (NeurIPS format)
├── 📋 Final Project Proposal Max.pdf          ← original project proposal
├── 📗 Burst HPC Use Guide.pdf                 ← NYU Greene Burst usage notes
│
├── 📊 Final Data.csv                          ← 📌 combined results — every numerical
│                                                 claim in the report comes from here
│
├── 📁 Data Diagram/                           ← figures & diagrams for the report
│
│   ── 🧩 EXPERIMENT CODE (zipped sub-projects) ──
├── 🗜️ Qwen3MultiFamilyPruning_HPC.zip          ← multi-family pruning (HPC version)
├── 🗜️ Qwen3MultiFamilyPruning.zip              ← multi-family pruning (local version)
├── 🗜️ Qwen3Pruning10PctFamilyOnly.zip          ← 10 % anchor sub-project
├── 🗜️ RemainingExperiments.zip                 ← straggler / fill-in experiment runs
├── 🗜️ Split5Tasks.zip                          ← example-split task runs for resume
├── 🗜️ FinalSessions.zip                        ← final completed run sessions
│
│   ── 🛠️ HPC SESSION & UTILITY SCRIPTS ──
├── 📜 CheckSessionStatus.sh                    ← monitor running Burst jobs
├── 📜 NewSession4_bench512s.sh                 ← launch 512-token benchmark session
├── 📜 NewSession5_math7b_p20_eval.sh           ← launch Qwen2.5-Math-7B p20 eval
├── 🔧 FixTokenizerBug.sh                       ← patch for a tokenizer loading bug
├── 🔧 FixUserSiteBug.sh                        ← clears PYTHONPATH / sets PYTHONNOUSERSITE
│
│   ── 📈 FIGURE GENERATION ──
├── 🐍 build_report_figs.py                     ← builds the main report figures
└── 🐍 build_fig15.py                           ← builds the 64 vs 512-token inference figure
```

> 💡 **Start here:** read `ECE9483FinalReport - Cao, Ke Han (Max).pdf` for the full study, then open `Final Data.csv` to inspect the raw numbers.

---

## 🔁 Reproducing the Results

1. 📦 **Unzip a sub-project** (e.g. `Qwen3MultiFamilyPruning_HPC.zip`)
2. 🐚 **Enter the Singularity container** and activate the conda environment (see the sub-project's `ResumeProjectEnv.sh` / `ActivateEnv.sh`)
3. ▶️ **Run the pipeline** — each label passes through 8 guarded phases:
   `prune → smoke → pilot → audit → full eval → 64-token benchmark → 512-token benchmark → summary`
4. 📊 **Merge outputs** into the combined CSV, then run `build_report_figs.py` and `build_fig15.py` to regenerate every figure

🖥️ **Environment:** NYU Greene Burst · A100-40GB · CUDA 12.1 / cuDNN 8.9 · PyTorch 2.5.1 · Ubuntu 22.04 Singularity image · Python 3.10

---

## 🧾 Datasets

| Dataset | Type | Size | Measures |
|---|---|---:|---|
| 🧮 GSM8K | Reasoning | 80 | Grade-school math word problems |
| 🧠 BBH-5 | Reasoning | 100 | 5-task subset of BIG-Bench Hard |
| 🔬 ARC-Challenge | General | 80 | Science question answering |
| 📚 MMLU-10 | General | 100 | 10-subject multitask knowledge |

All labels share the **same frozen seed-42 360-example mixture** for a fair comparison.

---

## 🏁 Bottom Line

> ✂️ Calibration-free magnitude GQA pruning **destroys reasoning capability** while delivering **almost no speedup or memory savings**. Reasoning tasks fail 2–5× faster than general tasks; thinking mode fails faster than direct-answer mode; and because attention is only a small slice of total parameters, the efficiency gain never arrives.
>
> 🧩 The one bright spot is scientific, not practical: pruning can act as **targeted capability removal**, severing multi-step reasoning while leaving factual recall largely intact.

---

## 📚 Key References

- Liu et al. — *Rethinking the Value of Network Pruning* (ICLR 2019)
- Frankle & Carbin — *The Lottery Ticket Hypothesis* (ICLR 2019)
- Khalidi Siam et al. — *Exploring the Limits of Pruning: Task-Specific Neurons, Model Collapse, and Recovery* (2026)
- Ainslie et al. — *GQA: Training Generalized Multi-Query Transformer Models* (EMNLP 2023)
- Yang et al. — *Qwen3 Technical Report* (2025)

---

*🎓 ECE-9483 Final Project · New York University · School of Engineering*
