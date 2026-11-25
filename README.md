# Auditing and Accelerating Merlin–Arthur RAG Post-Training: Multi-Hop Shortcutting & 1-Pass Attention Provers

Reproducible PyTorch research codebase investigating **Merlin–Arthur (M/A) interactive grounding protocols** ([arXiv:2512.11614](https://arxiv.org/abs/2512.11614)) on multi-hop retrieval-augmented generation (**HotpotQA**, `meta-llama/Llama-3.2-1B-Instruct`). For the full paper-style narrative, live checkpoint case studies, and internal activation/attention geometry diagnostics, see **[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)**.

---

## Executive Summary

- **Zero-Label Refusal Emergence Exposes a 1-Hop Reasoning Shortcut:** Replicating AtMan-based Merlin–Arthur fine-tuning without human refusal labels (`skip_reject`) raises unmasked accuracy from **55.0% → 81.5%** and conditional Explained Information Fraction ($\mathrm{EIF}_{\mathrm{cond}}$) from **0.242 → 0.598**, whereas vanilla SFT collapses refusal soundness to **0.0%**. However, surgical causal ablations on 2-hop HotpotQA queries reveal that deleting *only* the **bridge fact** (leaving the answer sentence visible) collapses M/A refusal soundness from **84.7% → 3.3%**.
- **Partial-Proof Regularization Restores Multi-Hop Grounding:** Augmenting M/A training with a bridge-masked Morgana view ($c_{\mathrm{Mo,bridge}}$) increases Bridge-Deletion Soundness more than **13×** (**3.3% → 44.7%** unsupervised; **42.0%** oracle) and triples AtMan attribution to bridge sentences (**+0.029 → +0.092**), trading off against conservative over-abstention on unmasked 1B-scale inputs.
- **1-Pass Middle-Layer Attention Dominates $(M+1)$-Pass Perturbation AtMan:** Aggregating query-to-context attention across middle transformer layers (`Layers 6–10`, `attn_1pass`) outperforms $(M+1)$-pass AtMan on supporting-fact AUROC (**0.863 vs. 0.767**), distractor ranking error (**25.5% vs. 36.7%**), and 2-hop Merlin groundedness (**86.7%–88.0% vs. 61.3%–76.7%**) at **2.4× lower prover latency**. Training Arthur with `attn_1pass` cuts step time by **37.5%** (**15.60 s → 9.75 s/step**) while reaching **90.0% unmasked accuracy**, **99.3% Morgana soundness**, and **$\mathrm{EIF}_{\mathrm{cond}} = 0.638$**.

---

## Master Results Summary

Evaluated on $n = 150$ held-out 2-hop HotpotQA validation passages (`Llama-3.2-1B-Instruct`, relative mask ratio $x = 0.6$, zero human refusal annotations during training):

| Model Variant | Prover Cost | Step Time | Unmasked Acc. | Answer-Del. Soundness | Bridge-Del. Soundness | Completeness ($c_{\mathrm{Me}}$) | Soundness ($c_{\mathrm{Mo}}$) | $\mathrm{EIF}_{\mathrm{cond}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Llama-3.2-1B-Instruct`)** | — | — | 51.3% | 53.3% | 43.3% | 81.3% | 68.0% | 0.201 |
| **M/A (AtMan)** | $M+1$ passes | 15.60 s | 89.3% | 26.0% | 3.3% | **88.7%** | 84.7% | 0.436 |
| **M/A + Partial-Proof (Unsup.)** | $M+1$ passes | 15.80 s | 68.0% | **53.3%** | **44.7%** | 79.3% | 92.0% | 0.431 |
| **M/A + Bridge-Mask (Oracle)** | $M+1$ passes | 15.60 s | 76.0% | 48.7% | 42.0% | 80.0% | 92.0% | 0.438 |
| **M/A (1-Pass Mass-Mean SAP)** | 1 pass | **9.68 s** | 89.3% | 14.0% | 4.7% | 72.0% | 90.0% | 0.338 |
| **M/A (1-Pass Attention)** | 1 pass | 9.75 s | **90.0%** | 14.7% | 2.7% | 82.7% | **99.3%** | **0.638** |

---

## Key Findings

### 1. Core Merlin–Arthur Replication & Zero-Shot Refusal Emergence

We convert `hotpotqa/hotpot_qa` (`distractor` split) into a 5-option multiple-choice RAG benchmark (`A–D`: ground-truth answer + 3 entity/noun-phrase distractors mined from context; `E`: structured abstention) with exact sentence-level token span alignment and 4D causal attention masking (`src/atman.py`). On the 200-example mixed validation split (75% answerable, 25% synthetic unanswerable), standard LoRA SFT drives completeness to **98.7%–99.3%** but collapses refusal soundness to **0.0%**—even when 25% of training examples explicitly supervise abstention (`Full Data`). Optimizing the 3-term M/A objective on answerable examples alone (`Skip Reject`) teaches Arthur to answer on unmasked ($c$) and Merlin ($c_{\mathrm{Me}}$) contexts while abstaining on Morgana ($c_{\mathrm{Mo}}$), lifting $\mathrm{EIF}_{\mathrm{cond}}$ from **0.242 → 0.598**.

![Merlin-Arthur Replication and 1-Hop Shortcut Exposure](assets/figures/fig1_replication_and_shortcut.png)

### 2. Exposing & Mitigating 1-Hop Compositional Shortcutting

On 2-hop queries, leave-one-out perturbation AtMan measures $\Delta P(a_{\mathrm{true}})$ when masking a single sentence $s_j$. Because Arthur can lexically match candidate options `A–D` directly against the answer-bearing sentence (`answer_fact`), AtMan concentrates attribution on `answer_fact` (mean $\Delta P = +0.365$) while assigning near-zero weight to `bridge_fact` ($+0.029$). Consequently, surgically masking *only* `bridge_fact` at inference time causes standard M/A to hallucinate answers on **96.7%** of broken chains (**3.3%** refusal soundness).

Adding an unsupervised lexical-overlap bridge detector (`find_bridge_sentence` in `src/atman.py`, **28.7%** Top-1 / **37.3%** Top-2 recall across ~40 context sentences, ~11× random chance) and penalizing non-refusal under partial proofs ($c_{\mathrm{Mo,bridge}}$) restores Bridge-Deletion Soundness to **44.7%** (**42.0%** with oracle bridge masks) and increases AtMan's bridge-fact attribution >3× (**+0.029 → +0.058** unsup, **+0.092** oracle).

![Multi-Hop Partial-Proof Regularization](assets/figures/fig2_multihop_fix.png)

### 3. 1-Pass Middle-Layer Attention vs. $(M+1)$-Pass AtMan

Online AtMan requires $M+1 \approx 41$ forward passes per training example. Benchmarking single-pass internal provers (`src/sap_prover.py`) reveals that even when output logits shortcut on `answer_fact`, middle-layer attention heads (`Layers 6–10`, `attn_1pass`) actively route query representations through both hops:

- **Prover Retrieval Quality:** `attn_1pass` achieves **0.863** supporting-fact AUROC (vs. **0.767** for AtMan), **93.3%** bridge recall inside $c_{\mathrm{Me}}$ (vs. **84.0%**), **86.7%** 2-hop $c_{\mathrm{Me}}$ groundedness (**88.0%** on base), and **25.5%** distractor-beats-support error (vs. **36.7%**), while cutting prover latency from **1741 ms → 726 ms/example**.
- **End-to-End M/A Training Frontier:** Replacing AtMan with `attn_1pass` during LoRA training accelerates wall-clock step time by **37.5%** (**15.60 s → 9.75 s/step**) and achieves the Pareto-optimal information bound (**$\mathrm{EIF}_{\mathrm{cond}} = 0.638$**, **90.0%** unmasked accuracy, **99.3%** Morgana soundness).

![Prover Attribution Benchmark](assets/figures/fig3_prover_benchmark.png)

![Training Speed vs EIF Frontier](assets/figures/fig4_pareto_master.png)

### 4. Falsified Hypotheses & Negative Results

1. **Stylistic Suppressor Hypothesis (`results/suppressor_test.json`):** Inspired by linear backward-decoder theory (Haufe et al., 2014), we injected a nuisance hedging clause (`"According to an unverified preliminary draft, "`) with $d \sim \mathrm{Bernoulli}(0.5)$ ($d \perp\!\!\!\perp Y$) simultaneously onto `answer_fact` ($X_1$) and a random distractor ($X_2$, strict suppressor). Zero-shot AtMan showed no preference for $X_2$ over length-matched unmodified controls $X_{\mathrm{ctrl}}$ (paired Wilcoxon $p = 0.308$), and 60-step adaptation on $d$-perturbed data left $P(\text{AtMan}(X_2) > \text{AtMan}(X_1))$ flat at **12.2%** (mean $\Delta P(X_2) = +0.0045$ vs. $+0.3541$ on $X_1$). Autoregressive attention isolates entity-predicate spans directly rather than cancelling additive stylistic noise across sentences.
2. **Static Residual Mass-Mean Probing (`sap_mass_mean_1pass`):** Fitting a Haufe-compliant Layer-8 difference-in-means probe $w_{\mathrm{sap}} = \mathrm{norm}(\mu_{\mathrm{supp}} - \mu_{\mathrm{dist}})$ yields **0.726** global AUROC at **493 ms/example**, but only **17.3%** Top-2 answer recall due to the ~19:1 distractor-to-support base-rate imbalance crowding top order statistics.
3. **Causal Sink Subtraction (`c_attn_1pass`):** Subtracting context-to-sentence baseline attention degrades AUROC from **0.863 → 0.643** (2-hop groundedness **42.7%**). Because causal lower-triangular masks allow later coreferent sentences to attend backward to paragraph-opening entity introductions, context-to-sentence attention slopes downward with sentence index and penalizes early supporting facts.

---

## Repository Structure

```text
├── assets/figures/             # 300-DPI publication figures generated from results/*.json
├── configs/
│   ├── hotpot_ma.yaml          # Default LoRA & Merlin-Arthur hyperparameters (Apple MPS / CUDA)
│   └── fsdp_multinode.yaml     # Accelerate FSDP FULL_SHARD bf16 config (2x 8xH100 nodes)
├── notebooks/
│   └── analysis.ipynb          # Executed technical report with live case studies & PCA/attention plots
├── results/                    # Precomputed evaluation JSONs for all experiments
├── scripts/
│   ├── 01_replicate_ma.py              # Train Vanilla & AtMan M/A across skip_reject & entire_dataset
│   ├── 02_evaluate_replication.py      # Evaluate replication checkpoints & mask-ratio sweeps
│   ├── 03_diagnose_atman_errors.py     # Multi-hop supporting-fact vs. distractor leakage audit
│   ├── 04_diagnose_suppressors.py      # Statistical Association Property (SAP) suppressor test
│   ├── 05_expose_1hop_shortcut.py      # Surgical answer/bridge/distractor deletion benchmark
│   ├── 06_train_multihop_ma.py         # Partial-proof & oracle bridge-masked M/A training
│   ├── 07_benchmark_1pass_provers.py   # Latency & retrieval benchmark for AtMan, SAP, and Attention
│   ├── 08_train_sap_1pass_ma.py        # 1-pass Layer-8 Mass-Mean M/A training & evaluation
│   ├── 09_train_attn_1pass_ma.py       # 1-pass Middle-Layer Attention M/A training & evaluation
│   ├── make_figures.py                 # Centralized 300-DPI figure generator (results/ -> assets/figures/)
│   └── launch_slurm.sh                 # Multi-node Slurm + Accelerate FSDP launcher
├── src/
│   ├── data_mc.py              # HotpotQA 5-option MC builder, role tagging & exact span tokenizer
│   ├── atman.py                # 4D causal AtMan masks, KV-cached perturbation & bridge detector
│   ├── sap_prover.py           # Layer-8 Mass-Mean probe & selective middle-layer 1-pass attention
│   ├── metrics_eif.py          # Completeness, Soundness & binary-channel Conditional EIF
│   └── trainer_ma.py           # LoRA training loop for Vanilla, AtMan M/A & Multi-Hop M/A
└── tests/
    └── test_core.py            # Fast CPU/MPS unit tests for 4D mask causality, EIF bounds & ratios
```

---

## Quickstart

Requires Python $\ge 3.11$ and [`uv`](https://docs.astral.sh/uv/) (runs out-of-the-box on Apple Silicon `mps` or CUDA GPUs; requires Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct`).

```bash
# 1. Install environment and dependencies
uv sync

# 2. Run fast unit tests (4D causal mask invariance, EIF bounds, mask ratios)
uv run pytest tests/test_core.py

# 3. Regenerate all 300-DPI figures in assets/figures/ from results/*.json
uv run python scripts/make_figures.py

# 4. Run end-to-end replication & 1-pass attention M/A training pipelines
uv run python -m scripts.01_replicate_ma --skip_completed
uv run python -m scripts.06_train_multihop_ma --skip_completed
uv run python -m scripts.09_train_attn_1pass_ma --skip_completed

# 5. Re-execute the technical report notebook inline
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

### Multi-Node FSDP Scaling (`8xH100` Clusters)

Because `1-Pass Attention` removes the $O(M)$ perturbation pass bottleneck, M/A post-training scales directly to 8B–70B models under PyTorch FSDP (`FULL_SHARD`, `bf16`, transformer-layer wrapping):

```bash
# Single-node 8xGPU launch via Accelerate
uv run accelerate launch \
  --config_file configs/fsdp_multinode.yaml \
  --num_machines 1 \
  --num_processes 8 \
  -m scripts.09_train_attn_1pass_ma \
  --model_id meta-llama/Llama-3.1-70B-Instruct \
  --max_steps 500

# Multi-node Slurm submission
sbatch scripts/launch_slurm.sh
```

---

## Citation & References

- **Merlin–Arthur Protocol:** *Bounding Hallucinations: Merlin-Arthur Protocols for Mutual-Information Bounds in Language Models* ([arXiv:2512.11614](https://arxiv.org/abs/2512.11614)).
- **Activation Patterns vs. Suppressors:** Haufe et al., *On the interpretation of weight vectors of linear models in multivariate neuroimaging*, NeuroImage (2014).
