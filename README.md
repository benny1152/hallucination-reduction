# Auditing and Accelerating Merlin–Arthur RAG Post-Training: Multi-Hop Shortcutting & 1-Pass Attention Provers

> **Status:** The experimental results within the current model and dataset scope ([`Llama-3.2-1B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) on [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa)) are largely complete, while the written documentation and analysis are still a work in progress.

A reproducible PyTorch research codebase auditing and accelerating **Merlin–Arthur (M/A) interactive grounding protocols** ([arXiv:2512.11614](https://arxiv.org/abs/2512.11614)) for multi-hop retrieval-augmented generation (RAG). For the full paper-style write-up, live checkpoint case studies, and internal attention/activation geometry diagnostics, see **[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)**.

---

## Background: The Merlin–Arthur Protocol

Standard supervised fine-tuning (SFT) on RAG datasets often teaches language models to answer confidently even when retrieved context is incomplete or irrelevant, unless large amounts of human-annotated unanswerable data are included. **Merlin–Arthur (M/A) post-training** ([arXiv:2512.11614](https://arxiv.org/abs/2512.11614)) frames grounded generation as an interactive game between three roles:

- **Merlin ($c_{\mathrm{Me}}$):** A helpful prover that identifies the most relevant context sentences and suppresses the rest, keeping a minimal sufficient proof.
- **Morgana ($c_{\mathrm{Mo}}$):** An adversarial prover that suppresses the *highest-attributed* context sentences to remove the supporting evidence.
- **Arthur ($A_\theta$):** The generator model being trained to answer accurately on unmasked ($c$) and Merlin ($c_{\mathrm{Me}}$) contexts, while explicitly **abstaining** on Morgana ($c_{\mathrm{Mo}}$) contexts.

In the original paper, sentence attributions are computed using **AtMan** ([Deiseroth et al., 2023](https://arxiv.org/abs/2301.08110)), a perturbation-based explainer that masks individual attention columns to measure probability drops. By measuring **Completeness** (answering correctly under $c_{\mathrm{Me}}$) and **Soundness** (abstaining under $c_{\mathrm{Mo}}$), the protocol yields a binary-channel mutual-information lower bound on groundedness called the **Conditional Explained Information Fraction ($\mathrm{EIF}_{\mathrm{cond}}$)** - without requiring human-labeled unanswerable training examples.

---

## Executive Summary

- **Zero-Label Refusal Works - but Hides a 1-Hop Shortcut:** Replicating AtMan-based M/A fine-tuning with zero human refusal labels (`skip_reject`) raises unmasked accuracy from **55.0% → 81.5%** and $\mathrm{EIF}_{\mathrm{cond}}$ from **0.242 → 0.598** on our 200-example mixed validation set (whereas vanilla SFT collapses refusal soundness to **0.0%**). However, on 2-hop HotpotQA queries, deleting *only* the **bridge fact** (while leaving the answer sentence intact) causes standard M/A refusal soundness to collapse from **84.7% → 3.3%**.
- **Partial-Proof Regularization Restores Multi-Hop Verification:** Adding a bridge-masked Morgana view ($c_{\mathrm{Mo,bridge}}$) during training raises Bridge-Deletion Soundness more than **13×** (**3.3% → 44.7%** unsupervised; **42.0%** oracle) and triples AtMan's attribution to bridge sentences (**+0.029 → +0.092**). At the 1B parameter scale, this stricter proof verification comes with a trade-off against conservative over-abstention on unmasked inputs.
- **1-Pass Middle-Layer Attention Outperforms $(M+1)$-Pass AtMan:** Aggregating query-to-context attention weights across middle transformer layers (`Layers 6–10`, `attn_1pass`) beats $(M+1)$-pass AtMan on supporting-fact AUROC (**0.863 vs. 0.767**), distractor ranking error (**25.5% vs. 36.7%**), and 2-hop Merlin groundedness (**86.7% vs. 76.7%**; **88.0% vs. 61.3%** on the base model) at **2.4× lower prover latency**. Training Arthur with `attn_1pass` cuts step time by **37.5%** (**15.60 s → 9.75 s/step**) while reaching **90.0% unmasked accuracy**, **99.3% Morgana soundness**, and **$\mathrm{EIF}_{\mathrm{cond}} = 0.638$**.


Evaluated on $n = 150$ held-out **answerable 2-hop HotpotQA** validation passages (guaranteed to contain both an `answer_fact` and a `bridge_fact`; [`Llama-3.2-1B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), relative mask ratio $x = 0.6$, trained with [LoRA](https://arxiv.org/abs/2106.09685) and zero human refusal annotations):

| Model Variant | Prover Cost | Step Time | Unmasked Acc. | Answer-Del. Soundness | Bridge-Del. Soundness | Completeness ($c_{\mathrm{Me}}$) | Soundness ($c_{\mathrm{Mo}}$) | $\mathrm{EIF}_{\mathrm{cond}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Llama-3.2-1B-Instruct`)** |  -  |  -  | 51.3% | 53.3% | 43.3% | 81.3% | 68.0% | 0.201 |
| **M/A (AtMan)** | $M+1$ passes | 15.60 s | 89.3% | 26.0% | 3.3% | **88.7%** | 84.7% | 0.436 |
| **M/A + Partial-Proof (Unsup.)** | $M+1$ passes | 15.80 s | 68.0% | **53.3%** | **44.7%** | 79.3% | 92.0% | 0.431 |
| **M/A + Bridge-Mask (Oracle)** | $M+1$ passes | 15.60 s | 76.0% | 48.7% | 42.0% | 80.0% | 92.0% | 0.438 |
| **M/A (1-Pass Mass-Mean SAP)** | 1 pass | **9.68 s** | 89.3% | 14.0% | 4.7% | 72.0% | 90.0% | 0.338 |
| **M/A (1-Pass Attention)** | 1 pass | 9.75 s | **90.0%** | 14.7% | 2.7% | 82.7% | **99.3%** | **0.638** |

> **Methodological Notes:**
> 1. **Validation Splits:** Section 1 replication numbers (**81.5%** accuracy, **0.598** $\mathrm{EIF}_{\mathrm{cond}}$) are evaluated on a **200-example mixed split** (150 answerable + 50 synthetic unanswerable). The table above evaluates exclusively on the **150-example answerable 2-hop subset** so that surgical Answer-Deletion and Bridge-Deletion ablations are well-defined on every passage.
> 2. **Paired-Prover Evaluation:** Completeness ($c_{\mathrm{Me}}$), Soundness ($c_{\mathrm{Mo}}$), and $\mathrm{EIF}_{\mathrm{cond}}$ are evaluated under each model's paired prover (`atman_mpass` for AtMan models, `attn_1pass` for Attention models). Because `attn_1pass` is a more accurate Morgana prover, it leaves fewer supporting facts unmasked in $c_{\mathrm{Mo}}$ - legitimately tightening the certified $\mathrm{EIF}_{\mathrm{cond}}$ bound (**0.638**) - even though single-sentence surgical refusal (`Answer-Del.` / `Bridge-Del.`) remains low without explicit partial-proof regularization.

---

## Key Findings

### 1. Core Merlin–Arthur Replication & Zero-Shot Refusal Emergence

We format the `distractor` split of [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) ([Yang et al., 2018](https://arxiv.org/abs/1809.09600)) into a 5-option multiple-choice RAG benchmark (`A–D`: ground-truth answer + 3 entity/noun-phrase distractors mined from the retrieved context; `E`: structured abstention). To mirror the original AtMan implementation without modifying model architecture, `src/atman.py` constructs explicit 4D additive causal attention masks that set suppressed sentence key columns to $-\infty$ for all subsequent queries while preserving intra-sentence self-attention to prevent softmax NaNs.

On the 200-example mixed validation split (75% answerable, 25% synthetic unanswerable):
- **Vanilla LoRA SFT** pushes completeness to **98.7%–99.3%**, but collapses refusal soundness to **0.0%** - even on the `Full Dataset` split containing 25% explicit refusal targets (single-token LoRA SFT rapidly overfits the 75/25 class imbalance and suppresses the prior on `E`).
- **M/A (AtMan, Skip Reject)** sees *zero* unanswerable training labels, yet learns to answer on $c$ and $c_{\mathrm{Me}}$ and abstain on $c_{\mathrm{Mo}}$, lifting unmasked accuracy from **55.0% → 81.5%** and $\mathrm{EIF}_{\mathrm{cond}}$ from **0.242 → 0.598**.

![Merlin-Arthur Replication and 1-Hop Shortcut Exposure](assets/figures/fig1_replication_and_shortcut.png)

### 2. Exposing & Mitigating 1-Hop Compositional Shortcutting

HotpotQA questions require chaining two supporting facts: a **bridge fact** linking the question to an intermediate entity, and an **answer fact** stating the final answer. Because sentence-level AtMan scores each sentence via single-sentence leave-one-out deletion $\Delta P(a_{\mathrm{true}})$, a model that shortcuts by matching candidate options `A–D` directly against `answer_fact` produces a **12× attribution gap**: mean AtMan attribution is **+0.365** on `answer_fact` vs. just **+0.029** on `bridge_fact`.

As a result, standard Morgana ($x = 0.6$) almost always deletes `answer_fact` along with 60% of the prompt, so Arthur rarely encounters a broken multi-hop chain where `answer_fact` is still visible. When we surgically mask *only* `bridge_fact` at test time, `M/A (AtMan)` hallucinates an answer on **96.7%** of broken chains (**3.3%** refusal soundness). Even masking *only* `answer_fact` yields just **26.0%** refusal (compared to **84.7%** when 60% of the prompt is masked), indicating partial reliance on context-volume cues.

To mitigate this, we add a 4th refusal term (`c_Mo_bridge`) using an unsupervised lexical-overlap bridge detector (`find_bridge_sentence` in `src/atman.py`, achieving **28.7%** Top-1 and **37.3%** Top-2 recall across ~40 sentences - roughly 11× random chance) alongside an oracle upper bound:
- **Bridge-Deletion Soundness** increases >13× (**3.3% → 44.7%** unsupervised; **42.0%** oracle).
- **Answer-Deletion Soundness** roughly doubles (**26.0% → 53.3%** unsupervised; **48.7%** oracle).
- **Internal AtMan Bridge Attribution** doubles under unsupervised regularization (**+0.029 → +0.058**) and triples under oracle masks (**+0.092**).

![Multi-Hop Partial-Proof Regularization](assets/figures/fig2_multihop_fix.png)

### 3. 1-Pass Middle-Layer Attention vs. $(M+1)$-Pass AtMan

Online AtMan requires $M+1 \approx 41$ forward passes per training example, making it the primary compute bottleneck during post-training. Benchmarking single-pass internal provers (`src/sap_prover.py`) shows that even when output logits shortcut on `answer_fact`, middle-layer attention heads (`Layers 6–10`, `attn_1pass`) route query and option representations across *both* hops in a single forward pass:

- **Prover Retrieval Quality:** `attn_1pass` outperforms $(M+1)$-pass AtMan on supporting-fact AUROC (**0.863 vs. 0.767**), bridge retention inside $c_{\mathrm{Me}}$ (**93.3% vs. 84.0%**), 2-hop Merlin groundedness (**86.7% vs. 76.7%**; **88.0% vs. 61.3%** on the base model), and distractor-beats-support error (**25.5% vs. 36.7%**), while reducing prover latency from **1741 ms → 726 ms/example** (**2.4× faster**).
- **End-to-End M/A Training:** Swapping AtMan for `attn_1pass` during LoRA training cuts wall-clock step time by **37.5%** (**15.60 s → 9.75 s/step**) and yields the highest **Unmasked Accuracy (90.0%)**, **Morgana Soundness (99.3%)**, and **$\mathrm{EIF}_{\mathrm{cond}}$ (0.638)**.

![Prover Attribution Benchmark](assets/figures/fig3_prover_benchmark.png)

![Training Speed vs EIF Frontier](assets/figures/fig4_pareto_master.png)

### 4. Falsified Hypotheses & Negative Results

Three theoretically motivated hypotheses were tested and empirically falsified - each clarifying the actual mechanics of transformer-based provers:

1. **Stylistic Nuisance Suppressors (`results/suppressor_test.json`):** Motivated by linear decoding theory ([Haufe et al., 2014](https://doi.org/10.1016/j.neuroimage.2013.10.067)), we tested whether perturbation AtMan violates the Statistical Association Property (SAP) by attributing importance to a strict suppressor ($X_2 \perp\!\!\!\perp Y$). We sampled an independent nuisance variable $d \sim \mathrm{Bernoulli}(0.5)$ ($d \perp\!\!\!\perp Y$) and prepended an epistemic hedging clause (`"According to an unverified preliminary draft, "`) to both `answer_fact` ($X_1$) and a random distractor ($X_2$) when $d = 1$. Zero-shot AtMan showed no significant preference for $X_2$ over length-matched unmodified controls $X_{\mathrm{ctrl}}$ (paired Wilcoxon $p = 0.308$). After 60 adaptation steps on $d$-perturbed passages, mean $\Delta P(X_2)$ shrank to **+0.0045** (vs. **+0.3541** on $X_1$) and $P(\text{AtMan}(X_2) > \text{AtMan}(X_1))$ remained flat at **12.2%**. Unlike linear backward models that subtract correlated sensor noise, transformer attention attends directly to entity-predicate spans inside $X_1$.
2. **Static Residual Mass-Mean Probing (`sap_mass_mean_1pass`):** Fitting a Haufe-compliant difference-in-means probe $w_{\mathrm{sap}} = \mathrm{norm}(\mu_{\mathrm{supp}} - \mu_{\mathrm{dist}})$ (analogous to mass-mean probing in [Marks & Tegmark, 2024](https://arxiv.org/abs/2310.06824)) on Layer-8 sentence features runs in **493 ms/example** and achieves **0.726** global AUROC, but only **17.3%** Top-2 answer recall. Static residual directions struggle to capture dynamic query-to-entity matching, and under HotpotQA's ~19:1 distractor-to-support imbalance, the upper tail of ~38 distractors routinely crowds out the top-2 slots.
3. **Causal Attention Sink Subtraction (`c_attn_1pass`):** Subtracting context-to-sentence baseline attention from `attn_1pass` dropped AUROC from **0.863 → 0.643** (2-hop groundedness **42.7%**). In a causal decoder, lower-triangular masking means early paragraph-opening entity sentences receive backward attention from all subsequent coreferent sentences; subtracting this decaying positional baseline disproportionately penalizes early supporting facts.

---

## Upcoming Work & Future Directions

This repository currently focuses on `Llama-3.2-1B-Instruct` on multiple-choice HotpotQA so experiments remain fast and reproducible on local hardware (Apple M4 Pro). Planned extensions fall into two tracks:

### Model & Dataset Expansion
- **Larger Backbones & Model Families:** Replicate the 1-hop shortcut audit and 1-pass attention speedup on larger, stronger reasoning models - specifically [`Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and the Qwen2.5 family up to [`Qwen2.5-32B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct) - to test whether higher verifier capacity resolves the accuracy vs. bridge-deletion refusal trade-off seen at 1B scale.
- **Single-Hop Adversarial Refusal Benchmarks:** Add [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) ([Rajpurkar et al., 2018](https://arxiv.org/abs/1806.03822)) to benchmark against human-authored adversarial unanswerable questions (50/50 balance) rather than synthetic sentence deletion alone.

### Technical & Theoretical Extensions
- **Cross-Prover Evaluation Matrix:** Evaluate every trained Arthur checkpoint against *all* provers (e.g., evaluating `M/A (1-Pass Attention)` under `AtMan` and vice versa) to cleanly separate prover quality from generator grounding.
- **Mitigating Boundary Recency Bias in `attn_1pass`:** Qualitative inspection in `notebooks/analysis.ipynb` reveals that `attn_1pass` occasionally assigns high weight to the final context sentence due to causal recency bias right before the question tokens. Testing **head-selective retrieval heads** or position-debiased attention aggregation (without breaking causal symmetry) should further boost Top-2 precision.
- **Open-Ended Generation via GRPO:** Move beyond the 5-option multiple-choice action space to free-form RAG generation using **Group Relative Policy Optimization (GRPO)** ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)), rewarding verifiable claim-level grounding and explicit identification of missing reasoning hops before abstaining.
- **1-Pass Retriever Co-Training:** Use `attn_1pass` Merlin/Morgana certificates to train the retrieval encoder (analogous to Figure 6 of [arXiv:2512.11614](https://arxiv.org/abs/2512.11614)) without incurring AtMan's $O(M)$ online overhead.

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

Requires Python $\ge 3.11$ and [`uv`](https://docs.astral.sh/uv/). Runs out-of-the-box on Apple Silicon (`mps`) or CUDA GPUs; requires Hugging Face access to [`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct).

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

Because `1-Pass Attention` eliminates the $O(M)$ perturbation bottleneck, M/A post-training scales cleanly to 8B–70B models (such as [`meta-llama/Llama-3.1-70B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct)) using PyTorch FSDP (`FULL_SHARD`, `bf16`) via [Hugging Face Accelerate](https://huggingface.co/docs/accelerate/):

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

## References

* **Merlin–Arthur Protocols:** *Bounding Hallucinations: Merlin-Arthur Protocols for Mutual-Information Bounds in Language Models* ([arXiv:2512.11614](https://arxiv.org/abs/2512.11614)).
* **AtMan Explainer:** Deiseroth et al., *AtMan: Understanding Transformer Predictions Through Memory Efficient Attention Manipulation* ([arXiv:2301.08110](https://arxiv.org/abs/2301.08110)).
* **HotpotQA:** Yang et al., *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*, EMNLP 2018 ([arXiv:1809.09600](https://arxiv.org/abs/1809.09600) | [Dataset](https://huggingface.co/datasets/hotpotqa/hotpot_qa)).
* **SQuAD 2.0:** Rajpurkar et al., *Know What You Don't Know: Unanswerable Questions for SQuAD*, ACL 2018 ([arXiv:1806.03822](https://arxiv.org/abs/1806.03822) | [Dataset](https://huggingface.co/datasets/rajpurkar/squad_v2)).
* **Activation Patterns & Suppressors:** Haufe et al., *On the interpretation of weight vectors of linear models in multivariate neuroimaging*, NeuroImage 2014 ([DOI:10.1016/j.neuroimage.2013.10.067](https://doi.org/10.1016/j.neuroimage.2013.10.067)).
* **Mass-Mean Probing:** Marks & Tegmark, *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets*, COLM 2024 ([arXiv:2310.06824](https://arxiv.org/abs/2310.06824)).
* **LoRA:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022 ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)).
* **GRPO:** Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)).
