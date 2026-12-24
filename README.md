# PersuaSort — Persuasive Image Ranking using Vision-Language Models

[![Hugging Face Model](https://img.shields.io/badge/HF%20Adapter-persuasort--qwen--adapter-yellow)](https://huggingface.co/paridhidchoudhary/persuasort-qwen-adapter)
[![Hugging Face Dataset](https://img.shields.io/badge/HF%20Dataset-persuasort--dataset-blue)](https://huggingface.co/datasets/paridhidchoudhary/persuasort-dataset)
[![Base Benchmark](https://img.shields.io/badge/Base%20Benchmark-VISMIN-lightgrey)](https://arxiv.org/pdf/2407.16772)

**PersuaSort** studies how minimal visual edits alter product persuasiveness across e-commerce categories and trains a ranking-aware Vision-Language Model (`Qwen2.5-VL-7B-Instruct` + LoRA + vision-token MLP score head) that outputs both calibrated persuasion rankings and natural-language justifications. Developed as an M.Tech Thesis at **IIT Kharagpur** (Aug 2025 – May 2026).

- **LoRA Adapter & Score Head:** [huggingface.co/paridhidchoudhary/persuasort-qwen-adapter](https://huggingface.co/paridhidchoudhary/persuasort-qwen-adapter)
- **Benchmark Dataset:** [huggingface.co/datasets/paridhidchoudhary/persuasort-dataset](https://huggingface.co/datasets/paridhidchoudhary/persuasort-dataset)

---

## Motivation & Problem Formulation

Given a group of minimal-edit product images $\{I_1, I_2, \dots, I_k\}$ ($2 \le k \le 4$) for a target product category $c$, the task is to:
1. Assign a calibrated persuasion score $s_i \in [0, 1]$ to each image $I_i$ and recover the human-preferred ranking $\pi$.
2. Generate a grounded textual justification explaining why specific visual details (context, accessories, framing, clutter) make one variant more persuasive than another.

Generic Image Quality Assessment (IQA) models such as **NIMA** and **MUSIQ** correlate poorly with product persuasiveness ($\tau = -0.049$ and $\tau = 0.272$, respectively), because persuasiveness depends on semantic product context and value proposition rather than low-level sharpness or aesthetic appeal alone.

---

## Architecture & Training Method

```text
  Product Image Group (k <= 4, max side 256px) + Category Prompt
                              |
                              v
     unsloth/Qwen2.5-VL-7B-Instruct (4-bit NF4 + LoRA r=16, alpha=32)
                              |
        Hidden states strictly between <|vision_start|> .. <|vision_end|>
                              |
                              v
        [mean_pool ; max_pool]  (2 * hidden_size per image)
                              |
                              v
     MLP Score Head: Linear -> LayerNorm -> GELU -> Dropout(0.1) -> Linear -> Sigmoid
                              |
                              v
        Per-image scores s_i in [0, 1]  --->  Ranking pi + VLM Justifications
```

- **Base VLM:** `unsloth/Qwen2.5-VL-7B-Instruct` in 4-bit quantization (`max_seq_length=2048`, Unsloth gradient checkpointing, images resized to max side `256px`).
- **Two-Phase Training (`scripts/model_training_scorehead_only_lora.py`):**
  - **Phase 1:** Warm-start the MLP score head with the backbone frozen (`r=4` LoRA).
  - **Phase 2 (Final Model):** Unfreeze LoRA (`r=16`, $\alpha=32$, `dropout=0.05`, targeting `q_proj`, `v_proj`) and train jointly with the warm-started MLP score head using ranking loss only (preventing language-modeling loss interference).
- **Combined Ranking Loss:**
  $$\mathcal{L} = 0.3\,\mathcal{L}_{\text{ListNet}} + 0.2\,\mathcal{L}_{\text{PairwiseMargin}}(m=0.02) + 0.5\,\mathcal{L}_{\text{MSE}}$$
  computed against min-max globally normalized human ground-truth scores.
- **Optimization:** AdamW with differential learning rates (`1e-5` LoRA, `3e-5` score head), cosine schedule (`warmup_ratio=0.1`), 5 epochs, batch size 1 with `gradient_accumulation_steps=4`, `seed=50`.
- **Explanations:** At evaluation time (`scripts/model_eval_scorehead_and_justifications.py`), the model outputs both calibrated numerical rankings and natural-language persuasiveness justifications.

---

## PersuaSort Dataset

Built on top of **VISMIN** ([arXiv:2407.16772](https://arxiv.org/pdf/2407.16772)), which pairs original images with minimal visual edits, across **12 product categories** (4 super-categories):

| Super-Category | Product Categories |
|---|---|
| **Electronics** | Laptop, TV, Cell Phone, Remote |
| **Kitchen Appliances** | Microwave, Toaster, Refrigerator |
| **Luggage** | Suitcase, Handbag, Backpack |
| **Furniture** | Chair, Couch |

### Curation & Bias-Mitigation Pipeline
1. **Grouping (`scripts/subgroup_dataset_creation.py`):** Group each original image with all of its minimal-edit variants.
2. **Category Assignment (`scripts/vismin-dataset-org.py`):** Assign product categories via caption matching on original images.
3. **Benchmark Sampling (`scripts/Dataset_create_human_verification.py`):** Sample 50 groups per category for human-verified curation.
4. **Candidate Generation (`qwen_zeroshot.py`, `qwen-fewshot.py`, `pixtral_zeroshot.py`, `pixtral_few_shot.py`):** Generate persuasion scores (`1–100`), rankings, and explanations from **Qwen2.5-VL-7B** and **Pixtral-Large** in both zero-shot and few-shot settings (4 outputs per group).
5. **Human Preference & Bias Mitigation (`scripts/user_agreement_level.py`, `scripts/dataset_for_second_human_eval.py`):** Annotators select the best response (or author a human reference if none are satisfactory). Groups with $\le 50\%$ average agreement against the other 3 model responses are re-evaluated by two independent annotators.
6. **Splits:** Training/evaluation scripts filter to `MAX_IMAGES = 4`, drop all-tied ground-truth groups, and split `85/15` train/test (`random_state=48`) and `95/5` train/val:
   - **Held-out test set:** **78** total groups (**73** valid non-tied groups, `124` pairwise comparisons).
   - **5-fold cross-validation:** **488** valid groups (`97–98` groups per fold).

---

## Results & Analysis

### Main Benchmark — Held-Out Test Set (`n = 73` valid groups)

Sources: [`comprehensive_evaluation_results.json`](listwise_model_evaluation_scorehead_only_lora_ranking_with_explanations/comprehensive_evaluation_results.json), [`nima_summary.json`](nima_baseline_results/nima_summary.json), [`musiq_summary.json`](MUSIQ/musiq_baseline_results_2/musiq_summary.json).

| Model | Kendall's $\tau$ $\uparrow$ | Spearman's $\rho$ $\uparrow$ | Top-1 Acc $\uparrow$ | Rank Agreement $\uparrow$ | Norm. Ranking Loss $\downarrow$ |
|---|---:|---:|---:|---:|---:|
| **PersuaSort (Qwen2.5-VL-7B + LoRA Score Head)** | **0.671** | **0.685** | 79.5% | 77.5% | 0.169 |
| Pixtral-Large (Few-Shot) | 0.617 | 0.620 | **81.2%** | **78.6%** | **0.159** |
| Pixtral-Large (Zero-Shot) | 0.607 | 0.610 | **81.2%** | 78.1% | 0.171 |
| Qwen2.5-VL-7B (Zero-Shot) | 0.563 | 0.578 | 75.0% | 74.2% | 0.189 |
| Qwen2.5-VL-7B (Few-Shot) | 0.538 | 0.539 | 77.0% | 75.4% | 0.188 |
| MUSIQ (IQA Baseline) | 0.272 | 0.278 | 61.6% | 58.3% | 0.322 |
| NIMA (IQA Baseline) | -0.049 | -0.043 | 45.2% | 43.4% | 0.444 |

- Improves over base `Qwen2.5-VL-7B` by **+0.109 $\tau$** (zero-shot) / **+0.133 $\tau$** (few-shot) and **+4.5 pp** top-1 accuracy.
- Outperforms the much larger `Pixtral-Large` on overall ranking correlation (**+0.054 to +0.065 $\tau$**, **+0.065 to +0.075 $\rho$**).
- **Pairwise concordance** ([`score_distribution_summary.json`](experiment_results/score_distribution_summary.json)): **78.2%** (`97 / 124` concordant pairs, `26` discordant, `1` tied).

![Model Comparison Boxplots](listwise_model_evaluation_scorehead_only_lora_ranking_with_explanations/boxplots_with_musiq_nima.png)

### 5-Fold Cross-Validation (`n = 488` valid groups)

Source: [`experiment_results/cv_results.json`](experiment_results/cv_results.json).

| Metric | Mean $\pm$ Std | Fold Means (F1–F5) |
|---|---:|---|
| **Kendall's $\tau$** | **0.657 $\pm$ 0.026** | `0.639`, `0.616`, `0.681`, `0.667`, `0.682` |
| **Spearman's $\rho$** | **0.668 $\pm$ 0.030** | — |
| **Top-1 Accuracy** | **79.5% $\pm$ 0.9%** | — |
| **Rank Agreement** | **78.6% $\pm$ 1.4%** | — |
| **Norm. Ranking Loss** | **0.166 $\pm$ 0.011** | — |

![5-Fold Cross-Validation Results](experiment_results/cv_fold_results.png)

### Group-Size Sensitivity & Per-Category Breakdown

Source: [`experiment_results/group_size_analysis.json`](experiment_results/group_size_analysis.json).

| Group Size | $n$ (FT) | PersuaSort $\tau$ / Top-1 | Qwen ZS $\tau$ / Top-1 | Pixtral ZS $\tau$ / Top-1 |
|---|---:|---:|---:|---:|
| Pairwise (`n=2`) | 54 | **0.741 / 87.0%** | 0.547 / 77.4% | 0.608 / 80.4% |
| Triplet (`n=3`) | 14 | 0.548 / 71.4% | 0.589 / 55.6% | 0.513 / 76.9% |
| Quad (`n=4`) | 5 | 0.267 / 20.0% | 0.854 / 100.0% ($n=2$) | 0.837 / 100.0% |

PersuaSort is strongest on pairwise comparisons (`n=2`, 74% of the test set) and degrades on 4-image groups where the held-out sample size is small ($n=5$).

| ![Performance by Group Size](experiment_results/performance_by_group_size.png) | ![Pairwise Concordance](experiment_results/pairwise_concordance.png) |
|---|---|

<details>
<summary>Per-Category Held-Out Results (All 12 Categories)</summary>

| Category | Kendall's $\tau$ | Spearman's $\rho$ | Top-1 Acc | Rank Agreement | Norm. Ranking Loss |
|---|---:|---:|---:|---:|---:|
| **Toaster** | 1.000 | 1.000 | 100.0% | 100.0% | 0.000 |
| **Couch** | 0.933 | 0.950 | 90.0% | 93.3% | 0.047 |
| **Handbag** | 0.917 | 0.950 | 75.0% | 87.5% | 0.088 |
| **Backpack** | 0.857 | 0.857 | 100.0% | 90.5% | 0.106 |
| **TV** | 0.833 | 0.833 | 83.3% | 83.3% | 0.132 |
| **Laptop** | 0.778 | 0.833 | 66.7% | 77.8% | 0.157 |
| **Suitcase** | 0.570 | 0.542 | 60.0% | 60.0% | 0.296 |
| **Cell Phone** | 0.556 | 0.583 | 83.3% | 72.2% | 0.196 |
| **Remote** | 0.500 | 0.500 | 75.0% | 75.0% | 0.177 |
| **Microwave** | 0.417 | 0.450 | 75.0% | 62.5% | 0.265 |
| **Refrigerator** | 0.407 | 0.444 | 77.8% | 63.0% | 0.262 |
| **Chair** | 0.358 | 0.364 | 50.0% | 59.7% | 0.335 |

</details>

### Qualitative Sample (`toaster / group_ae5c79b2`)

From [`toaster_group_ae5c79b2_explanation.txt`](listwise_model_evaluation_scorehead_only_lora_ranking_with_explanations/explanations/toaster_group_ae5c79b2_explanation.txt):
- **Score Head Outputs:** `[0.7383, 0.7266]` → Predicted Ranking: `[0, 1]` | **Ground Truth:** `[85, 80]` → GT Ranking: `[0, 1]`
- **Model Justification:**
  > *"Both images effectively showcase the toaster, but Image 1 scores higher due to the inclusion of an additional item (the baking tray) that provides a broader perspective of the toaster's utility. This subtle detail enhances the persuasiveness by suggesting versatility, which can attract customers seeking multi-functional kitchen tools."*

---

## Training Iterations Explored

| Iteration | Description | Training Script(s) | Eval Script |
|---|---|---|---|
| Listwise | Direct listwise ranking fine-tuning | `scripts/paridhi_model_training_listwise.py` | `scripts/paridhi_model_eval_listwise.py` |
| Pairwise | Pairwise comparison fine-tuning | `scripts/paridhi_model_training_pairwise.py` | `scripts/model-eval-pairwise.py` |
| 2-Stage (LM → Ranking) | Stage 1 LM warmup, Stage 2 ranking loss | `scripts/train_stage1_lm.py`, `scripts/train_stage2_ranking.py` | `scripts/eval_stage2.py` |
| **Score Head + LoRA (`mean+max`) [Final]** | Warm-started MLP head + LoRA (`r=16`), ranking loss only | `scripts/model_training_scorehead_only_lora.py` | `scripts/model_eval_scorehead_and_justifications.py` |
| Score Head + LoRA (`attention`) | Attention-pooled vision token head | `scripts/model_training_scorehead_only_lora_attention_pooling.py` | `scripts/model_eval_scorehead_attnpool_with_explanations.py` |
| Score Head (Phase 1) + LM Loss (Phase 2) | Joint score head followed by LM phase | `scripts/model_training_scorehead_only_lora.py`, `scripts/model_training_lm_loss_phase2.py` | — |

---

## Repository Structure

```text
Image-Persuasiveness/
├── scripts/                                                    # Dataset curation, training iterations, eval, baselines, & analysis
│   ├── README.md                                               # Pipeline walkthrough & script index
│   └── Readme_Env.md                                           # Conda environment setup notes
├── experiment_results/                                         # 5-fold CV, group-size sensitivity, concordance & score-dist plots/JSONs
├── listwise_model_evaluation_scorehead_only_lora_ranking_with_explanations/
│   ├── comprehensive_evaluation_results.json                   # Held-out test metrics & per-category breakdown
│   ├── boxplots_with_musiq_nima.png                            # Main model comparison boxplot
│   └── explanations/                                           # Per-group qualitative justifications
├── MUSIQ/                                                      # MUSIQ IQA baseline scripts & summary
├── nima_baseline_results/                                      # NIMA IQA baseline outputs & summary
└── vismin_dataset/                                             # Processed VISMIN-based image groups
```

---

## Setup & Reproduction

### 1. Environments (from `scripts/Readme_Env.md`)

```bash
# Main training & evaluation environment
conda create -n qwen_finetune -y
conda activate qwen_finetune
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install unsloth transformers accelerate peft bitsandbytes datasets Pillow tqdm pandas scikit-learn
pip install "qwen-vl-utils[decord]==0.0.8"

# Separate environment for Groq / Mistral API baselines
conda create -n grok_mistral_env -y
conda activate grok_mistral_env
pip install groq mistralai
```

> **Note:** Several scripts under `scripts/` contain original workstation paths (e.g., `/home/debajyoti/...`) and placeholder `hf_xxxxxxxxxxxx` tokens. Update local data/output paths and export `HF_TOKEN` before running.

### 2. Training, Evaluation & Analysis

```bash
conda activate qwen_finetune

# Train final model (Phase 1 warm-start + Phase 2 LoRA + Score Head)
python scripts/model_training_scorehead_only_lora.py

# Evaluate on held-out test set & generate explanations
python scripts/model_eval_scorehead_and_justifications.py

# Run 5-fold CV, group-size sensitivity, score distribution, and statistical tests
python scripts/experiment2_final_crossvalidation.py
python scripts/experiment3_final_score_distribution.py
python scripts/experiment4_final_group_size.py
python scripts/statistical_tests_model_scorehead_only.py
```

---

## Limitations & Future Work

- **Larger group sizes (`n=4`):** Performance drops on 4-image groups (`0.267 τ` across `n=5` held-out test groups) due to limited quad-group training/test coverage compared to pairwise groups (`n=54`).
- **Score calibration:** The MLP score head outputs normalized `[0, 1]` scores via Sigmoid, while raw human annotations lie in `[0, 100]`; consequently, unscaled raw MSE is high even though normalized ranking loss (`0.169`) and rank correlations ($\tau = 0.671$, $\rho = 0.685$) are strong.
- **Domain coverage:** Currently evaluated on 12 VISMIN-derived e-commerce categories; scaling to broader product verticals and multi-attribute persuasion rubrics is left for future work.

---

## Authors & Citation

- **Paridhi D Choudhary** — Dual Degree (M.Tech Thesis), IIT Kharagpur
- **Advisor:** Prof. Koustav Rudra, IIT Kharagpur

```bibtex
@mastersthesis{choudhary2026persuasort,
  author  = {Choudhary, Paridhi D},
  title   = {PersuaSort: Persuasive Image Ranking using Vision-Language Models},
  school  = {Indian Institute of Technology Kharagpur},
  year    = {2026},
  note    = {Advisor: Prof. Koustav Rudra}
}
```
