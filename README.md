<div align="center">

# Cross-Modal Image-Text Retrieval with Pretrained Vision-Language Models

*Contrastive Pretraining Mechanisms · Embedding Geometry & Hubness Diagnostics · Training-Free Reranking · Compositional Limits*

<p>
  <img src="https://img.shields.io/badge/Python-3.12-0F172A?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.15-1E3A5F?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.15" />
  <img src="https://img.shields.io/badge/OpenCLIP-4.2.2-1E3A5F?style=flat-square" alt="OpenCLIP 4.2.2" />
  <img src="https://img.shields.io/badge/Tests-18%2F18%20passing-0F766E?style=flat-square" alt="18/18 tests passing" />
  <img src="https://img.shields.io/badge/CityU%20HK-CS5489%20%C2%B7%20Group%20100-334155?style=flat-square" alt="CS5489 Group 100" />
</p>

**Benyi Chen** · **Muyao Yan** · **Jianheng Qiao**  
*Department of Computer Science, City University of Hong Kong (2026/27 Semester A)*

<p>
  <a href="#key-findings">Key Findings</a> ·
  <a href="#benchmark-results">Benchmark Results</a> ·
  <a href="#visual-diagnostics">Visual Diagnostics</a> ·
  <a href="#anti-leakage-protocol">Protocol</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="#setup--dataset-preparation">Setup</a> ·
  <a href="#reproduction-pipeline">Reproduction</a> ·
  <a href="#interactive-cli">CLI</a> ·
  <a href="#references">References</a>
</p>

</div>

---

<p align="center">
  <img src="reports/figures/final_test_model_method_comparison.png" width="96%" alt="Held-out COCO 1K Test model and method comparison across CLIP RN50, CLIP ViT-B/32, NegCLIP-lite, and SigLIP ViT-B/16" />
</p>
<p align="center">
  <sub><b>Figure 1.</b> One-shot held-out COCO <code>val2017</code> test performance (1,000 images / 5,002 captions) across frozen dual encoders, dev-fitted ZCA alignment, training-free hubness reranking (CSLS &amp; Dual-Softmax), and Phase 2 lightweight adaptation (NegCLIP-lite).</sub>
</p>

## Key Findings

This repository provides a fully reproducible, strictly leakage-free mechanistic study of bidirectional cross-modal retrieval (**Text-to-Image / T2I** and **Image-to-Text / I2T**) over pretrained vision-language representation spaces—without training a foundation model from scratch.

| Metric | Result | Takeaway |
| :--- | :---: | :--- |
| **Best Held-Out Mean R@1** | **`80.44%`** | `SigLIP ViT-B/16 + Dual-Softmax` (`71.47%` T2I / `89.40%` I2T, `+5.23 pp` over cosine) |
| **Top-10 Hub Reduction** | **`−73%`** | Training-free `Dual-Softmax` cuts CLIP ViT-B/32 Max Hub `407 → 110` (skew `2.15 → −0.04`) |
| **Hard-Negative Discrimination** | **`+22.43 pp`** | `NegCLIP-lite` (4.51% / 6.83M params) lifts held-out synthetic accuracy `65.59% → 88.02%` |
| **400-Group Winoground Ceiling** | **`7.25–10.25%`** | All 9 evaluated dual-encoder configurations trail the `16.67%` random Group Score baseline |

> [!NOTE]
> **Actionable ML Hierarchy.** Across three distinct pretrained backbones and contrastive losses—OpenAI `CLIP ViT-B/32` (ViT + Softmax InfoNCE), `CLIP RN50` (CNN + Softmax InfoNCE), and `SigLIP ViT-B/16` (ViT + pairwise Sigmoid)—our evidence establishes four core conclusions:
> 1. **Fix similarity-graph geometry before retraining:** Training-free **Dual-Softmax (`prior_weighted`)** delivers statistically significant gains of **`+5.23` to `+8.39 pp`** Mean R@1 across all three models, whereas simple `"a photo of "` prompt prefixing shows no statistically significant gain on natural captions (all 95% CIs span zero).
> 2. **Global ZCA alignment trades I2T for T2I:** Dev-fitted `ModalityAligner` collapses the centroid $L_2$ Modality Gap (`0.811 → 0.043`) but induces directional asymmetry on CLIP ViT-B/32 (`+1.62 pp` T2I vs. `−4.20 pp` I2T), confirming that bipartite graph reranking outperforms global manifold whitening.
> 3. **Center modalities before aggressive PCA compression:** Naive stacked PCA suffers an origin-shift collapse due to the 5:1 caption-to-image ratio and Modality Gap (`29.7%` I2T at 256d); `Modality-Centered PCA` eliminates this collapse and leads at `8×/16×` compression (`64d/32d`).
> 4. **In-domain hard-negative gains do not break the Winoground ceiling:** `NegCLIP-lite` stacks additively with Dual-Softmax on COCO (`69.51%` Mean R@1) but yields a non-significant `+0.50 pp` shift on 400-group Winoground, motivating a two-stage **`SigLIP + Dual-Softmax` recall → cross-attention VLM reranker** architecture for fine-grained compositional queries.

---

## Benchmark Results

Evaluated in a single frozen pass on our deterministic **custom COCO `val2017` 1K held-out split** (`3,000 train / 1,000 dev / 1,000 test`, protocol `coco2017-custom-3k-train-1k-dev-1k-test-v2`—explicitly distinct from Karpathy 5K) and the full **400 official Winoground groups** (strict evaluation-only). Complete machine-generated tables and figure indices live in [reports/RESULTS_SUMMARY.md](reports/RESULTS_SUMMARY.md) and [reports/supplementary_stats.json](reports/supplementary_stats.json).

| Model & Method | COCO T2I R@1 | COCO I2T R@1 | COCO Mean R@1 | Δ Mean R@1 (10k 95% CI) | Winoground T / I / **Group** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CLIP ViT-B/32` (`raw`, E0) | 49.70% | 69.90% | 59.80% | *ref* | 31.25% / 11.00% / **8.75%** |
| `CLIP ViT-B/32` (`photo_prefix`, E1) | 49.94% | 71.50% | 60.72% | `+0.92 pp` `[-0.20, +2.03]` | 29.50% / 12.00% / **8.50%** |
| `CLIP ViT-B/32 + ModalityAligner` (dev-fit, E3) | 51.56% | 67.30% | 59.43% | `−1.29 pp` `[-2.64, +0.06]` | 28.75% / 13.00% / **8.00%** |
| `CLIP ViT-B/32 + CSLS` (`k=5`, E4a) | 57.14% | 76.80% | **66.97%** | **`+6.25 pp`** `[+5.13, +7.42]` | *gallery-level; N/A* |
| `CLIP ViT-B/32 + Dual-Softmax` (`τ=0.02`, E4b) | 59.42% | 78.30% | **68.86%** | **`+8.14 pp`** `[+6.79, +9.53]` | *gallery-level; N/A* |
| `CLIP RN50` (`photo_prefix` → `+Dual-Softmax`) | 48.60% → 59.38% | 71.10% → 77.10% | 59.85% → **68.24%** | **`+8.39 pp`** `[+6.99, +9.81]` | 26.50% / 11.50% / **7.25%** *(prefix cosine)* |
| `SigLIP ViT-B/16` (`photo_prefix` → `+Dual-Softmax`) | 66.71% → **71.47%** | 83.70% → **89.40%** | 75.21% → **80.44%** | **`+5.23 pp`** `[+4.12, +6.35]` | 34.00% / 15.00% / **10.25%** *(prefix cosine)* |
| `NegCLIP-lite` Cosine (Phase 2 `cfg1` ep3, E5) | 53.46% | 71.20% | **62.33%** | **`+1.61 pp`** `[+0.44, +2.75]` | 28.50% / 13.00% / **9.00%** |
| `NegCLIP-lite + Dual-Softmax` (E5 + E4b) | 60.62% | 78.40% | **69.51%** | **`+0.65 pp`** `[+0.05, +1.26]` *(vs. E4b)* | *gallery-level; N/A* |

<sub>*Random Winoground reference: Text 25.00%, Image 25.00%, Group 16.67% (`4/24`). Held-out COCO synthetic hard-negative discrimination: Frozen CLIP `65.59%` → `NegCLIP-lite` **`88.02%` (`+22.43 pp`)**. All 95% CIs are computed via image-grouped paired bootstrap (`PCG64(5489)`, 10,000 resamples for joint Mean R@1).*</sub>

<details>
<summary><b>Expand Detailed 3-Way Dimensionality Reduction &amp; Modality Gap Diagnostics (Held-Out Test)</b></summary>

<br>

**3-Way Compression on `CLIP ViT-B/32` (Fitted Exclusively on `dev`, Unprojected 512d Baseline = `60.72%` Mean R@1):**

| Dimension (Ratio) | Naive Stacked PCA (T2I / I2T) | Uncentered SVD (T2I / I2T) | Modality-Centered PCA (T2I / I2T) |
| :--- | :---: | :---: | :---: |
| **256d (2×)** | 40.09% *(50.5 / 29.7)* | **58.48%** *(48.0 / 69.0)* | 57.23% *(49.6 / 64.9)* |
| **128d (4×)** | 34.21% *(45.2 / 23.2)* | 51.53% *(41.9 / 61.2)* | **52.64%** *(45.0 / 60.3)* |
| **64d (8×)** | 23.55% *(35.8 / 11.3)* | 34.48% *(28.5 / 40.5)* | **40.75%** *(35.6 / 45.9)* |
| **32d (16×)** | 14.36% *(22.0 / 6.7)* | 13.72% *(11.6 / 15.8)* | **24.94%** *(22.0 / 27.9)* |

- **Origin-shift diagnosis (dev 5-fold I2T R@1):** Unprojected 512d `88.00%` → Full-rank 512d Naive PCA `53.60%` → 256d Naive PCA `50.60%`, confirming that global mean-centering and re-normalization around a text-biased centroid drives most of the Naive PCA collapse before any dimension truncation occurs.
- **K-Means semantic clusters on dev (`CLIP ViT-B/32`, $K=8$, Silhouette `0.125`):** Cluster-level I2T R@1 spans `49.21%` (cluttered indoor/crowd scenes) to `81.2%–84.5%` (distinctive animals/sports/vehicles).

</details>

---

## Visual Diagnostics

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="reports/figures/dev_modality_gap_pca.png" alt="Modality Gap 2D PCA before and after alignment" />
      <p align="center"><sub><b>Modality Gap Geometry.</b> Pretrained CLIP separates vision and text into disjoint cones (centroid <i>L</i><sub>2</sub> gap 0.813 on dev). Mean-centering / ZCA closes the gap (0.037–0.043) but perturbs local visual neighborhoods needed by I2T.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="reports/figures/final_test_hubness_and_dimred.png" alt="Held-out Test T2I Hubness and 3-way DimRed" />
      <p align="center"><sub><b>Hubness &amp; Compression.</b> Dual-Softmax flattens the long-tail hubness curve near uniform expectation (Max Hub 407 → 110); Modality-Centered PCA prevents Naive PCA's origin-shift collapse and leads at 8×–16× compression.</sub></p>
    </td>
  </tr>
</table>

<p align="center">
  <img src="reports/figures/final_winoground_comparison.png" width="90%" alt="400-group Winoground overall scores and collapsed tag breakdown" />
</p>
<p align="center">
  <sub><b>Compositional Stress Test (400 Official Winoground Groups).</b> Even after lightweight hard-negative adaptation (<code>NegCLIP-lite</code>) or scaling to <code>SigLIP ViT-B/16</code>, late-fusion dual encoders remain below the 16.67% random Group Score reference—especially on <code>Relation</code> swaps (4.7%–7.7%).</sub>
</p>

---

## Anti-Leakage Protocol

```mermaid
flowchart LR
    A["COCO val2017 (5,000 imgs)"] -->|"PCG64(5489) · image_id disjoint"| B["Train: 3,000 imgs (Phase 2 NegCLIP-lite)"]
    A -->|"SHA-256 locked"| C["Dev: 1,000 imgs (5-Fold CV · ZCA · PCA · K-Means)"]
    A -->|"Held-out"| D["Test: 1,000 imgs (One-Shot Final Eval)"]
    B --> E["Freeze All Configs (configs/frozen_all.json)"]
    C --> E
    E -->|"Frozen Params Only"| D
    E -->|"Strict Eval-Only"| F["Winoground (400 Official Groups)"]
    D --> G["Paired Bootstrap CIs (1k & 10k) + Tables"]
    F --> G
```

Every feature transform (means, ZCA matrices, PCA/SVD bases, K-Means centroids), reranking hyperparameter (`CSLS k`, `Dual-Softmax τ` & mode), and Phase 2 checkpoint is fitted and selected exclusively on `train`/`dev`. Held-out `test` and Winoground run strictly once after configuration freeze.

---

## Repository Layout

```text
.
├── README.md                              # Project overview, benchmark summary & reproduction guide
├── pyproject.toml                         # Package metadata & pytest configuration
├── requirements.txt                       # Locked Python 3.12 dependency versions
├── configs/
│   ├── models.yaml                        # Pretrained model specs (CLIP ViT-B/32, RN50, SigLIP)
│   ├── frozen_phase1.json                 # Dev 5-fold CV frozen Phase 1 hyperparameters
│   ├── frozen_all.json                    # Complete frozen Phase 1 + Phase 2 configuration
│   └── splits/coco2017_split_ids.json     # Deterministic 3K/1K/1K image-ID manifests & SHA-256
├── src/vlm_retrieval/
│   ├── data.py                            # Manifest construction, validation & split-isolation guards
│   ├── model.py                           # Unified frozen VLM wrapper (open_clip) + truncation audit
│   ├── cache.py                           # Bit-exact embedding cache with manifest-hash checks
│   ├── retrieval.py                       # Exact float32 cosine similarity & deterministic tie-breaking
│   ├── metrics.py                         # Pure-function R@K, Winoground scorer & paired bootstrap CI
│   ├── features.py                        # ModalityAligner, 3-mode CrossModalPCA, Hubness & K-Means
│   ├── rerank.py                          # CSLS, Dual-Softmax & image-grouped 5-fold CV
│   ├── adapt.py                           # Phase 2 NegCLIP-lite hard-negative generator & adapter
│   ├── evaluate.py                        # Run-bundle provenance & metrics serialization
│   └── cli.py                             # Bidirectional CLI (encode / evaluate / search)
├── scripts/
│   ├── prepare_coco.py                    # Validate COCO val2017 & generate 3K/1K/1K JSONL manifests
│   ├── smoke_round1.py                    # 100-image 3-model feasibility smoke test
│   ├── run_round3_dev.py                  # Phase 1 dev baselines, 5-fold CV, diagnostics & figures
│   ├── run_round4_phase2.py               # Phase 2 NegCLIP-lite 3-config training & dev selection
│   ├── run_round5_final_eval.py           # One-shot held-out 1K test + 400-group Winoground + figures
│   ├── run_supplementary_stats.py         # 10,000x joint Mean R@1 CIs & dev full-rank Naive PCA check
│   ├── generate_report_tables.py          # Regenerate reports/RESULTS_SUMMARY.md from JSON artifacts
│   └── package_code_zip.py                # Build clean ProjectGroup_100_Code.zip submission archive
├── tests/                                 # 18 synthetic unit tests (zero external downloads needed)
└── reports/
    ├── RESULTS_SUMMARY.md                 # Complete auto-generated tables & figure index
    ├── dev_phase1_summary.json            # Full dev Phase 1 metrics & CV logs
    ├── dev_phase2_summary.json            # Full Phase 2 training logs & ablation metrics
    ├── final_test_summary.json            # Held-out test, bootstrap CIs & Winoground results
    ├── supplementary_stats.json           # 10,000x joint Mean R@1 CIs & dev 5-fold full-rank PCA
    ├── stratified_case_analysis.json      # Seed-5489 stratified T2I, I2T & Winoground cases
    └── figures/                           # 9 publication-ready Matplotlib PNG figures
```

---

## Setup & Dataset Preparation

Large datasets and model weights are excluded from Git and Code ZIP archives.

### 1. Environment Installation (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Download Datasets

**A. Official COCO `val2017` (Public, ~1.0 GB total)**
- Images (`val2017.zip`): `http://images.cocodataset.org/zips/val2017.zip`
- Annotations (`annotations_trainval2017.zip`): `http://images.cocodataset.org/annotations/annotations_trainval2017.zip`

```bash
mkdir -p data/raw/coco
curl -fL -o data/raw/coco/val2017.zip http://images.cocodataset.org/zips/val2017.zip
curl -fL -o data/raw/coco/annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q data/raw/coco/val2017.zip -d data/raw/coco
unzip -q data/raw/coco/annotations_trainval2017.zip "annotations/captions_val2017.json" -d data/raw/coco
```

Expected local paths:
- `data/raw/coco/val2017/*.jpg` (5,000 images)
- `data/raw/coco/annotations/captions_val2017.json`

**B. Official Winoground (Gated HuggingFace Dataset, 400 groups)**
- Dataset page: `https://huggingface.co/datasets/facebook/winoground`
- Accept the dataset terms on HuggingFace and authenticate locally before running Round 5:

```bash
hf auth login
```

Pretrained model checkpoints (`CLIP ViT-B-32`, `CLIP RN50`, `ViT-B-16-SigLIP`) download automatically via `open-clip-torch` into the local HuggingFace cache on first run.

---

## Reproduction Pipeline

### 1. Run Synthetic Anti-Leakage Unit Tests (No Dataset Required)

```bash
pytest -v
```

Verifies multi-positive I2T ranking, deterministic tie-breaking, chunked consistency, split-leakage rejection, exact 24-permutation Winoground random baseline (`25% / 25% / 16.67%`), CSLS & Dual-Softmax hubness rescue, dev-only fitting guards, Phase 2 hard-negative/loss behavior, and standalone non-git report table regeneration (**18/18 tests passing**).

### 2. Build Deterministic 3K / 1K / 1K COCO Manifests

```bash
python scripts/prepare_coco.py
```

Generates `data/manifests/coco2017/{train,dev,test,smoke_dev100}_{images,captions}.jsonl` deterministically with `PCG64(5489)` (`coco2017-custom-3k-train-1k-dev-1k-test-v2`) and records SHA-256 checksums in [configs/splits/coco2017_split_ids.json](configs/splits/coco2017_split_ids.json).

### 3. Run End-to-End Experiments & Regenerate Summary Tables

```bash
# Optional 100-image feasibility smoke across all 3 backbones
python scripts/smoke_round1.py

# Phase 1: 1K dev encoding, baselines, 5-fold CV tuning, DimRed/K-Means/Hubness diagnostics
python scripts/run_round3_dev.py

# Phase 2: NegCLIP-lite 3-config adaptation on 3K train, dev selection & config freeze
python scripts/run_round4_phase2.py

# One-shot held-out 1K test + 400-group Winoground + 1,000x paired bootstrap CI + figures
python scripts/run_round5_final_eval.py

# Post-hoc 10,000x joint Mean R@1 paired bootstrap CIs & dev 5-fold full-rank Naive PCA check
python scripts/run_supplementary_stats.py

# Regenerate reports/RESULTS_SUMMARY.md directly from JSON artifacts
python scripts/generate_report_tables.py
```

### 4. Package Clean Code Submission Archive

```bash
python scripts/package_code_zip.py --group 100
```

---

## Interactive CLI

```bash
# 1. Encode a split into the manifest-verified embedding cache
python -m vlm_retrieval.cli encode --model clip_vit_b32 --split dev --policy photo_prefix

# 2. Evaluate cached embeddings with Dual-Softmax reranking
python -m vlm_retrieval.cli evaluate --model clip_vit_b32 --split dev --policy photo_prefix \
  --rerank dual_softmax --ds-temp 0.02 --ds-mode prior_weighted

# 3. Text-to-Image (T2I) retrieval
python -m vlm_retrieval.cli search --model clip_vit_b32 --split dev --policy photo_prefix \
  --text "a baseball player swinging a bat on a field" --top-k 5

# 4. Image-to-Text (I2T) retrieval by image_id
python -m vlm_retrieval.cli search --model clip_vit_b32 --split dev --policy photo_prefix \
  --image-id 000000000872 --top-k 5
```

---

## References

- **Artifacts:** [reports/RESULTS_SUMMARY.md](reports/RESULTS_SUMMARY.md) · [reports/supplementary_stats.json](reports/supplementary_stats.json) · [configs/frozen_all.json](configs/frozen_all.json) · [configs/splits/coco2017_split_ids.json](configs/splits/coco2017_split_ids.json)
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Zhai et al. (2023). *Sigmoid Loss for Language Image Pre-Training (SigLIP)*. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
- Thrush et al. (2022). *Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality*. [arXiv:2204.03162](https://arxiv.org/abs/2204.03162)
- Conneau et al. (2018). *Word Translation Without Parallel Data (CSLS)*. [arXiv:1710.04087](https://arxiv.org/abs/1710.04087)
- Cheng et al. (2021). *Improving Video-Text Retrieval by Multi-Stream Corpus Alignment and Dual Softmax Loss*. [arXiv:2109.04290](https://arxiv.org/abs/2109.04290)
- Liang et al. (2022). *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*. [arXiv:2203.02053](https://arxiv.org/abs/2203.02053)
- Yuksekgonul et al. (2023). *When and Why Vision-Language Models Behave Like Bags-of-Words, and What to Do About It? (NegCLIP)*. [arXiv:2210.01936](https://arxiv.org/abs/2210.01936)
