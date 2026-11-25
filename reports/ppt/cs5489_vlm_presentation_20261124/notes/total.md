# 01_cover

[Speaker 1: Benyi Chen | 0:00–0:25]

Hello everyone, we are Group X — Benyi Chen, Muyao Yan, and Jianheng Qiao — presenting our CS5489 project on cross-modal retrieval and contrastive VLM diagnostics. Pretrained dual encoders reach 80.44% Mean Recall at 1 on COCO with zero-training reranking, yet still trail random chance on Winoground. I will cover objectives and protocol, Muyao will present geometry and reranking, and Jianheng will cover adaptation and compositional limits.

---

# 02_contrastive_principles

[Speaker 1: Benyi Chen | 0:25–0:55]

First, how do CLIP and SigLIP shape their shared hypersphere? CLIP minimizes symmetric InfoNCE across an N-by-N batch matrix, forcing every positive pair to compete globally via softmax. SigLIP replaces that with decoupled pairwise sigmoid loss using learnable temperature and bias, delivering a 14.5-point stronger zero-shot baseline on our COCO test split. Cosine search makes both fast retrievers, yet leaves three failure modes exposed: Modality Gap, Hubness, and compositional blindness.

---

# 03_protocol_datasets

[Speaker 1: Benyi Chen | 0:55–1:30]

To prevent leakage, we enforce a strict four-stage protocol. Using seed 5489 with SHA-256 locked manifests, we split COCO val2017 into disjoint images: 3,000 train for Phase 2 only, 1,000 dev for five-fold image-grouped cross-validation and all feature fitting, and 1,000 held-out test images. Every PCA basis, aligner, hyperparameter, and checkpoint is frozen on dev before a single evaluation on test and evaluation-only 400-group Winoground, verified by 1,000 paired bootstraps and 17 passing unit tests. Over to Muyao.

---

# 04_modality_gap

[Speaker 2: Muyao Yan | 1:30–2:00]

Thanks, Benyi. Our 2D PCA plot shows a stark Modality Gap: CLIP vision and text vectors sit in separate cones, with a held-out centroid L2 distance of 0.811, and 1.046 for SigLIP. Dev-fit ZCA alignment collapses that gap to 0.043, but reveals directional asymmetry: text-to-image rises 1.62%, while image-to-text drops 4.20% as global whitening distorts visual neighborhoods. K-Means clustering on dev also shows sports scenes lag at 49.2% versus 81 to 85% for food and indoor scenes.

---

# 05_hubness_dimred

[Speaker 2: Muyao Yan | 2:00–2:30]

Our held-out diagnostics pinpoint two fixable geometric bottlenecks. On the left, baseline CLIP suffers severe hubness: one hub image appears in 407 top-10 lists with skewness 2.15. CSLS penalizes local k-NN density, while Dual-Softmax normalizes both axes at temperature 0.02, cutting Max Hub by 73% to 110 and skewness to negative 0.04. On the right, naive stacked PCA collapses to 40.1% at 256d, whereas modality-centered PCA removes the gap axis first and leads at 64d and 32d.

---

# 06_test_results_bootstrap

[Speaker 2: Muyao Yan | 2:30–3:05]

On our held-out 1,000-image COCO test set, Dual-Softmax yields universal, significant gains across all backbones under 1,000 paired bootstraps at p below 0.001. CLIP ViT-B/32 jumps 8.14 points to 68.86% Mean Recall at 1; CLIP RN50 climbs 8.39 points to 68.24%; and SigLIP ViT-B/16 gains 5.23 points to 80.44%, with 89.40% image-to-text Recall at 1. Importantly, we verify a null result: prepending "a photo of" gives no significant lift over raw captions on test. Next, Jianheng covers Phase 2.

---

# 07_negclip_lite

[Speaker 3: Jianheng Qiao | 3:05–3:35]

Thanks, Muyao. In Phase 2, NegCLIP-lite tests lightweight hard-negative adaptation on our 3,000 training images using rule-based word-swapped negatives. We unfreeze just 6.83 million parameters — 4.51% of CLIP ViT-B/32, covering the last two text blocks, projection, and temperature. Selected on dev at epoch 3, held-out COCO hard-negative accuracy jumps 22.43 points from 65.59% to 88.02%. Crucially, these gains stack with Dual-Softmax to reach 69.51% Mean Recall at 1, keeping a significant 1.20-point T2I advantage.

---

# 08_winoground_limits

[Speaker 3: Jianheng Qiao | 3:35–4:05]

Yet full 400-group Winoground exposes an architectural ceiling. Against the exact 16.67% random Group Score, every dual encoder remains below chance: CLIP ViT-B/32 scores 8.50% (8.75% raw, replicating CVPR 2022), RN50 7.25%, NegCLIP-lite 9.00% with relation accuracy rising from 4.72% to 6.01%, and SigLIP only 10.25%. Our fixed-seed cases clarify why: on Group 14, "mug in grass" versus "grass in mug", only SigLIP passes; on Group 244, "knife left / fork right", every model scores zero.

---

# 09_takeaways_closing

[Speaker 3: Jianheng Qiao | 4:05–4:35]

To wrap up, three takeaways stand out. First, fix geometry before retraining: zero-training Dual-Softmax slashes hubs 73% and lifts every model 5.2 to 8.4 points, while centering protects low-dim PCA. Second, respect the dual-encoder ceiling: lightweight hard negatives help in-domain, but spatial binding needs cross-attention VLM rerankers. Third, our SHA-256 splits, frozen configs, bootstrap tests, and 17 passing unit tests ensure full reproducibility. On behalf of Group X, thank you — happy to take questions!
