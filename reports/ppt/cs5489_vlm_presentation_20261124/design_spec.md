<!-- ppt-master-schema: design-spec/v1 -->
# CS5489 VLM Retrieval & Contrastive Pretraining Diagnostics - Design Spec

## I. Project Information

| Item | Value |
| --- | --- |
| Project Name | CS5489 VLM Retrieval & Contrastive Pretraining Diagnostics |
| Canvas Format | PPT 16:9 (1280 × 720) |
| Page Count | 9 |
| Primary Language | en |
| Target Audience | CS5489 course instructors, teaching assistants (15-point video presentation rubric emphasizing clarity and insightful ML analysis), and MSc AI peers for post-deadline Q&A |
| Communication Intent | Deliver an insight-driven <=5-minute recorded Panopto team presentation explaining contrastive pretraining objectives (CLIP InfoNCE vs SigLIP Sigmoid), anti-leakage 5-fold CV methodology, Modality Gap/DimRed/K-Means geometry diagnostics, CSLS/Dual-Softmax hubness mitigation, Phase 2 NegCLIP-lite adaptation, and 400-group Winoground compositional limits |
| Desired Audience Outcome | Instructors and peers clearly grasp our reproducible pipeline, statistically verified retrieval gains (1,000x paired bootstrap), and why frozen or lightly adapted dual encoders still fail fine-grained compositional binding |
| Core Message / Ask / Action | Contrastive VLMs suffer from Modality Gap, Hubness, and compositional blindness: Dual-Softmax significantly lifts 1K COCO test Mean R@1 by +5.23% to +8.39% (SigLIP reaching 80.44%, p<0.001) and NegCLIP-lite boosts in-domain hard-negative accuracy +22.43% with 4.51% params, yet all dual encoders remain below random (7.25%-10.25% vs 16.67%) on 400-group Winoground |
| Delivery Context | Primary: <=5-minute Panopto recorded team video by 3 speakers (Benyi Chen P01-P03, Muyao Yan P04-P06, Jianheng Qiao P07-P09; target ~4:35; mention Group X at opening; per-slide narration script). Secondary: async instructor grading and peer Q&A |
| Artifact Afterlife | Panopto recording deck, 3-speaker verbatim script, and visual reference for final PDF report and Q&A |
| Reading Mode | presentation |
| Content Strategy | Balanced default — strictly faithful to verified experimental tables, bootstrap CIs, and generated Matplotlib figures |
| Design Style | Academic Swiss Precision (custom: pyramid + instructional; swiss-minimal + editorial) |
| AI Image Acquisition Path | not applicable |
| Generation Mode | continuous |
| Spec Refinement | disabled |
| Speaker Notes | enabled — explicit user instruction for 3-speaker timed English narration script |
| Custom Animations | disabled — final Stage-2 proactive policy |
| Narration Audio | disabled — final Stage-2 proactive policy |
| Created Date | 2026-11-24 |

## II. Canvas Specification

| Property | Value |
| --- | --- |
| Format | PPT 16:9 |
| Dimensions | 1280 × 720 |
| viewBox | `0 0 1280 720` |
| Margins | 56px left/right, 44px top, 36px bottom |
| Content Area | 1168 × 640 (x: 56..1224, y: 44..684) |

## III. Visual Theme

### Theme Style

- **Mode**: custom
- **Mode References**: pyramid, instructional
- **Mode Behavior**: Lead every slide with a conclusion-first assertion headline (pyramid), then unpack the ML mechanism, anti-leakage evidence, and failure diagnosis step-by-step across three balanced speaker acts (instructional).
- **Visual style**: custom
- **Visual Style References**: swiss-minimal, editorial
- **Visual Style Behavior**: Crisp white modular grid with light slate secondary panels, hairline 1px dividers, restrained editorial serif titles, and zero drop-shadow clutter so white-background Matplotlib empirical figures integrate seamlessly into the slide canvas.
- **Theme**: Academic Swiss Precision — disciplined scholarly typography, strict typographic hierarchy, and semantic color coding (deep navy structure, teal verified gains, crimson diagnostic gaps/failures).
- **Tone**: Analytical, rigorous, clear, and concise for live spoken academic presentation.

### Color Scheme

| Role | HEX | Purpose |
| --- | --- | --- |
| Background | #FFFFFF | Primary slide canvas matching white-background scientific figures |
| Secondary background | #F4F6F9 | Soft slate containers, KPI strips, and comparison blocks |
| Primary | #14284B | Deep academic navy for headings, structural bars, and primary framing |
| Accent | #C83E3B | Crimson coral highlighting modality gap, hubness collapse, and Winoground failures |
| Secondary accent | #0F766E | Scholarly teal highlighting statistically significant improvements (p<0.001) |
| Body text | #1B2430 | High-contrast dark charcoal for crisp readability on video |
| Secondary text | #526071 | Muted slate for axis annotations, speaker tags, subtitles, and footnotes |
| Divider | #D5DCE4 | Crisp hairline rules separating grid bands and figure captions |

## IV. Typography System

### Font Plan

| Role | Character (Reference) | Primary | English if non-English | Fallback tail |
| --- | --- | --- | --- | --- |
| Title | Editorial Serif | Georgia | Georgia | 'Times New Roman', serif |
| Body | Humanist Sans | Segoe UI | Segoe UI | Arial, Helvetica, sans-serif |
| Mono | Technical Monospace | Consolas | Consolas | 'Courier New', monospace |

- **Title stack**: Georgia, 'Times New Roman', serif
- **Body stack**: 'Segoe UI', Arial, Helvetica, sans-serif
- **Mono stack**: Consolas, 'Courier New', monospace

### Font Size Hierarchy

| Purpose | Anchor Size (px) |
| --- | ---: |
| Body | 22 |
| Title | 34 |
| Subtitle | 19 |
| Annotation | 14 |
| Display | 44 |

## V. Layout Principles

### Deck-wide Direction

- **Hierarchy direction**: Top-down assertion-evidence flow — speaker/part eyebrow + assertion headline at top, dominant visual or diagram across the middle stage, and distilled 3-point KPI or takeaway band along the bottom.
- **Composition tendency**: Full-width modular Swiss grid with asymmetric 2-column splits on conceptual slides (P02, P03) and full-width figure showcase + 3-column KPI strip on empirical slides (P04-P08).
- **Cross-page continuity**: Consistent top hairline header carrying part/speaker indicator and slide number, consistent 3-color semantic coding (navy/teal/crimson), and clean slide transitions across the three speaker acts.
- **Spacing posture**: Open and uncluttered for 1080p video recording, preserving generous whitespace around high-resolution Matplotlib figures.
- **Spacing anchors**: page margin 56px, block gap 20px, column gutter 24px, corner radius 6px, body leading 30px

## VI. Icon Usage Specification

- **Primary bundled library**: tabler-outline
- **Stroke Width**: 2

| Icon Path | Suitable Scenarios |
| --- | --- |
| icons/tabler-outline/photo-search.svg | Cross-modal image-text retrieval and query matching |
| icons/tabler-outline/scale.svg | Contrastive objective comparison (InfoNCE vs Sigmoid) |
| icons/tabler-outline/shield-check.svg | Anti-leakage protocol and frozen evaluation verification |
| icons/tabler-outline/chart-dots.svg | Embedding space geometry and Modality Gap diagnostics |
| icons/tabler-outline/adjustments.svg | Inference-time reranking and 5-fold CV hyperparameter tuning |
| icons/tabler-outline/chart-bar.svg | Held-out test benchmarks and paired bootstrap gains |
| icons/tabler-outline/cpu.svg | Parameter-efficient Phase 2 NegCLIP-lite adaptation |
| icons/tabler-outline/alert-triangle.svg | Compositional failure diagnosis on Winoground |
| icons/tabler-outline/circle-check.svg | Reproducibility verification and final takeaways |

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Image pattern | Crop Policy | Acquire Via | Status | Reference | text_policy | page_role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev_modality_gap_pca.png | 1890 × 774 | 2.44 | 2D PCA visualization of CLIP ViT-B/32 Modality Gap before vs after Mean-Centering on dev | Empirical Figure | Full-width top-center evidence showcase with hairline framing and bottom takeaway strip | no-crop | user | Existing | none | preserve-embedded | primary-evidence |
| final_test_hubness_and_dimred.png | 2400 × 860 | 2.79 | Held-out 1K test T2I hubness mitigation and 3-way dev-fitted DimRed compression curves | Empirical Figure | Wide panoramic chart stage paired with compact metric callout cards below | no-crop | user | Existing | none | preserve-embedded | primary-evidence |
| final_test_model_method_comparison.png | 2640 × 960 | 2.75 | Held-out 1K COCO test comparison across CLIP ViT-B/32, CLIP RN50, SigLIP ViT-B/16, rerankers, and NegCLIP-lite | Empirical Figure | Wide full-bleed benchmark figure above three paired-bootstrap significance stat cards | no-crop | user | Existing | none | preserve-embedded | primary-evidence |
| dev_phase2_negclip_lite.png | 1980 × 756 | 2.62 | Phase 2 NegCLIP-lite 3-config dev retrieval and hard-negative accuracy trajectories | Empirical Figure | Wide trajectory figure above parameter-efficiency and test-generalization summary strip | no-crop | user | Existing | none | preserve-embedded | primary-evidence |
| final_winoground_comparison.png | 2480 × 880 | 2.82 | Full 400-group Winoground overall scores and official Object/Relation/Both tag breakdown | Empirical Figure | Wide benchmark comparison chart above qualitative failure-case contrast strip | no-crop | user | Existing | none | preserve-embedded | primary-evidence |

## IX. Content Outline

### Part 1: Foundations & Anti-Leakage Protocol (Speaker 1: Benyi Chen, 0:00–1:30)

#### Slide 01 - Title & Research Motivation

- **Audience move**: Unfamiliar with our group's scope → aligned on our central ML research question, team identity (Group X), and three-act roadmap
- **Relationships**: Title thesis anchored by team identity and three sequential research pillars (Geometry & Reranking → Hard-Negative Adaptation → Compositional Diagnosis)
- **Composition**: Clean academic Swiss cover with bold serif title block on left-top, subtle structural vertical accent bar, three concise roadmap badges, and clear Group X + team roster footer
- **Title**: Cross-Modal Image-Text Retrieval & Contrastive VLM Diagnostics
- **Core message**: Pretrained contrastive VLMs enable strong zero-shot retrieval, yet exhibit structural Modality Gap, Hubness, and compositional blindness that require systematic diagnosis.
- **Content**:
  - Course & Group badge: CS5489 Machine Learning · CityU HK · Group X
  - Subtitle: Modality Gap, Hubness Mitigation, Lightweight Adaptation & Compositional Limits
  - Three-pillar roadmap: 01 Geometry & Reranking (Phase 1) · 02 NegCLIP-lite Hard Negatives (Phase 2) · 03 400-Group Winoground Stress Test
  - Presenters: Benyi Chen (P01–P03) · Muyao Yan (P04–P06) · Jianheng Qiao (P07–P09)
- **Cover impact**: Binding hook — frames retrieval not as a black-box leaderboard, but as a mechanistic ML investigation of contrastive dual encoders.

#### Slide 02 - Contrastive Pretraining Principles: CLIP vs SigLIP

- **Audience move**: Treats VLMs as black-box encoders → understands how symmetric InfoNCE vs pairwise Sigmoid loss shapes the shared unit-hypersphere embedding space
- **Relationships**: Side-by-side structural contrast between CLIP (batch-coupled InfoNCE) and SigLIP (decoupled pairwise Sigmoid) feeding into a shared L2-normalized retrieval space and three downstream failure modes
- **Composition**: Two balanced vertical comparison columns (CLIP vs SigLIP) with clean native mathematical formulas, followed by a concise bottom synthesis strip linking contrastive geometry to our three diagnostic axes
- **Title**: InfoNCE vs. Sigmoid: How Contrastive Loss Shapes Shared Embeddings
- **Core message**: Both CLIP and SigLIP align images and text via cosine similarity on a unit hypersphere, but SigLIP's pairwise sigmoid decouples batch normalization and yields stronger baseline alignment.
- **Content**:
  - CLIP (ViT-B/32 & RN50): Symmetric cross-entropy (InfoNCE) over an N×N batch matrix; requires global softmax normalization across all in-batch negatives
  - SigLIP (ViT-B/16): Element-wise pairwise sigmoid loss with learnable temperature and bias; removes batch-wide softmax coupling and scales cleanly
  - Shared-space retrieval & open questions: Unit-norm dot product enables zero-shot T2I/I2T search, yet leaves Modality Gap, Hubness, and bag-of-words binding unresolved
- **Mathematical content**: \mathcal{L}_{\text{InfoNCE}} = -\frac{1}{2N}\sum_{i=1}^{N}\left(\log\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}} + \log\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ji}/\tau}}\right)

#### Slide 03 - Anti-Leakage Experimental Protocol & Datasets

- **Audience move**: Wonders whether reported gains suffer from tuning leakage or cherry-picking → trusts our strict split isolation, 5-fold CV, and one-shot frozen evaluation
- **Relationships**: Ordered four-stage pipeline (Data Partitioning → Dev-Only Tuning & Fitting → Frozen Config Lock → One-Shot Test & Bootstrap) contrasted against Winoground's strict evaluation-only boundary
- **Composition**: Top 4-step horizontal protocol flow connected by directional chevrons, paired with a bottom split-summary grid (COCO val2017 3K/1K/1K + Winoground 400 groups) and verification callout
- **Title**: Strict Anti-Leakage Protocol: Dev-Only Fitting & One-Shot Test
- **Core message**: Every projection, PCA basis, reranker hyperparameter, and Phase 2 checkpoint is selected strictly on train/dev before a single frozen evaluation on held-out test and Winoground.
- **Content**:
  - COCO val2017 deterministic splits (PCG64 seed 5489, SHA-256 locked): 3,000 train (15,007 caps, Phase 2 only) · 1,000 dev (5,005 caps, 5-fold image-grouped CV) · 1,000 held-out test (5,002 caps, one-shot)
  - Winoground (400 groups, 800 images / 800 captions): strict evaluation-only compositional stress test with exact 2×2 strict-inequality scoring
  - Statistical & engineering rigor: 1,000× image-grouped paired bootstrap 95% CIs, frozen JSON configs, and 17 synthetic anti-leakage unit tests

### Part 2: Geometry Diagnostics & Inference-Time Reranking (Speaker 2: Muyao Yan, 1:30–3:05)

#### Slide 04 - Modality Gap Geometry & Semantic Difficulty

- **Audience move**: Assumes image and text embeddings overlap in shared space → sees the stark Modality Gap cone separation and why naive alignment hurts I2T
- **Relationships**: Visual evidence of pre/post mean-centering separation paired with three diagnostic takeaways (Centroid L2 Gap, Directional Aligner Asymmetry, K-Means Semantic Cluster Difficulty)
- **Composition**: Full-width crisp empirical PCA figure in the main stage above three structured diagnostic cards
- **Title**: Modality Gap Separates Vision & Text — Closing It Alone Is Asymmetric
- **Core message**: CLIP image and text embeddings occupy distinct cones (centroid L2 gap 0.811); ZCA whitening collapses the gap to 0.043 but reveals directional asymmetry (+1.62% T2I vs -4.20% I2T).
- **Content**:
  - Centroid L2 Gap (held-out test): CLIP ViT-B/32 0.811 → 0.043 · CLIP RN50 0.806 → 0.046 · SigLIP 1.046 → 0.044
  - ModalityAligner trade-off (dev-fit ZCA): T2I R@1 +1.62% (p=0.022), but I2T R@1 drops -4.20% (p<0.001) — global whitening distorts local visual neighborhoods
  - K-Means semantic difficulty (dev, K=8, Sil=0.125): dynamic sports scenes (Cluster 2: 49.21% I2T R@1) lag far behind distinct indoor/food scenes (Clusters 7/1: 81.20%–84.52%)
- **Images**:
  - `images/dev_modality_gap_pca.png` (2D PCA before vs after Mean-Centering; `no-crop`)

#### Slide 05 - Hubness Mitigation & 3-Way Dimensionality Reduction

- **Audience move**: Sees baseline retrieval errors as random noise → recognizes high-dimensional hubness and gap-dominated variance as fixable geometric bottlenecks
- **Relationships**: Combined held-out empirical evidence connecting (A) Hubness elimination via CSLS/Dual-Softmax and (B) 3-way DimRed trade-off (Naive PCA collapse vs Uncentered SVD vs Modality-Centered PCA)
- **Composition**: Panoramic held-out empirical dual-panel figure across the main stage above three concise analytical strips with clean CSLS / Dual-Softmax formulations
- **Title**: Dual-Softmax Breaks Hubness (407 → 110); Centering Saves Low-Dim PCA
- **Core message**: Dual-Softmax suppresses top-10 retrieval hubs by 73% while modality-centered PCA prevents the catastrophic I2T collapse of naive stacked PCA during compression.
- **Content**:
  - Hubness collapse on CLIP ViT-B/32 test: Baseline Max Hub 407 (Skew 2.15, Gini 0.390) → Dual-Softmax Max Hub 110 (Skew -0.04, Gini 0.208)
  - Reranking mechanisms (5-fold CV tuned): CSLS subtracts local k-NN bias (k=5/10); Dual-Softmax applies prior-weighted row-column normalization (tau=0.02)
  - 3-way DimRed (dev-fit, test Mean R@1): at 256d Naive PCA collapses to 40.09% (I2T 29.7%) vs Uncentered SVD 58.48%; at 64d/32d Modality-Centered PCA wins (40.75% / 24.94%)
- **Mathematical content**: S_{\text{CSLS}}(x,y) = 2\cos(x,y) - r_T(x) - r_I(y)
- **Images**:
  - `images/final_test_hubness_and_dimred.png` (Held-out test hubness & 3-way DimRed curves; `no-crop`)

#### Slide 06 - Held-Out 1K COCO Test Results & Bootstrap Significance

- **Audience move**: Asks whether reranking gains generalize across architectures and hold statistical significance → sees consistent +5.23% to +8.39% gains (p<0.001) across all three backbones
- **Relationships**: Cross-model held-out test comparison across CLIP ViT-B/32, CLIP RN50, SigLIP ViT-B/16, and NegCLIP-lite anchored by 1,000× paired bootstrap significance results
- **Composition**: Full-width held-out test benchmark figure across the upper-middle stage above three high-contrast paired-bootstrap metric cards plus a prompt-prefix null-result callout
- **Title**: Dual-Softmax Lifts Every Backbone (+5.2%–8.4%, p<0.001); SigLIP Hits 80.44%
- **Core message**: Inference-time Dual-Softmax delivers large, universal, statistically significant gains across all architectures, whereas simple prompt prefixing yields no significant lift on held-out test.
- **Content**:
  - CLIP ViT-B/32: Prefix 60.72% → +CSLS 66.97% → +Dual-Softmax 68.86% (+8.14%, T2I +9.48%, I2T +6.80%, p<0.001)
  - CLIP RN50: Prefix 59.85% → +Dual-Softmax 68.24% (+8.39%, T2I +10.78%, I2T +6.00%, p<0.001)
  - SigLIP ViT-B/16: Prefix 75.21% → +CSLS 78.93% → +Dual-Softmax 80.44% (+5.23%, I2T 89.40%, p<0.001)
  - Null result verified: "a photo of " prefix vs raw is not statistically significant on test across all 3 models (CLIP B/32 p=0.614 / 0.132)
- **Images**:
  - `images/final_test_model_method_comparison.png` (Held-out 1K COCO test cross-model comparison; `no-crop`)

### Part 3: Lightweight Adaptation, Compositional Limits & Synthesis (Speaker 3: Jianheng Qiao, 3:05–4:35)

#### Slide 07 - Phase 2: NegCLIP-lite Hard-Negative Adaptation

- **Audience move**: Wonders if lightweight fine-tuning can add gains beyond reranking without catastrophic forgetting → sees parameter-efficient adaptation (+22.43% hard-neg acc) stacking cleanly with Dual-Softmax
- **Relationships**: Dev ablation trajectory across 3 NegCLIP-lite configs linked to frozen selection (`cfg1` ep3) and additive held-out test performance
- **Composition**: Full-width Phase 2 dev trajectory chart in the upper-middle stage above three compact evidence cards (Efficiency, Hard-Negative Generalization, Additive Stacking)
- **Title**: NegCLIP-lite Trains 4.51% Params — +22.4% Hard-Neg Acc & Additive Gains
- **Core message**: Fine-tuning only the last 2 text blocks and projection on 3K COCO captions with rule-based swapped hard negatives improves T2I retrieval and stacks cleanly with Dual-Softmax.
- **Content**:
  - Parameter efficiency (cfg1, ep3): 6.83M trainable params (4.51% of CLIP ViT-B/32), trained on 3K COCO train with lr=1e-5 and hard-negative weight 0.5
  - In-domain compositional jump: Held-out COCO test hard-negative pairwise accuracy climbs 65.59% → 88.02% (+22.43% across 5,002 captions)
  - Additive retrieval lift on held-out test: Cosine Mean R@1 60.72% → 62.33% (T2I +3.52%, p<0.001); +Dual-Softmax reaches 69.51% (T2I still +1.20% over Frozen+DS, p<0.001)
- **Images**:
  - `images/dev_phase2_negclip_lite.png` (Phase 2 NegCLIP-lite 3-config dev curves; `no-crop`)

#### Slide 08 - Full 400-Group Winoground: Compositional Blind Spot

- **Audience move**: Expects strong COCO + hard-negative accuracy to solve compositional reasoning → confronts hard evidence that every dual encoder still scores below random chance on Winoground
- **Relationships**: Overall & tag-stratified Winoground benchmark chart contrasted against the 16.67% random baseline and two concrete failure examples (Group 14 & Group 244)
- **Composition**: Wide full-400 Winoground chart across the main stage above a 2-column bottom panel contrasting quantitative below-random scores with concrete qualitative failure cases
- **Title**: On 400-Group Winoground, Every Dual Encoder Still Trails Random (16.67%)
- **Core message**: Despite 80.44% COCO retrieval and 88.02% in-domain hard-negative accuracy, all dual encoders remain far below random Group Score (7.25%–10.25% vs 16.67%), exposing architectural bag-of-words limits.
- **Content**:
  - Full 400-group scores (Random Group 16.67%): CLIP B/32 8.50% (raw 8.75%, replicating CVPR'22) · CLIP RN50 7.25% · NegCLIP-lite 9.00% (+0.50%, Relation 4.72%→6.01%) · SigLIP B/16 10.25%
  - Case Group 14 (Object): "a mug in some grass" vs "some grass in a mug" — CLIP fails (0/0/0), NegCLIP-lite recovers Image only (0/1/0), SigLIP solves (1/1/1)
  - Case Group 244 (Relation): "knife on the left, fork on the right" vs swapped — ALL models fail (0/0/0), revealing spatial role-binding collapse
- **Images**:
  - `images/final_winoground_comparison.png` (Full 400-group Winoground overall & tag breakdown; `no-crop`)

#### Slide 09 - Key Takeaways, Limitations & Reproducibility

- **Audience move**: Consolidates 8 slides of experimental findings into memorable ML principles and sees full course-submission reproducibility
- **Relationships**: Three parallel synthesis pillars (Geometry & Reranking, Architectural Compositional Boundary, Verified Reproducibility) converging into a crisp Q&A closing band
- **Composition**: Clean 3-column Swiss summary layout with bold top accent rules, compact evidence metrics inside each card, and a refined Group X thank-you / Q&A footer bar
- **Title**: Three ML Takeaways & Fully Reproducible Pipeline
- **Core message**: Zero-training geometric reranking delivers the highest ROI for standard retrieval, while true compositional reasoning demands cross-modal token interaction beyond late-fusion dual encoders.
- **Content**:
  - 01 Fix Geometry Before Retraining: Dual-Softmax cuts hubs 407→110 and boosts Mean R@1 +5.2%–8.4% (SigLIP 80.44%, p<0.001); modality centering protects low-dim PCA
  - 02 Know the Dual-Encoder Ceiling: NegCLIP-lite lifts in-domain hard-neg accuracy +22.4% (4.51% params), yet OOD Winoground stays 7.25%–10.25% (<16.67% random) — cross-attention/VLM rerankers are needed
  - 03 End-to-End Reproducibility: Locked SHA-256 manifests, frozen dev-only configs, 1,000× paired bootstrap, 17/17 passing unit tests, one-command CLI reproduction
  - Closing: Thank you! · Group X (Benyi Chen, Muyao Yan, Jianheng Qiao) · Ready for Q&A
- **Closing impact**: Binding synthesis — leaves graders with a clear scientific verdict and verifiable engineering credibility inside the 5-minute budget.

## X. Speaker Notes Requirements

- **Generation**: enabled
- **Filename**: match each SVG filename under `notes/`
- **Content**: Author complete, natural, verbatim English speaker scripts for all 9 slides in `notes/total.md`, prefixed on every slide with speaker attribution (`[Speaker 1: Benyi Chen]`, `[Speaker 2: Muyao Yan]`, `[Speaker 3: Jianheng Qiao]`), exact cumulative timestamp window, slide transition cue, and concise phrasing grounded strictly in verified metrics. Slide 01 opens by stating Group X and team members.
- **Total duration**: 4 minutes 35 seconds (~650 English words at ~145 wpm, strictly within the 5-minute Panopto limit)
- **Notes style**: Authoritative, concise academic presentation voice suitable for natural live spoken delivery
- **Presentation purpose**: Deliver an insight-driven <=5-minute Panopto team presentation explaining contrastive pretraining, anti-leakage methodology, geometry/hubness diagnostics, NegCLIP-lite adaptation, and Winoground compositional limits for CS5489 Machine Learning
