<!-- ppt-master-schema: spec-lock/v1 -->
# Execution Lock

## canvas
- format: PPT 16:9
- viewBox: 0 0 1280 720

## communication
- primary_language: en
- audience: CS5489 course instructors, teaching assistants, and MSc AI peers
- objective: Deliver a clear, insight-driven <=5-minute recorded team video explaining contrastive VLMs, anti-leakage CV evaluation, geometry/hubness diagnostics, NegCLIP-lite adaptation, and Winoground compositional limits so graders verify rigor and ML insights
- core_message: Contrastive VLMs suffer from Modality Gap, Hubness, and compositional blindness; Dual-Softmax boosts 1K COCO test Mean R@1 by +5.23% to +8.39% (SigLIP 80.44%, p<0.001) and NegCLIP-lite lifts in-domain hard-neg accuracy +22.43% (4.51% params), yet all dual encoders stay below random (7.25%-10.25% vs 16.67%) on 400-group Winoground

## mode
- mode: custom
- mode_references: pyramid, instructional
- mode_behavior: Lead every slide with a conclusion-first assertion headline (pyramid), then unpack the ML mechanism, anti-leakage evidence, and failure diagnosis step-by-step across three balanced speaker acts (instructional).

## visual_style
- visual_style: custom
- visual_style_references: swiss-minimal, editorial
- visual_style_behavior: Crisp white modular grid with light slate secondary panels, hairline 1px dividers, restrained editorial serif titles, and zero drop-shadow clutter so white-background Matplotlib empirical figures integrate seamlessly into the slide canvas.

## colors
- background: #FFFFFF
- secondary_background: #F4F6F9
- primary: #14284B
- accent: #C83E3B
- secondary_accent: #0F766E
- body_text: #1B2430
- secondary_text: #526071
- divider: #D5DCE4

## typography
- font_family: 'Segoe UI', Arial, Helvetica, sans-serif
- title_family: Georgia, 'Times New Roman', serif
- body_family: 'Segoe UI', Arial, Helvetica, sans-serif
- mono_family: Consolas, 'Courier New', monospace
- body: 22
- title: 34
- subtitle: 19
- annotation: 14
- display: 44

## icons
- library: tabler-outline
- stroke_width: 2
- inventory: icons/tabler-outline/photo-search.svg, icons/tabler-outline/scale.svg, icons/tabler-outline/shield-check.svg, icons/tabler-outline/chart-dots.svg, icons/tabler-outline/adjustments.svg, icons/tabler-outline/chart-bar.svg, icons/tabler-outline/cpu.svg, icons/tabler-outline/alert-triangle.svg, icons/tabler-outline/circle-check.svg

## images
- p04: images/dev_modality_gap_pca.png | source=user | crop=no-crop
- p05: images/final_test_hubness_and_dimred.png | source=user | crop=no-crop
- p06: images/final_test_model_method_comparison.png | source=user | crop=no-crop
- p07: images/dev_phase2_negclip_lite.png | source=user | crop=no-crop
- p08: images/final_winoground_comparison.png | source=user | crop=no-crop

## page_rhythm
- P01: anchor
- P02: dense
- P03: dense
- P04: breathing
- P05: dense
- P06: breathing
- P07: breathing
- P08: dense
- P09: anchor

## pptx_structure
- mode: flat

## forbidden
- `mask`, `<style>`, `class`, external CSS, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<set>`, `<script>` / event attributes, `<iframe>`
- HTML named entities in text; write typography as raw Unicode and escape XML reserved characters
