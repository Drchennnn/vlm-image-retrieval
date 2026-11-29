"""Compute supplementary post-hoc statistics from saved Round 3/5 artifacts.

Reads existing saved test rankings (`artifacts/runs/test/*/ranks.jsonl`) and
cached dev embeddings (`artifacts/cache/`) to produce `reports/supplementary_stats.json`:
  1. 10,000x joint image-grouped paired bootstrap 95% CIs for Mean R@1 (PCG64, seed=5489).
  2. Dev 5-fold full-rank (512d) vs. 256d Naive Stacked PCA diagnostic on CLIP ViT-B/32.

Requires no model downloads, no retraining, and no held-out test model re-inference.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from vlm_retrieval.cache import load_embedding_bundle
from vlm_retrieval.data import load_split
from vlm_retrieval.features import CrossModalPCA
from vlm_retrieval.metrics import evaluate_retrieval
from vlm_retrieval.rerank import _subset_split_arrays, make_image_grouped_kfold

SEED = 5489
N_RESAMPLES = 10000


def compute_joint_mean_r1_bootstrap(root: Path, manifest_dir: Path) -> dict[str, dict]:
    split = load_split(manifest_dir, "test")
    image_ids = sorted(split.image_ids)
    index = {qid: i for i, qid in enumerate(image_ids)}
    owner = {cap.caption_id: cap.image_id for cap in split.captions}
    caption_counts = np.bincount([index[img] for img in owner.values()])

    @lru_cache(maxsize=None)
    def hits(run_suffix: str) -> np.ndarray:
        counts = np.zeros((len(index), 2), dtype=np.int64)
        seen: dict[str, set[str]] = {"i2t": set(), "t2i": set()}
        run_dir = root / "artifacts" / "runs" / "test" / f"test__{run_suffix}"
        meta = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        if meta["manifest_sha256"] != split.manifest_sha256:
            raise ValueError(f"Test manifest SHA256 mismatch in {run_suffix}")
        with (run_dir / "ranks.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                direction, qid = row["direction"], str(row["query_id"])
                if qid in seen[direction]:
                    raise ValueError(f"Duplicate {direction} query {qid} in {run_suffix}")
                seen[direction].add(qid)
                if direction == "i2t":
                    counts[index[qid], 0] += int(row["first_positive_rank"] == 1)
                else:
                    counts[index[owner[qid]], 1] += int(row["first_positive_rank"] == 1)
        if seen["i2t"] != set(index.keys()) or seen["t2i"] != set(owner.keys()):
            raise ValueError(f"Query coverage mismatch in {run_suffix}")
        return counts

    def compare(base: str, cand: str) -> dict:
        h_a, h_b = hits(base), hits(cand)
        mean_a = 50.0 * (h_a[:, 0].mean() + h_a[:, 1].sum() / caption_counts.sum())
        mean_b = 50.0 * (h_b[:, 0].mean() + h_b[:, 1].sum() / caption_counts.sum())
        delta = h_b - h_a
        point = 50.0 * (delta[:, 0].mean() + delta[:, 1].sum() / caption_counts.sum())

        rng = np.random.Generator(np.random.PCG64(SEED))
        draws = np.empty(N_RESAMPLES, dtype=np.float64)
        chunk = 100
        for start in range(0, N_RESAMPLES, chunk):
            bsz = min(chunk, N_RESAMPLES - start)
            idx = rng.integers(0, len(index), size=(bsz, len(index)))
            i2t = delta[:, 0][idx].mean(axis=1)
            t2i = delta[:, 1][idx].sum(axis=1) / caption_counts[idx].sum(axis=1)
            draws[start : start + bsz] = 50.0 * (i2t + t2i)

        lo, hi = np.percentile(draws, [2.5, 97.5])
        return {
            "mean_a": round(float(mean_a), 2),
            "mean_b": round(float(mean_b), 2),
            "delta_pp": round(float(point), 2),
            "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        }

    results: dict[str, dict] = {}
    for model in ("clip_vit_b32", "clip_rn50", "siglip_vit_b16"):
        raw = f"{model}__raw__baseline"
        prefix = f"{model}__photo_prefix__baseline"
        results[f"{model}: prefix - raw"] = compare(raw, prefix)
        results[f"{model}: Dual-Softmax - prefix"] = compare(prefix, f"{model}__photo_prefix__dual_softmax")

    clip = "clip_vit_b32__photo_prefix__"
    neg = "negclip_lite__photo_prefix__"
    results["CLIP ViT-B/32: aligner - prefix"] = compare(clip + "baseline", clip + "aligner")
    results["CLIP ViT-B/32: csls - prefix"] = compare(clip + "baseline", clip + "csls")
    results["SigLIP - CLIP ViT-B/32 (prefix)"] = compare(clip + "baseline", "siglip_vit_b16__photo_prefix__baseline")
    results["NegCLIP-lite - Frozen CLIP (Cosine)"] = compare(clip + "baseline", neg + "cosine")
    results["NegCLIP-lite - Frozen CLIP (Dual-Softmax)"] = compare(clip + "dual_softmax", neg + "dual_softmax")
    return results


def compute_dev_fullrank_naive_pca_diagnostic(root: Path, manifest_dir: Path) -> dict[str, float]:
    split = load_split(manifest_dir, "dev")
    run_dir = root / "artifacts" / "runs" / "dev" / "dev__clip_vit_b32__photo_prefix__baseline"
    cache_key = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["cache_key"]
    bundle = load_embedding_bundle(
        root / "artifacts" / "cache",
        cache_key,
        expected_manifest_sha256=split.manifest_sha256,
    )
    if bundle.image_ids != split.image_ids or bundle.caption_ids != split.caption_ids:
        raise ValueError("Dev embedding IDs do not match split manifest")

    images, captions = bundle.image_embeddings, bundle.caption_embeddings
    scores: dict[str, list[float]] = {"original_512d": [], "naive_pca_512d": [], "naive_pca_256d": []}
    for train_ids, val_ids in make_image_grouped_kfold(split.image_ids, n_splits=5, seed=SEED):
        _, tr_v, _, tr_t, _, _ = _subset_split_arrays(split, images, captions, train_ids)
        va_img_ids, va_v, va_cap_ids, va_t, _, positives = _subset_split_arrays(split, images, captions, val_ids)
        for label, dim in (("original_512d", None), ("naive_pca_512d", 512), ("naive_pca_256d", 256)):
            x, y = va_v, va_t
            if dim is not None:
                proj = CrossModalPCA(dim, seed=SEED, mode="naive_pca").fit(tr_v, tr_t)
                x, y = proj.transform(va_v, va_t)
            ev = evaluate_retrieval(x @ y.T, va_img_ids, va_cap_ids, positives, ks=(1,), direction="i2t")
            scores[label].append(float(ev["metrics"]["R@1"]))
    return {k: round(float(np.mean(v)), 2) for k, v in scores.items()}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Reproduce supplementary 10k joint Mean R@1 CIs and dev 5-fold Naive PCA diagnostics.")
    parser.add_argument("--output", type=Path, default=root / "reports" / "supplementary_stats.json")
    args = parser.parse_args()
    manifest_dir = root / "data" / "manifests" / "coco2017"
    payload = {
        "seed": SEED,
        "joint_bootstrap_resamples": N_RESAMPLES,
        "joint_mean_r1_bootstrap": compute_joint_mean_r1_bootstrap(root, manifest_dir),
        "dev_fivefold_naive_pca_i2t_r1": compute_dev_fullrank_naive_pca_diagnostic(root, manifest_dir),
    }
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
