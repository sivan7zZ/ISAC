#!/usr/bin/env python3
"""Generate annotation-free SAM proposals and conservative disjoint region maps.

Cache format (all coordinates native RGB pixel coordinates):
  labels[H,W] int32: 0 unknown/ambiguous; positive local region IDs.
  packed_masks[N,ceil(H*W/8)] uint8: raw SAM proposals, C order, big bitorder.
  proposal_*[N]: source SAM metadata; parent is -1 or a raw proposal index.
  region_*[R]: region ID is row+1, proposal is a raw proposal index.
  metadata_json: provenance and explicit overlap/nesting policy.

Masks contain no class names or semantic/instance ground-truth inputs. "Whole
object" is only an area/containment heuristic; SAM may split or merge objects.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
from PIL import Image

POLICY_VERSION = "sam-maximal-conservative-v1"
POLICY = {
    "version": POLICY_VERSION,
    "min_proposal_area": 96,
    "max_proposal_image_fraction": 0.70,
    "contained_fraction": 0.92,
    "parent_min_area_ratio": 1.15,
    "near_duplicate_iou": 0.85,
    "min_region_area": 96,
    "overlap": "Pixels covered by two selected candidates remain 0 (unknown).",
    "nested": "Suppress contained smaller parts in favor of maximal candidates; keep all raw proposals.",
    "disconnected": "Split disjoint 8-connected components; discard components below minimum area.",
    "warning": "Class-agnostic automatic region proposals; object completeness is not guaranteed.",
}


def digest_file(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def atomic_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def unpack(packed, index, shape):
    return np.unpackbits(packed[index], count=int(np.prod(shape))).reshape(shape).astype(bool)


def make_regions(anns, shape):
    """Deterministic masks, with explicit abstention on conflicting overlap."""
    h, w = shape
    n = len(anns)
    packed = np.empty((n, (h * w + 7) // 8), np.uint8)
    # Approximate support is used only for candidate containment relationships.
    # Final maps use full native-resolution masks and explicit conflicts.
    sh, sw = max(1, h // 8), max(1, w // 8)
    small = np.empty((n, sh * sw), np.float32)
    areas = np.asarray([a["area"] for a in anns], dtype=np.int64)
    quality = np.asarray([a["predicted_iou"] * a["stability_score"] for a in anns], np.float32)
    for i, ann in enumerate(anns):
        mask = ann["segmentation"]
        packed[i] = np.packbits(mask.reshape(-1))
        small[i] = cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST).reshape(-1)
        # No need to retain uncompressed proposal arrays after packing.
        del ann["segmentation"]
    parent = np.full(n, -1, np.int32)
    status = np.full(n, "selected", dtype="U24")
    eligible = (areas >= POLICY["min_proposal_area"]) & (areas <= h * w * POLICY["max_proposal_image_fraction"])
    status[areas < POLICY["min_proposal_area"]] = "too_small"
    status[areas > h * w * POLICY["max_proposal_image_fraction"]] = "too_large_background"
    if n:
        inter = small @ small.T
        sa = small.sum(1)
        denom = sa[:, None] + sa[None, :] - inter
        iou = inter / np.maximum(denom, 1)
        containment = inter / np.maximum(sa[:, None], 1)
        # Greedy maximal-support ordering gives an acyclic hierarchy. Larger
        # masks take precedence; equal-area ties use quality then source index.
        # Only already accepted roots can suppress another proposal.
        accepted = []
        order = sorted(np.flatnonzero(eligible), key=lambda i: (-int(areas[i]), -float(quality[i]), int(i)))
        for i in order:
            candidates = [j for j in accepted if areas[j] >= areas[i] * POLICY["parent_min_area_ratio"]
                          and containment[i, j] >= POLICY["contained_fraction"]]
            if candidates:
                j = min(candidates, key=lambda j: int(areas[j]))
                parent[i], status[i] = j, "contained_part"
            else:
                duplicates = [j for j in accepted if iou[i, j] >= POLICY["near_duplicate_iou"]]
                if duplicates:
                    j = max(duplicates, key=lambda j: float(iou[i, j]))
                    parent[i], status[i] = j, "duplicate"
                else:
                    accepted.append(i)
    selected = np.flatnonzero(eligible & (status == "selected"))
    coverage = np.zeros((h, w), np.uint16)
    owner = np.full((h, w), -1, np.int32)
    for i in selected:
        mask = unpack(packed, int(i), shape)
        coverage[mask] += 1
        owner[mask] = i
    owner[coverage != 1] = -1
    labels = np.zeros((h, w), np.int32)
    region_proposal, region_areas, region_bbox, region_component = [], [], [], []
    for i in selected:
        count, components, stats, _ = cv2.connectedComponentsWithStats((owner == i).astype(np.uint8), 8)
        for component in range(1, count):
            x, y, rw, rh, area = map(int, stats[component])
            if area < POLICY["min_region_area"]:
                continue
            region_proposal.append(int(i))
            region_areas.append(area)
            region_bbox.append([x, y, rw, rh])
            region_component.append(component)
            labels[components == component] = len(region_proposal)
    arrays = {
        "labels": labels,
        "packed_masks": packed,
        "image_shape": np.asarray(shape, np.int32),
        "proposal_area": areas,
        "proposal_quality": quality,
        "proposal_predicted_iou": np.asarray([a["predicted_iou"] for a in anns], np.float32),
        "proposal_stability_score": np.asarray([a["stability_score"] for a in anns], np.float32),
        "proposal_bbox": np.asarray([a["bbox"] for a in anns], np.float32).reshape(-1, 4),
        "proposal_point_coords": np.asarray([a["point_coords"][0] for a in anns], np.float32).reshape(-1, 2),
        "proposal_crop_box": np.asarray([a["crop_box"] for a in anns], np.float32).reshape(-1, 4),
        "proposal_parent": parent,
        "proposal_status": status,
        "region_proposal": np.asarray(region_proposal, np.int32),
        "region_area": np.asarray(region_areas, np.int32),
        "region_bbox": np.asarray(region_bbox, np.int32).reshape(-1, 4),
        "region_component": np.asarray(region_component, np.int32),
        "region_quality": quality[np.asarray(region_proposal, np.int32)],
    }
    return arrays, {
        "raw_proposals": n, "selected_proposals": len(selected), "regions": len(region_proposal),
        "labeled_pixels": int(np.count_nonzero(labels)),
        "labeled_fraction": float(np.count_nonzero(labels) / (h * w)),
        "ambiguous_pixels": int(np.count_nonzero(coverage > 1)),
        "proposal_status_counts": {str(s): int(np.sum(status == s)) for s in np.unique(status)},
    }


def preview(image, labels, output):
    rng = np.random.default_rng(20261026)
    colors = rng.integers(40, 240, (int(labels.max()) + 1, 3), dtype=np.uint8)
    colors[0] = 0
    overlay = image.copy()
    visible = labels > 0
    overlay[visible] = (0.45 * image[visible] + 0.55 * colors[labels[visible]]).astype(np.uint8)
    Image.fromarray(np.concatenate([image, overlay], axis=1)).save(output)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--sam-source", type=Path, help="Optional path to a local mask-model checkout.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--frames", default="", help="Comma-separated image stems; default all images.")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--points-per-side", type=int, default=24)
    p.add_argument("--points-per-batch", type=int, default=8)
    p.add_argument("--pred-iou-thresh", type=float, default=0.88)
    p.add_argument("--stability-score-thresh", type=float, default=0.95)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    # Set pools before torch/model initialization, including linked BLAS pools.
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=args.threads)
    except ImportError:
        pass
    cv2.setNumThreads(1)
    if args.sam_source is not None:
        sys.path.insert(0, str(args.sam_source))
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch cannot access CUDA")
    if args.points_per_side < 1 or args.points_per_batch < 1:
        raise ValueError("Point counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    wanted = set(args.frames.split(",")) if args.frames else None
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and (wanted is None or p.stem in wanted))
    if wanted and wanted != {p.stem for p in images}:
        raise ValueError(f"Requested frames missing: {wanted - {p.stem for p in images}}")
    if not images:
        raise ValueError("No input images")
    config = {"policy": POLICY, "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest_file(args.checkpoint),
              "images": str(args.images.resolve()), "model": "sam_vit_h", "device": device, "torch": torch.__version__,
              "points_per_side": args.points_per_side, "points_per_batch": args.points_per_batch,
              "pred_iou_thresh": args.pred_iou_thresh, "stability_score_thresh": args.stability_score_thresh,
              "crop_n_layers": 0, "threads": args.threads,
              "coordinate_system": "native image pixel coordinates; RGB HWC input; no external resizing",
              "raw_mask_encoding": "np.packbits(C-order flattened binary mask, bitorder=big); unpack count=H*W"}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["fingerprint"] = fingerprint
    config_path = args.output / "config.json"
    if config_path.exists() and args.resume:
        old = json.loads(config_path.read_text())
        if old.get("fingerprint") != fingerprint:
            raise ValueError("Existing cache configuration differs; choose another --output directory")
    atomic_json(config_path, config)
    pending = []
    for path in images:
        target = args.output / (path.stem + ".npz")
        if args.resume and target.exists():
            with np.load(target, allow_pickle=False) as cache:
                meta = json.loads(str(cache["metadata_json"]))
                ok = meta.get("config_fingerprint") == fingerprint and meta.get("image_sha256") == digest_file(path)
            if ok:
                print(json.dumps({"frame": path.stem, "status": "cached"}), flush=True)
                continue
        pending.append(path)
    if not pending:
        return
    t = time.perf_counter()
    print(json.dumps({"status": "loading_model", "device": device, "pending_frames": len(pending)}), flush=True)
    model = sam_model_registry["vit_h"](checkpoint=str(args.checkpoint)).to(device=device)
    model.eval()
    generator = SamAutomaticMaskGenerator(model, points_per_side=args.points_per_side, points_per_batch=args.points_per_batch,
                                         pred_iou_thresh=args.pred_iou_thresh, stability_score_thresh=args.stability_score_thresh,
                                         crop_n_layers=0, min_mask_region_area=64, output_mode="binary_mask")
    load_seconds = time.perf_counter() - t
    print(json.dumps({"status": "model_ready", "seconds": load_seconds, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}), flush=True)
    # Instrument encoder and decoding progress without modifying installed SAM.
    original_set_image = generator.predictor.set_image
    def timed_set_image(*a, **kw):
        et = time.perf_counter()
        result = original_set_image(*a, **kw)
        print(json.dumps({"status": "image_encoded", "seconds": time.perf_counter() - et}), flush=True)
        return result
    generator.predictor.set_image = timed_set_image
    original_process_batch = generator._process_batch
    progress = {"n": 0}
    def timed_batch(*a, **kw):
        result = original_process_batch(*a, **kw)
        progress["n"] += 1
        if progress["n"] == 1 or progress["n"] % 8 == 0:
            print(json.dumps({"status": "prompt_batches", "done": progress["n"], "total": int(np.ceil(args.points_per_side ** 2 / generator.points_per_batch))}), flush=True)
        return result
    generator._process_batch = timed_batch
    for path in pending:
        begin = time.perf_counter()
        progress["n"] = 0
        image = np.asarray(Image.open(path).convert("RGB"))
        print(json.dumps({"status": "frame_started", "frame": path.stem, "shape": list(image.shape)}), flush=True)
        while True:
            try:
                with torch.inference_mode():
                    anns = generator.generate(image)
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or generator.points_per_batch == 1:
                    raise
                generator.points_per_batch = max(1, generator.points_per_batch // 2)
                generator.predictor.reset_image()
                if device == "cuda":
                    torch.cuda.empty_cache()
                print(json.dumps({"status": "retry_smaller_batch", "points_per_batch": generator.points_per_batch}), flush=True)
        generated = time.perf_counter()
        arrays, stats = make_regions(anns, image.shape[:2])
        meta = {"config_fingerprint": fingerprint, "frame": path.stem, "image_path": str(path.resolve()), "image_sha256": digest_file(path),
                "image_shape": list(image.shape[:2]), "mask_shape": list(image.shape[:2]), "image_to_mask_scale_xy": [1.0, 1.0],
                "sam_generate_seconds": generated - begin, "postprocess_seconds": time.perf_counter() - generated,
                "model_load_seconds": load_seconds, "actual_points_per_batch": generator.points_per_batch,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "policy": POLICY, **stats}
        arrays["metadata_json"] = np.asarray(json.dumps(meta, ensure_ascii=False))
        target = args.output / (path.stem + ".npz")
        temporary = args.output / (path.stem + ".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(target)
        preview(image, arrays["labels"], args.output / (path.stem + "_preview.png"))
        meta["total_seconds"] = time.perf_counter() - begin
        atomic_json(args.output / (path.stem + ".json"), meta)
        print(json.dumps({"status": "frame_done", "frame": path.stem, **stats, "seconds": meta["total_seconds"], "peak_rss_mib": meta["peak_rss_mib"]}), flush=True)


if __name__ == "__main__":
    main()
