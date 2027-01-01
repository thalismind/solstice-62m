"""Estimate the depth, segmentation or pose maps of a set of sprites, for train_controlnet.py --maps.

    python research/controlnet/estimate.py depth --data my-sprites --out maps/depth.npz
    python research/controlnet/estimate.py pose --data my-sprites --out maps/pose.npz --least 0.7

The sprite is enlarged 16 times, smoothly, on grey, and shown to a model made for photographs: Depth Anything V2
Small, SAM 2.1 (small) or ViTPose+ (large), all Apache-2.0. --least drops poses the detector is less sure of (the mean of its
17 scores); use it on sets where every sprite is one person. --data and --data-ids are as in train_lora.py.
"""
import argparse
from types import SimpleNamespace

import controlnet as C  # noqa: F401 - puts the repository on the path
import maps as M
import numpy as np
import torch
from PIL import Image

import train_lora as T

MODELS = {"depth": "depth-anything/Depth-Anything-V2-Small-hf", "segmentation": "facebook/sam2.1-hiera-small",
          "pose": "usyd-community/vitpose-plus-large"}
SCALE = 16


def enlarge(rgba, how=Image.Resampling.BICUBIC):
    """Smooth, not hard pixels: these models read hard pixels as flat tiles, and then depth becomes a plain ramp from top to
    bottom and most parts go missing. Colour is weighted by alpha, so clear pixels leave no fringe."""
    colour = rgba.astype(np.float32)
    colour[..., :3] *= colour[..., 3:] / 255
    big = np.stack([np.asarray(Image.fromarray(colour[..., c]).resize((32 * SCALE,) * 2, how))
                    for c in range(4)], -1)
    page = big[..., :3] + (1 - (big[..., 3:] / 255).clip(0, 1)) * np.array((150, 155, 160), np.float32)
    return Image.fromarray(page.clip(0, 255).astype(np.uint8))


def cells(x):
    """[..., H, W] of an enlarged picture -> the mean of every sprite pixel."""
    x = torch.nn.functional.interpolate(x[:, None].float(), size=(32 * SCALE,) * 2, mode="bilinear", align_corners=False)
    return torch.nn.functional.avg_pool2d(x, SCALE)[:, 0]


class Depth:
    def __init__(self, name, device):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.read, self.device = AutoImageProcessor.from_pretrained(name), device
        self.model = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()

    def __call__(self, rgba):
        d = self.model(**self.read(images=enlarge(rgba), return_tensors="pt").to(self.device)).predicted_depth
        d, inside = cells(d)[0].cpu().numpy(), rgba[..., 3] > 127
        low, high = d[inside].min(), d[inside].max()
        return (np.where(inside, 0.1 + 0.9 * (d - low) / max(high - low, 1e-6), 0) * 255).round().astype(np.uint8)


class Segmentation:
    """Regions from a point on every third pixel: masks SAM is sure of, without near copies, small ones on top."""

    def __init__(self, name, device):
        from transformers import Sam2Model
        self.device = device
        self.model = Sam2Model.from_pretrained(name).to(device).eval()

    def __call__(self, rgba, sure=0.6, same=0.7, least=5):
        inside = rgba[..., 3] > 127
        ys, xs = np.nonzero(inside)
        pick = (ys % 3 == 1) & (xs % 3 == 1)
        if not pick.any():   # smaller than the grid
            return inside.astype(np.uint8)
        # the model's own preparation (1024 px, ImageNet mean and spread), done here because its processor needs torchvision
        page = torch.from_numpy(np.asarray(enlarge(rgba)).copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        page = torch.nn.functional.interpolate(page, size=(1024, 1024), mode="bilinear", align_corners=False)
        mean, spread = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
        points = torch.tensor(np.stack([xs[pick], ys[pick]], -1) + 0.5, device=self.device).float() * (1024 / 32)
        with torch.autocast("cuda", torch.bfloat16, enabled=page.is_cuda):
            out = self.model(pixel_values=(page - mean) / spread, input_points=points[None, :, None],
                             input_labels=torch.ones(1, len(points), 1, dtype=torch.int, device=self.device))
        masks, scores = out.pred_masks[0].flatten(0, 1).float(), out.iou_scores[0].flatten().float().cpu()
        found = (torch.nn.functional.adaptive_avg_pool2d(masks.sigmoid(), 32).cpu().numpy() > 0.5) & inside
        kept = []
        for i in scores.argsort(descending=True).tolist():
            m = found[i]
            if scores[i] < sure or m.sum() < least:
                continue
            if all((m & k).sum() / (m | k).sum() < same for k in kept):
                kept.append(m)
        regions = inside.astype(np.uint8)   # 1: inside the shape, in no region of its own
        for n, m in enumerate(sorted(kept, key=lambda m: -m.sum())[:250]):
            regions[m] = n + 2
        return regions


class Pose:
    def __init__(self, name, device):
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        self.read, self.device = AutoProcessor.from_pretrained(name), device
        self.model = VitPoseForPoseEstimation.from_pretrained(name).to(device).eval()

    def __call__(self, rgba):
        """Found twice, on the smooth and on the hard-pixel enlargement: the surer one counts."""
        return max((self.find(rgba, how) for how in (Image.Resampling.BICUBIC, Image.Resampling.NEAREST)), key=lambda r: r[1])

    def find(self, rgba, how):
        ys, xs = np.nonzero(rgba[..., 3] > 127)
        x0, y0 = xs.min(), ys.min()
        box = [[[v * SCALE for v in (x0, y0, xs.max() + 1 - x0, ys.max() + 1 - y0)]]]
        given = self.read(enlarge(rgba, how), boxes=box, return_tensors="pt").to(self.device)
        out = self.model(**given, dataset_index=torch.zeros(1, dtype=torch.long, device=self.device))   # 0: its COCO head
        r = self.read.post_process_pose_estimation(out, boxes=box)[0][0]
        return coco_joints((r["keypoints"] / SCALE).cpu().numpy()), r["scores"].mean().item()


def coco_joints(k):
    """COCO's 17 points -> the 15 joints. Head: between eyes and ears. Neck: between the shoulders. The ankle point moves down
    0.7 px, into the foot."""
    j = np.ones((15, 3), np.float32)
    j[0, :2], j[1, :2], j[2, :2] = k[1:5].mean(0), k[0], k[5:7].mean(0)
    for first, points in ((3, (6, 8, 10)), (6, (5, 7, 9)), (9, (12, 14, 16)), (12, (11, 13, 15))):
        j[first:first + 3, :2] = k[list(points)]
    j[[11, 14], 1] += 0.7
    j[:, :2] = j[:, :2].clip(0, 32)
    return j


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=MODELS)
    p.add_argument("--data", required=True)
    p.add_argument("--data-ids", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--estimator", default="", help="another checkpoint of the same kind (default: the ones above)")
    p.add_argument("--least", type=float, default=0.0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    device = T.G.resolve_device(a.device)
    images, _, names, _ = T.read_data(SimpleNamespace(data=a.data, data_ids=a.data_ids))
    run = {"depth": Depth, "segmentation": Segmentation, "pose": Pose}[a.kind](a.estimator or MODELS[a.kind], device)
    kept, found, scores = [], [], []
    with torch.inference_mode():
        for i, (name, rgba) in enumerate(zip(names, images)):
            m = run(rgba)
            if a.kind == "pose":
                m, score = m
                if score < a.least:
                    continue
                scores.append(score)
            kept.append(name)
            found.append(m)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(names)}", flush=True)
    np.savez_compressed(a.out, kind=a.kind, names=np.array(kept), maps=np.stack(found), scores=np.array(scores))
    print(f"{len(kept)} of {len(names)} {a.kind} maps in {a.out}", flush=True)


if __name__ == "__main__":
    main()
