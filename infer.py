import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from config import RASplatConfig
from lib.experiment import load_checkpoint, save_json
from lib.human_loader import StereoHumanDataset
from lib.network import RASplatModel
from lib.rendering import render_novel_view


def validate_args(args):
    data_root = Path(args.data_root)
    if not (data_root / "img").is_dir():
        raise FileNotFoundError(
            f"--data-root must point to a test split containing img/: {data_root}"
        )
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"--checkpoint does not exist: {checkpoint}")


class RASplatInference:
    """Single-GPU inference for novel-view RGB and optional inverse depth."""

    def __init__(self, cfg, checkpoint, output, save_depth=False, depth_only=False):
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.output = Path(output)
        self.save_depth = save_depth
        self.depth_only = depth_only
        self.dataset = StereoHumanDataset(cfg.dataset, phase="test")
        self.model = RASplatModel(cfg, with_gaussian=True).to(self.device)
        load_checkpoint(checkpoint, self.model, self.device)
        self.model.eval()

        if not depth_only:
            (self.output / "novel_view").mkdir(parents=True, exist_ok=True)
        if save_depth:
            for directory in (
                "depth/rectified/lmain",
                "depth/rectified/rmain",
                "depth/original/lmain",
                "depth/original/rmain",
            ):
                (self.output / directory).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _batch_source_view(view, device):
        return {
            name: value.unsqueeze(0).to(device) if torch.is_tensor(value) else value
            for name, value in view.items()
        }

    @staticmethod
    def _batch_novel_view(view, device):
        batched = {}
        matrix_keys = {
            "img",
            "extr",
            "world_view_transform",
            "full_proj_transform",
            "camera_center",
        }
        for name, value in view.items():
            if torch.is_tensor(value):
                if name in matrix_keys:
                    value = value.unsqueeze(0)
                batched[name] = value.to(device)
            elif isinstance(value, (int, np.integer)):
                batched[name] = torch.tensor([int(value)], device=device)
            elif isinstance(value, (float, np.floating)):
                batched[name] = torch.tensor(
                    [float(value)],
                    dtype=torch.float32,
                    device=device,
                )
            else:
                batched[name] = value
        return batched

    def _prepare_item(self, index, source_views, novel_view):
        data = self.dataset.get_test_item(index, source_id=source_views)
        data["novel_view"] = self.dataset.get_novel_view_tensor(
            data["name"],
            novel_view,
        )
        for view in ("lmain", "rmain"):
            data[view] = self._batch_source_view(data[view], self.device)
        data["novel_view"] = self._batch_novel_view(
            data["novel_view"],
            self.device,
        )
        return data

    @torch.inference_mode()
    def run(self, source_views, novel_view, start=0, max_samples=None):
        stop = len(self.dataset)
        if max_samples is not None:
            stop = min(stop, start + max_samples)
        timings, records = [], []

        for index in tqdm(range(start, stop), desc="Inference"):
            data = self._prepare_item(index, source_views, novel_view)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()

            data, _, _ = self.model(data, is_train=False)
            if not self.depth_only:
                render_novel_view(data, self.cfg.dataset.bg_color)

            end_event.record()
            torch.cuda.synchronize()
            elapsed = float(start_event.elapsed_time(end_event))
            timings.append(elapsed)

            if self.save_depth:
                self._save_depths(data)
            if not self.depth_only:
                output_path = (
                    self.output
                    / "novel_view"
                    / f"{data['name']}_view{novel_view}.jpg"
                )
                image = (
                    data["novel_view"]["img_pred"][0]
                    .permute(1, 2, 0)
                    .clamp(0, 1)
                    .cpu()
                    .numpy()
                )
                cv2.imwrite(
                    str(output_path),
                    (image[:, :, ::-1] * 255).astype(np.uint8),
                )
                records.append(
                    {
                        "sample": data["name"],
                        "output": str(output_path),
                        "gpu_time_ms": elapsed,
                    }
                )

        payload = {
            "source_views": list(source_views),
            "novel_view": int(novel_view),
            "num_samples": len(timings),
            "average_gpu_time_ms": float(np.mean(timings)) if timings else 0.0,
            "median_gpu_time_ms": float(np.median(timings)) if timings else 0.0,
            "records": records,
        }
        save_json(self.output / "inference.json", payload)

    def _save_depths(self, data):
        for view in ("lmain", "rmain"):
            rectified = (
                data[view]["depth"][0, 0]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            rectified = np.nan_to_num(rectified).astype(np.float32)
            original = self._project_original_inverse_depth(data, view)
            self._save_depth(rectified, self.output / "depth/rectified" / view / data["name"])
            self._save_depth(original, self.output / "depth/original" / view / data["name"])

    @staticmethod
    def _project_original_inverse_depth(data, view):
        xyz = data[view]["xyz"][0].detach().float().cpu().numpy()
        valid = data[view]["pts_valid"][0].detach().bool().cpu().numpy()
        xyz = xyz[valid]
        intrinsic = data[view]["intr_ori"][0].detach().cpu().numpy()
        extrinsic = data[view]["extr_ori"][0].detach().cpu().numpy()
        height = int(data["novel_view"]["height"][0].item())
        width = int(data["novel_view"]["width"][0].item())
        output = np.zeros((height, width), dtype=np.float32)
        if not len(xyz):
            return output

        camera = xyz @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        positive = camera[:, 2] > 1e-8
        camera = camera[positive]
        if not len(camera):
            return output

        z = camera[:, 2]
        x = np.floor(intrinsic[0, 0] * camera[:, 0] / z + intrinsic[0, 2]).astype(np.int64)
        y = np.floor(intrinsic[1, 1] * camera[:, 1] / z + intrinsic[1, 2]).astype(np.int64)
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        np.maximum.at(output, (y[inside], x[inside]), (1.0 / z[inside]).astype(np.float32))
        return output

    @staticmethod
    def _save_depth(depth, stem):
        stem = Path(stem)
        np.save(f"{stem}.npy", depth.astype(np.float32))
        depth_png = np.clip(depth, 0.0, (2**16 - 1) / (2.0**15))
        cv2.imwrite(
            f"{stem}.png",
            np.round(depth_png * (2.0**15)).astype(np.uint16),
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Single-GPU RASplat inference")
    parser.add_argument("--config", default="config/stage2.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="outputs/inference")
    parser.add_argument("--source-views", type=int, nargs=2, default=[0, 1])
    parser.add_argument("--novel-view", type=int, default=3)
    parser.add_argument("--val-iters", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--save-depth", action="store_true")
    parser.add_argument("--depth-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    validate_args(args)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    )
    cfg = RASplatConfig().load(args.config).get_cfg()
    cfg.defrost()
    cfg.batch_size = 1
    cfg.dataset.test_data_root = args.data_root
    cfg.dataset.source_id = args.source_views
    cfg.dataset.use_processed_data = False
    if args.val_iters is not None:
        cfg.raft.val_iters = args.val_iters
    cfg.freeze()
    Path(args.output).mkdir(parents=True, exist_ok=True)

    RASplatInference(
        cfg,
        args.checkpoint,
        args.output,
        save_depth=args.save_depth,
        depth_only=args.depth_only,
    ).run(
        source_views=args.source_views,
        novel_view=args.novel_view,
        start=args.start,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
