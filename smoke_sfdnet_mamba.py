#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SFDNet Spatial-Mamba + HBB one-step smoke test on SODA-D.

The Mamba backbone is registered by ``detection/model.py``, which is imported
explicitly here. The official config points ``backbone.pretrained`` at an
author-specific path, so this smoke test disables pretrained loading by
default and random-initializes the model.

Example (inside the ``sfdnet310`` environment):

    cd ~/project/SFDNet
    python smoke_sfdnet_mamba.py --steps 2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DETECTION_DIR = ROOT / "detection"
DEFAULT_CONFIG = DETECTION_DIR / "configs/SFDNet/sodad/SFDNet_Mamba.py"
VARIANT = "mamba"

if str(DETECTION_DIR) not in sys.path:
    sys.path.insert(0, str(DETECTION_DIR))

from mmengine.config import Config  # noqa: E402
from mmengine.optim import AmpOptimWrapper, OptimWrapper  # noqa: E402
from mmengine.runner import Runner  # noqa: E402
from mmdet.registry import MODELS  # noqa: E402
from mmdet.utils import register_all_modules  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SFDNet Spatial-Mamba + HBB single-batch SODA-D training smoke test"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="SFDNet SODA-D config path",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="optional dataset root override (contains divData and rawData)",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=8,
        help="epoch value passed to train_step; 8 activates ASD and CPD on SODA-D",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--steps",
        type=int,
        default=2,
        help="number of optimizer steps; the first step is treated as warm-up",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="disable AMP and use plain OptimWrapper",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="optional Spatial-Mamba checkpoint path; default: random init",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "smoke_results" / "smoke_sfdnet_mamba_sodad.json",
        help="path to write the JSON result summary",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def override_data_root(ds_cfg, new_root: str) -> None:
    """Update data_root and the absolute ori_ann_file if it was configured."""
    root = str(Path(new_root).expanduser())
    old_ori = str(ds_cfg.get("ori_ann_file", ""))
    if old_ori:
        parts = Path(old_ori).parts
        if "rawData" in parts:
            idx = parts.index("rawData")
            ds_cfg.ori_ann_file = str(Path(root).joinpath(*parts[idx:]))
    ds_cfg.data_root = root


def make_optim_wrapper(model, cfg, use_amp: bool):
    opt_cfg = cfg.optim_wrapper.optimizer
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(opt_cfg["lr"]),
        momentum=float(opt_cfg["momentum"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )
    clip_cfg = cfg.optim_wrapper.get("clip_grad", None)
    clip_grad = dict(clip_cfg) if clip_cfg else None
    if use_amp:
        return AmpOptimWrapper(optimizer=optimizer, clip_grad=clip_grad)
    return OptimWrapper(optimizer=optimizer, clip_grad=clip_grad)


def write_summary(path: Path, summary: dict) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    register_all_modules()

    # Importing model.py registers the custom MM_SpatialMamba backbone with
    # MMDetection's registry. It must happen before MODELS.build(cfg.model).
    import model  # noqa: F401

    cfg = Config.fromfile(str(args.config))

    if args.data_root:
        override_data_root(cfg.train_dataloader.dataset, args.data_root)

    # The official config points to an author-only absolute checkpoint path.
    # Weight values do not affect the smoke test, so random init is the safe
    # default. Pass --pretrained to use a local checkpoint for a later test.
    cfg.model.backbone.pretrained = args.pretrained

    cfg.train_dataloader.batch_size = args.batch_size
    cfg.train_dataloader.num_workers = args.num_workers
    cfg.train_dataloader.persistent_workers = bool(args.num_workers)

    train_loader = Runner.build_dataloader(cfg.train_dataloader)
    dataset_len = len(train_loader.dataset)
    max_epochs = int(cfg.train_cfg.max_epochs)

    model_obj = MODELS.build(cfg.model).cuda()
    model_obj.train()
    params_m = sum(p.numel() for p in model_obj.parameters()) / 1e6
    optim_wrapper = make_optim_wrapper(model_obj, cfg, use_amp=not args.no_amp)

    device_props = torch.cuda.get_device_properties(0)
    summary = {
        "status": "running",
        "variant": VARIANT,
        "config": str(args.config),
        "device": torch.cuda.get_device_name(0),
        "device_total_vram_gb": round(device_props.total_memory / 1024**3, 3),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "amp": not args.no_amp,
        "pretrained": args.pretrained,
        "epoch": args.epoch,
        "batch_size": args.batch_size,
        "requested_steps": args.steps,
        "dataset_len": dataset_len,
        "max_epochs": max_epochs,
        "params_m": round(params_m, 4),
        "step_seconds": [],
        "data_seconds": [],
    }

    data_iter = iter(train_loader)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        for step in range(args.steps):
            t_data = time.perf_counter()
            batch = next(data_iter)
            data_seconds = time.perf_counter() - t_data

            torch.cuda.synchronize()
            t_step = time.perf_counter()
            log_vars = model_obj.train_step(
                args.epoch, batch, optim_wrapper=optim_wrapper
            )
            torch.cuda.synchronize()
            step_seconds = time.perf_counter() - t_step

            logs = {
                k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
                for k, v in log_vars.items()
            }
            summary["step_seconds"].append(round(step_seconds, 6))
            summary["data_seconds"].append(round(data_seconds, 6))
            summary.setdefault("logs", []).append(
                {k: round(v, 8) for k, v in logs.items()}
            )
            print(
                f"[step {step + 1}/{args.steps}] "
                f"data={data_seconds:.3f}s step={step_seconds:.3f}s "
                f"peak_alloc={torch.cuda.max_memory_allocated() / 1024**3:.3f}GB"
            )

        # The first step includes CUDA lazy initialization / kernel warm-up.
        steady_steps = summary["step_seconds"][1:] or summary["step_seconds"]
        steady_data = summary["data_seconds"][1:] or summary["data_seconds"]
        mean_step = sum(steady_steps) / len(steady_steps)
        mean_data = sum(steady_data) / len(steady_data)
        steps_per_epoch = math.ceil(dataset_len / args.batch_size)
        gpu_hours = mean_step * steps_per_epoch * max_epochs / 3600
        wall_hours = (mean_step + mean_data) * steps_per_epoch * max_epochs / 3600
        wall_hours_plus20 = wall_hours * 1.2

        summary.update(
            status="ok",
            peak_memory_allocated_gb=round(
                torch.cuda.max_memory_allocated() / 1024**3, 3
            ),
            peak_memory_reserved_gb=round(
                torch.cuda.max_memory_reserved() / 1024**3, 3
            ),
            mean_step_seconds=round(mean_step, 6),
            mean_data_seconds=round(mean_data, 6),
            steps_per_epoch=steps_per_epoch,
            estimated_hours_gpu_only_same_bs=round(gpu_hours, 2),
            estimated_hours_wall_serial_data_same_bs=round(wall_hours, 2),
            estimated_hours_wall_serial_data_same_bs_plus20pct=round(
                wall_hours_plus20, 2
            ),
            over_24h_same_bs_plus20pct=wall_hours_plus20 > 24,
        )
        print("SMOKE OK")

    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
            "out of memory" in str(exc).lower()
        )
        if not is_oom:
            raise
        summary.update(
            status="oom",
            error=str(exc),
            peak_memory_allocated_gb=round(
                torch.cuda.max_memory_allocated() / 1024**3, 3
            ),
            peak_memory_reserved_gb=round(
                torch.cuda.max_memory_reserved() / 1024**3, 3
            ),
        )
        print("SMOKE OOM")

    write_summary(args.out, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
