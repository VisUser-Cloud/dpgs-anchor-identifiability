"""Vary camera translation while holding geometry, texture and corruption fixed."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from anchor_probe import homogeneous, photometric_profile, score_margin
from run_frozen_dtu import View, diagnostics, load_propagation_geometry, measure_pair, propagation_diagnostics, propagation_inputs, write_rows


FOCAL = 600.0
WIDTH, HEIGHT = 384, 160
BASELINES_M = (0.0, 0.03, 0.09, 0.20)
TEXTURES = ("aperiodic", "periodic", "weak")
SEEDS = (11, 31, 52, 73, 95, 117)


def make_texture(x, y, seed, style):
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, (3, 6))
    if style == "periodic":
        frequencies = ((1 / 7, 0), (0, 1 / 11), (1 / 7, 1 / 11), (2 / 7, 0), (0, 2 / 11), (2 / 7, 1 / 11))
    else:
        frequencies = ((0.094, 0.014), (-0.058, 0.11), (0.079, 0.166), (0.118, -0.151), (0.136, 0.14), (-0.231, 0.039))
    amplitude = 0.018 if style == "weak" else 0.076
    channels = []
    for phase in phases:
        signal = [np.sin(2 * np.pi * (fx * x + fy * y) + p) for (fx, fy), p in zip(frequencies, phase)]
        channels.append(np.clip(0.5 + amplitude * np.sum(signal, axis=0), 0, 1))
    return np.stack(channels)


def distorted_depth(x, y, camera_x, phase):
    """Intersect rays with a single smooth, perturbed depth surface."""
    z = np.ones_like(x, dtype=np.float32)
    for _ in range(12):
        u = x * z + FOCAL * camera_x
        v = y * z
        field = 0.022 * np.sin(u / 19 + phase[0]) * np.cos(v / 17 + phase[1])
        field += 0.012 * np.sin((u + 0.7 * v) / 23 + phase[2])
        z = 1 + field
    return z


def make_view(camera_x, view_id, seed, texture, device):
    pixel_y, pixel_x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    x, y = pixel_x - WIDTH / 2, pixel_y - HEIGHT / 2
    rng = np.random.default_rng(seed * 100 + view_id)
    rgb = make_texture(x + FOCAL * camera_x, y, seed, texture)
    rgb = np.clip(rgb + rng.normal(0, 0.005, rgb.shape), 0, 1)
    distortion = np.random.default_rng(seed + 1000).uniform(0, 2 * np.pi, 3)
    z = distorted_depth(x, y, camera_x, distortion)
    normal = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    normal[:, :, 2] = -1
    region = (np.abs(x) <= 55) & (np.abs(y) <= 60)
    truth_mask = region & ((pixel_x.astype(int) % 2 == 0) | (pixel_y.astype(int) % 2 == 0))

    def tensor(value):
        return torch.tensor(value, device=device, dtype=torch.float32)

    return View(
        ("center", "left", "right")[view_id], tensor(rgb), tensor(normal),
        tensor([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]]),
        tensor(np.eye(3)), tensor([-camera_x, 0, 0]), tensor(z), tensor(normal), tensor(z),
        tensor(np.ones_like(z)), torch.as_tensor(truth_mask, device=device),
    )


def verify_geometry(device):
    ref = make_view(0, 0, 11, "aperiodic", device)
    p = torch.tensor([[192.0, 80.0], [215.0, 75.0]], device=device)
    z = torch.ones(2, device=device)
    n = torch.tensor([[0.0, 0.0, -1.0]] * 2, device=device)
    for baseline in (0.0, 0.09):
        src = make_view(baseline, 2, 11, "aperiodic", device)
        costs, valid, shift, _ = photometric_profile(
            ref.rgb, src.rgb, p, z, n, torch.linalg.inv(ref.intrinsic),
            src.intrinsic, src.rotation, src.translation,
        )
        torch.testing.assert_close(shift, torch.full_like(shift, FOCAL * baseline * 0.01 / 0.99), atol=1e-4, rtol=1e-4)
        assert valid.all()
        if baseline == 0:
            torch.testing.assert_close(score_margin(costs), torch.zeros_like(shift), rtol=0, atol=1e-7)
    assert torch.allclose(homogeneous(p)[:, 2], z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    verify_geometry(device)
    graphics = load_propagation_geometry()
    risk, propagation, pools = [], [], []
    for texture, baseline, seed in itertools.product(TEXTURES, BASELINES_M, SEEDS):
        ref = make_view(0.0, 0, seed, texture, device)
        views = [make_view(camera_x, index, seed, texture, device) for index, camera_x in enumerate((-baseline, baseline), 1)]
        # Use the same reference and evaluation support at every camera baseline.
        buffers = propagation_inputs(ref, graphics)
        for src in views:
            info = dict(texture=texture, baseline_m=baseline, seed=seed, reference=ref.name, source=src.name)
            values = measure_pair(ref, src, seed)
            if values is None:
                continue
            risk.extend(diagnostics(info, values, 1000.0))
            propagation.extend(propagation_diagnostics(info, ref, values, buffers, 1000.0, 10))
            domain = values["valid_truth"]
            accepted = values["base"] & domain
            rated = values["eligible"] & domain
            threshold = rated & (values["margin"] > 0.02)
            errs = values["relative_error"] > 0.01
            pools.append(dict(
                **info, sampled=int(domain.sum()), original=int(accepted.sum()), scored=int(rated.sum()),
                wrong_original=int((accepted & errs).sum()), absolute_gate=int(threshold.sum()),
                wrong_absolute_gate=int((threshold & errs).sum()),
                median_shift_px=float(values["gt_shift"][rated].median()) if rated.any() else None,
            ))
        if seed == SEEDS[-1]:
            print(f"{texture}, baseline={baseline:.2f} m, six surface corruptions complete", flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    write_rows(args.output / "risk.csv", risk)
    write_rows(args.output / "propagation.csv", propagation)
    write_rows(args.output / "candidate_pools.csv", pools)
    metadata = dict(
        focal_pixels=FOCAL, width=WIDTH, height=HEIGHT, baselines_m=BASELINES_M,
        true_depth_m=1.0, seed_values=SEEDS, textures=TEXTURES, capture_noise_sigma=0.005,
        check_pure_rotation="all seven patch costs equal with co-located cameras",
        device=device, torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
    )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
