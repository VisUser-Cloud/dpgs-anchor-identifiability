"""Fuse the propagated frozen DTU depth maps into meshes and score their geometry."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import open3d as o3d
import torch

from anchor_probe import retained_indices
from run_frozen_dtu import ROOT, SCORES, load_propagation_geometry, load_views, measure_pair, pair_pose, propagate, propagation_inputs


def volume_for_views(depths, views):
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(
        voxel_length=0.002, sdf_trunc=0.01, color_type=integration.TSDFVolumeColorType.NoColor,
    )
    for depth, view in zip(depths, views):
        rgb = np.asarray(view.rgb.permute(1, 2, 0).cpu().numpy() * 255, dtype=np.uint8)
        image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(np.ascontiguousarray(depth, dtype=np.float32)),
            depth_scale=1, depth_trunc=4, convert_rgb_to_intensity=False,
        )
        k = view.intrinsic.cpu().numpy()
        height, width = depth.shape
        camera = o3d.camera.PinholeCameraIntrinsic(width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        rt = np.eye(4)
        rt[:3, :3], rt[:3, 3] = view.rotation.cpu().numpy(), view.translation.cpu().numpy()
        volume.integrate(image, camera, rt)
    mesh = volume.extract_triangle_mesh()
    segments, sizes, _ = mesh.cluster_connected_triangles()
    if len(sizes):
        mesh.remove_triangles_by_mask(np.asarray(segments) != np.asarray(sizes).argmax())
        mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise RuntimeError("TSDF did not contain a surface")
    return mesh


def match_budget_set(ref, views, graphics, seed):
    _, src = min(
        ((float(pair_pose(ref, src)[1].norm()), src) for src in views if src is not ref),
        key=lambda pair: pair[0],
    )
    values = measure_pair(ref, src, seed)
    results = {}
    buffer = propagation_inputs(ref, graphics)
    if values is None:
        for method in ("original", *SCORES):
            results[method] = (ref.depth.cpu().numpy(), 0)
        return src.name, results
    ids = torch.nonzero(values["eligible"]).flatten()
    count = round(len(ids) * 0.7)
    unscored = torch.nonzero(values["unscored"]).flatten()
    for method in ("original", *SCORES):
        if method == "original":
            idx = torch.nonzero(values["base"]).flatten()
        else:
            idx = torch.cat((ids[retained_indices(values[method][ids], count)], unscored))
        mask = torch.zeros_like(ref.truth_mask)
        mask[tuple(values["xy"][idx].T)] = True
        z, active = propagate(ref.depth, mask, *buffer, 10)
        merged = torch.where(active & torch.isfinite(z) & (z > 0.1), z, ref.depth)
        results[method] = (merged.cpu().numpy(), len(idx))
    return src.name, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scans", nargs="+", type=int, default=[24, 83])
    parser.add_argument("--split", default="large_overlap")
    parser.add_argument("--resolution", type=int, default=8)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.data.resolve()
    path = ROOT / "upstream" / "scene" / "colmap_loader.py"
    spec = importlib.util.spec_from_file_location("official_colmap_loader", path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    geometry = load_propagation_geometry()
    for scan in args.scans:
        views, millimeters = load_views(root, args.split, scan, args.resolution, device, loader, None)
        with np.load(root / args.split / f"scan{scan}" / "cameras.npz", allow_pickle=False) as calibration:
            scale_mat = calibration["scale_mat_0"]
        matches = [match_budget_set(ref, views, geometry, seed=20261124 + scan * 10 + idx)
                   for idx, ref in enumerate(views)]
        for method in ("original", *SCORES):
            case = (args.output / f"scan{scan}" / method).resolve()
            case.mkdir(parents=True, exist_ok=True)
            depths = [results[method][0] for _, results in matches]
            mesh = volume_for_views(depths, views)
            mesh.transform(scale_mat)
            output = case / "mesh_world.ply"
            if not o3d.io.write_triangle_mesh(str(output), mesh):
                raise RuntimeError(f"Unable to export {output}")
            anchors = [results[method][1] for _, results in matches]
            meta = dict(
                scan=scan, method=method, split=args.split, resolution=args.resolution,
                calibration_scale_mm=millimeters, per_view_anchor_count=anchors,
                directed_pairs=[(view.name, src) for view, (src, _) in zip(views, matches)],
                vertices=len(mesh.vertices), triangles=len(mesh.triangles),
                propagation_rounds=10, volume_voxel_size=0.002, tsdf_truncation=0.01, depth_truncation=4,
                depth_source="official COLMAP initialization projected to the three input cameras",
            )
            (case / "case.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"scan{scan} {method}: {len(mesh.triangles)} triangles, seeds={anchors}", flush=True)
            cmd = [
                sys.executable, str(ROOT / "upstream/scripts/dtu_eval/eval.py"),
                "--data", str(output), "--scan", str(scan), "--mode", "mesh",
                "--dataset_dir", str(root), "--vis_out_dir", str(case), "--skip_visualization",
            ]
            subprocess.run(cmd, check=True)
            print((case / "results.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
