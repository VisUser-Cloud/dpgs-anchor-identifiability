"""Evaluate anchor selection on identical frozen three-view DTU depth maps."""

import argparse
import ast
import csv
import importlib.util
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

from anchor_probe import (
    DEPTH_OFFSETS, MARGIN_THRESHOLD, depth_displacement, homogeneous, inside,
    photometric_profile, pixel_projection, retained_indices, sample, score_margin,
)


ROOT = Path(__file__).resolve().parent
RISK_THRESHOLD = 0.01
LOW_DISPLACEMENT = 1.0
RETENTIONS = (0.30, 0.50, 0.70, 0.90)
SCORES = ("confidence", "angle", "margin")


@dataclass
class View:
    name: str
    rgb: torch.Tensor
    prior_normal: torch.Tensor
    intrinsic: torch.Tensor
    rotation: torch.Tensor
    translation: torch.Tensor
    depth: torch.Tensor
    normal: torch.Tensor
    plane_distance: torch.Tensor
    truth: torch.Tensor
    truth_mask: torch.Tensor


def read_ply(path):
    scalar_types = {
        "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
        "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
    }
    with path.open("rb") as source:
        if source.readline().strip() != b"ply":
            raise ValueError(f"Invalid PLY {path}")
        encoding = source.readline().decode("ascii").split()[1]
        endian = {"binary_little_endian": "<", "binary_big_endian": ">"}[encoding]
        active = False
        count, fields = 0, []
        for line in source:
            parts = line.decode("ascii").split()
            if parts[0] == "element":
                active = parts[1] == "vertex"
                if active:
                    count = int(parts[2])
            elif active and parts[0] == "property":
                fields.append((parts[2], endian + scalar_types[parts[1]]))
            elif parts[0] == "end_header":
                break
        verts = np.fromfile(source, dtype=np.dtype(fields), count=count)
    xyz = np.column_stack([verts[k] for k in ("x", "y", "z")]).astype(np.float32)
    keys = ("nx", "ny", "nz")
    normals = np.column_stack([verts[k] for k in keys]) if all(k in verts.dtype.names for k in keys) else None
    return xyz, normals


def z_buffer(xyz, intrinsics, rotation, translation, shape):
    height, width = shape
    points = xyz @ rotation.T + translation
    front = np.isfinite(points).all(axis=1) & (points[:, 2] > 0.1)
    indices = np.flatnonzero(front)
    points = points[front]
    pix = (points @ intrinsics.T)[:, :2] / points[:, 2:3]
    xy = np.floor(pix + 0.5).astype(np.int32)
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    px, py = xy[valid].T
    index = px + width * py
    z = points[valid, 2]
    depth = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(depth, index, z)
    nearest = np.full(height * width, -1, dtype=np.int64)
    winners = z == depth[index]
    nearest[index[winners]] = indices[valid][winners]
    return depth.reshape(shape), nearest.reshape(shape)


def rasterize_initial_cloud(xyz, normals, prior, k, rotation, translation, shape):
    depth, nearest = z_buffer(xyz, k, rotation, translation, shape)
    valid = np.isfinite(depth)
    if not valid.any():
        raise ValueError("Initialization point cloud did not project into the image")
    distance, (y, x) = distance_transform_edt(~valid, return_indices=True)
    nearest = nearest[y, x]
    camera_points = xyz[nearest] @ rotation.T + translation
    if normals is None:
        normal = prior[y, x].copy()
    else:
        normal = normals[nearest] @ rotation.T
    magnitude = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = np.where(magnitude > 1e-5, normal / np.maximum(magnitude, 1e-5), prior)
    ygrid, xgrid = np.indices(shape, dtype=np.float32)
    ray = np.stack(((xgrid - k[0, 2]) / k[0, 0], (ygrid - k[1, 2]) / k[1, 1], np.ones(shape, np.float32)), axis=-1)
    normal = np.where((normal * ray).sum(-1, keepdims=True) < 0, normal, -normal)
    dot = (normal * ray).sum(-1)
    b = -(normal * camera_points).sum(-1)
    z = -b / np.where(np.abs(dot) > 0.15, dot, -1.0)
    supported = (distance <= 2.0) & (np.abs(dot) > 0.15) & (z > 0.1)
    return np.where(supported, z, 0), normal, b


def reference_depth(xyz, k, rotation, translation, shape):
    z, _ = z_buffer(xyz, k, rotation, translation, shape)
    valid = np.isfinite(z)
    lower = minimum_filter(z, size=3)
    upper = maximum_filter(np.where(valid, z, 0), size=3)
    with np.errstate(invalid="ignore", divide="ignore"):
        stable = (upper - lower) / lower < 0.01
    stable &= minimum_filter(valid, size=3)
    return np.where(valid, z, 0.0), valid & stable


def load_views(data, split, scan, scale, device, loader, snapshot):
    scene = data / split / f"scan{scan}"
    with np.load(scene / "cameras.npz", allow_pickle=False) as calibration:
        normalize = np.asarray(calibration["scale_mat_0"], dtype=np.float32)
    millimeters = float(normalize[0, 0])
    if not np.allclose(normalize[:3, :3], np.eye(3) * millimeters, atol=1e-5) or millimeters <= 0:
        raise ValueError("The DTU scale_mat_0 is expected to be a positive uniform scale")
    ground, _ = read_ply(data / "Points" / "stl" / f"stl{scan:03d}_total.ply")
    plane = loadmat(data / "ObsMask" / f"Plane{scan}.mat")["P"].reshape(4)
    ground = (ground[(ground @ plane[:3] + plane[3]) > 0] - normalize[:3, 3]) / millimeters
    cloud, normals = read_ply(scene / "dense" / "fused.ply")
    extrinsics = loader.read_extrinsics_binary(str(scene / "sparse/0/images.bin"))
    intrinsics = loader.read_intrinsics_binary(str(scene / "sparse/0/cameras.bin"))
    views = []
    for image in sorted(extrinsics.values(), key=lambda image: image.name):
        name = Path(image.name).stem
        camera = intrinsics[image.camera_id]
        width, height = camera.width // scale, camera.height // scale
        if camera.model not in {"SIMPLE_PINHOLE", "PINHOLE"}:
            raise ValueError(f"Unsupported calibration {camera.model}")
        fx = camera.params[0] * width / camera.width
        fy = camera.params[int(camera.model == "PINHOLE")] * height / camera.height
        k = np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], dtype=np.float32)
        r = loader.qvec2rotmat(image.qvec).astype(np.float32)
        t = image.tvec.astype(np.float32)
        with Image.open(scene / "images" / Path(image.name).name) as photo:
            rgb = np.array(photo.convert("RGB").resize((width, height)), dtype=np.float32) / 255.0
        prior = np.load(scene / "normals_metric3d" / f"{name}.npy", allow_pickle=False)
        if prior.shape[:2] != (height, width):
            n = torch.from_numpy(prior.astype(np.float32)).permute(2, 0, 1)[None]
            prior = F.interpolate(n, (height, width), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        prior = np.asarray(prior, dtype=np.float32)
        prior /= np.maximum(np.linalg.norm(prior, axis=2, keepdims=True), 1e-8)
        truth, truth_mask = reference_depth(ground, k, r, t, (height, width))
        if snapshot is None:
            depth, normal, b = rasterize_initial_cloud(cloud, normals, prior, k, r, t, (height, width))
        else:
            with np.load(snapshot / f"{name}.npz", allow_pickle=False) as render:
                depth = render["depth"]
                normal = render["normal"]
                b = render["plane_distance"]
            if depth.shape != truth.shape:
                raise ValueError(f"Snapshot size {depth.shape} differs from resized camera {truth.shape}")
        def cast(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        views.append(View(
            name, cast(rgb).permute(2, 0, 1), cast(prior), cast(k), cast(r), cast(t),
            cast(depth), cast(normal), cast(b), cast(truth), torch.as_tensor(truth_mask, device=device),
        ))
    if len(views) != 3:
        raise ValueError(f"Expected three views in {scene}; found {[view.name for view in views]}")
    return views, millimeters


def pair_pose(ref, src):
    rotation = src.rotation @ ref.rotation.T
    return rotation, src.translation - rotation @ ref.translation


@torch.no_grad()
def measure_pair(ref, src, seed):
    height, width = ref.depth.shape
    xy = torch.nonzero(torch.isfinite(ref.depth) & (ref.depth > 0.1))
    pixels = xy.flip(1).float()
    z = ref.depth[xy[:, 0], xy[:, 1]]
    inverse_k = torch.linalg.inv(ref.intrinsic)
    ray = homogeneous(pixels) @ inverse_k.T
    rotation, translation = pair_pose(ref, src)
    src_points = (ray * z[:, None]) @ rotation.T + translation
    src_xy = pixel_projection(src_points, src.intrinsic)
    src_has_depth = (torch.isfinite(src.depth) & (src.depth > 0.1)).float()
    map_z = sample(torch.nan_to_num(src.depth)[None], torch.nan_to_num(src_xy))[:, 0]
    valid_interp = sample(src_has_depth[None], torch.nan_to_num(src_xy))[:, 0] > 0.999
    src_back = src_points / src_points[:, 2:3] * map_z[:, None]
    ref_back = (src_back - translation) @ rotation
    rt_error = (pixel_projection(ref_back, ref.intrinsic) - pixels).norm(dim=-1)
    geometric = inside(src_xy, src.rgb) & (src_points[:, 2] > 0.1) & valid_interp & (rt_error < 1.0)
    chosen = torch.nonzero(geometric).flatten()
    if len(chosen) > 10000:
        local = np.random.default_rng(seed).choice(len(chosen), 10000, replace=False)
        chosen = chosen[torch.as_tensor(np.sort(local), device=chosen.device)]
    if not len(chosen):
        return None
    xy, pixels, z, ray = xy[chosen], pixels[chosen], z[chosen], ray[chosen]
    rows, cols = xy.T
    costs, support, nominal_shift, angle = photometric_profile(
        ref.rgb, src.rgb, pixels, z, ref.normal[rows, cols], inverse_k, src.intrinsic,
        rotation, translation, plane_distance=ref.plane_distance[rows, cols],
    )
    confidence = torch.exp(-rt_error[chosen]) * (1 - 0.5 * costs[:, 0])
    original = confidence > 0.6
    truth = ref.truth[rows, cols]
    valid_truth = ref.truth_mask[rows, cols]
    gt_shift = depth_displacement(ray, truth, src.intrinsic, rotation, translation)
    relative_error = (z - truth).abs() / truth.clamp_min(1e-8)
    return {
        "xy": xy, "confidence": confidence, "angle": angle, "margin": score_margin(costs),
        "base": original, "eligible": original & support, "unscored": original & ~support,
        "nominal_shift": nominal_shift, "gt_shift": gt_shift, "valid_truth": valid_truth,
        "relative_error": relative_error, "absolute_error": (z - truth).abs(),
    }


def diagnostics(info, values, mm_per_unit):
    truth = values["eligible"] & values["valid_truth"]
    groups = {
        "all": truth,
        "subpixel": truth & (values["gt_shift"] < LOW_DISPLACEMENT),
        "one_pixel_plus": truth & (values["gt_shift"] >= LOW_DISPLACEMENT),
    }
    for stratum, group in groups.items():
        idx = torch.nonzero(group).flatten()
        if not len(idx):
            continue
        for fraction in RETENTIONS:
            count = round(len(idx) * fraction)
            if count == 0:
                continue
            for method in SCORES:
                selected = idx[retained_indices(values[method][idx], count)]
                error = values["relative_error"][selected]
                yield dict(
                    **info, stratum=stratum, retention=fraction, method=method,
                    eligible=len(idx), selected=len(selected),
                    wrong=int((error > RISK_THRESHOLD).sum()),
                    absrel_pct=float(error.mean()) * 100,
                    mae_mm=float(values["absolute_error"][selected].mean()) * mm_per_unit,
                )


def propagation_inputs(ref, graphics):
    height, width = ref.depth.shape
    n = ref.prior_normal.permute(2, 0, 1)[None]
    normal_blocks = F.unfold(F.pad(n, (2, 2, 2, 2), mode="replicate"), (5, 5))
    normal_blocks = normal_blocks.reshape(1, 3, 25, height, width)
    edge = ((normal_blocks * normal_blocks[:, :, 12:13]).sum(dim=1) > 0.99).all(dim=1)
    xy = graphics.get_pos(ref.intrinsic, width, height)
    projected_depth_ratio = graphics.get_depth_candidate_weights(n, xy[None], 5, 2, 12)
    return projected_depth_ratio, edge


def propagate(depth, mask, ratios, straight, count):
    height, width = depth.shape
    current = torch.nan_to_num(depth)[None]
    active = mask[None].float()
    for _ in range(count):
        values = F.unfold(F.pad((current * active)[None], (2, 2, 2, 2), mode="replicate"), (5, 5))
        occupied = F.unfold(F.pad(active[None], (2, 2, 2, 2), mode="replicate"), (5, 5))
        candidates = ratios * values.reshape(1, 25, height, width)
        weights = ratios * occupied.reshape(1, 25, height, width)
        current = candidates.sum(1) / ((weights > 0).sum(1) + 1e-6)
        active = ((weights * straight[:, None]).mean(1) > 0.01).float()
    return current[0], active[0].bool()


def propagation_diagnostics(info, ref, values, buffers, mm_per_unit, rounds):
    eligible = torch.nonzero(values["eligible"]).flatten()
    count = round(0.70 * len(eligible))
    if not count:
        return
    pseudo_targets = {}
    coords = values["xy"]
    seeds = torch.zeros_like(ref.truth_mask)
    seeds[tuple(coords[values["base"]].T)] = True
    targets = ref.truth_mask & ~seeds
    for method in SCORES:
        selected = eligible[retained_indices(values[method][eligible], count)]
        keep = coords[torch.cat((selected, torch.nonzero(values["unscored"]).flatten()))]
        mask = torch.zeros_like(ref.truth_mask)
        mask[tuple(keep.T)] = True
        z, active = propagate(ref.depth, mask, *buffers, rounds)
        pseudo_targets[method] = (z, active & targets & torch.isfinite(z) & (z > 0), int(mask.sum()))
    common = torch.stack([active for _, active, _ in pseudo_targets.values()]).all(0)
    for method, (z, active, num_anchors) in pseudo_targets.items():
        error = (z[common] - ref.truth[common]).abs()
        yield dict(
            **info, method=method, anchors=num_anchors, truth_targets=int(targets.sum()),
            covered=int(active.sum()), common=int(common.sum()),
            common_mae_mm=float(error.mean()) * mm_per_unit if len(error) else None,
        )


def write_rows(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load_propagation_geometry():
    """Reuse the upstream functions without importing unrelated mesh libraries."""
    path = ROOT / "upstream" / "utils" / "graphics_utils.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {"get_pos", "get_depth_candidate_weights"}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    geometry = type(sys)("dpgs_propagation_geometry")
    geometry.__dict__.update(torch=torch, F=F)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), geometry.__dict__)
    return geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--scans", type=int, nargs="+", default=[24, 83])
    parser.add_argument("--splits", nargs="+", default=["small_overlap", "large_overlap"])
    parser.add_argument("--resolution", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--no-propagation", action="store_true")
    args = parser.parse_args()
    if args.snapshot and (len(args.scans) != 1 or len(args.splits) != 1):
        parser.error("--snapshot requires one scan and split")

    sys.path.insert(0, str(ROOT / "upstream"))
    path = ROOT / "upstream" / "scene" / "colmap_loader.py"
    spec = importlib.util.spec_from_file_location("official_colmap_loader", path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    graphics = load_propagation_geometry()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    risks, propagation, pools = [], [], []
    for scan, split in itertools.product(args.scans, args.splits):
        views, scale = load_views(args.data, split, scan, args.resolution, device, loader, args.snapshot)
        for i, ref in enumerate(views):
            buffers = None if args.no_propagation else propagation_inputs(ref, graphics)
            for j, src in enumerate(views):
                if i == j:
                    continue
                info = dict(scan=scan, split=split, reference=ref.name, source=src.name)
                values = measure_pair(ref, src, 20261124 + scan * 10 + i * 3 + j)
                if values is None:
                    print(info, "no geometrically consistent candidates", flush=True)
                    pools.append(dict(
                        **info, original=0, scored=0, truth_valid=0,
                        subpixel=0, margin_gt_002=0, median_gt_shift_px=None,
                    ))
                    continue
                risks.extend(diagnostics(info, values, scale))
                if buffers is not None:
                    propagation.extend(propagation_diagnostics(info, ref, values, buffers, scale, 10))
                truth = values["eligible"] & values["valid_truth"]
                pool = dict(
                    **info, original=int(values["base"].sum()), scored=int(values["eligible"].sum()),
                    truth_valid=int(truth.sum()),
                    subpixel=int((truth & (values["gt_shift"] < LOW_DISPLACEMENT)).sum()),
                    margin_gt_002=int((values["eligible"] & (values["margin"] > MARGIN_THRESHOLD)).sum()),
                    median_gt_shift_px=float(values["gt_shift"][truth].median()) if truth.any() else None,
                )
                pools.append(pool)
                print(pool, flush=True)
            del buffers
    write_rows(args.output / "risk.csv", risks)
    write_rows(args.output / "propagation.csv", propagation)
    write_rows(args.output / "candidate_pools.csv", pools)
    metadata = dict(
        scans=args.scans, splits=args.splits, resolution=args.resolution,
        depth_source="DP-GS snapshot" if args.snapshot else "point projection of the official DP-GS COLMAP initialization",
        depth_offsets=DEPTH_OFFSETS, wrong_relative_depth=RISK_THRESHOLD, subpixel_threshold=LOW_DISPLACEMENT,
        retention_rates=RETENTIONS, camera_order="six directed pairs, ordered by image name",
        device=device, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
    )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
