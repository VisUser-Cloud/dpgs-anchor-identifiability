"""Photometric depth perturbation for a fixed local plane and image pair."""

import torch
import torch.nn.functional as F


DEPTH_OFFSETS = (0.0, -0.01, 0.01, -0.02, 0.02, -0.04, 0.04)
PATCH_RADIUS = 3
MIN_TEXTURE = 2.0 / 255.0
MARGIN_THRESHOLD = 0.02


def sample(image, pixels):
    """Bilinearly sample a CHW image at (..., 2) pixel coordinates."""
    height, width = image.shape[-2:]
    scale = pixels.new_tensor([width - 1, height - 1])
    normalized = (2.0 * pixels / scale - 1.0).reshape(1, -1, 1, 2)
    values = F.grid_sample(image[None], normalized, align_corners=True)
    return values[0, :, :, 0].T.reshape(*pixels.shape[:-1], image.shape[0])


def inside(pixels, image):
    height, width = image.shape[-2:]
    bound = pixels.new_tensor([width - 1, height - 1])
    return ((pixels >= 0) & (pixels <= bound)).all(-1)


def homogeneous(pixels):
    return torch.cat((pixels, torch.ones_like(pixels[..., :1])), dim=-1)


def pixel_projection(points, intrinsics):
    projected = points @ intrinsics.T
    return projected[..., :2] / projected[..., 2:3]


def lncc_cost(reference, source):
    """Match DP-GS's per-channel squared local correlation convention."""
    centered_ref = reference - reference.mean(-2, keepdim=True)
    centered_src = source - source.mean(-2, keepdim=True)
    cross = (centered_ref * centered_src).sum(-2)
    variance_ref = centered_ref.square().sum(-2)
    variance_src = centered_src.square().sum(-2)
    corr2 = cross.square() / (variance_ref * variance_src + 1e-8)
    return (1.0 - corr2).clamp(0, 2).mean(-1)


@torch.no_grad()
def photometric_profile(
    ref_rgb, src_rgb, pixels, depth, normal, inverse_k, src_k, rotation,
    translation, plane_distance=None, offsets=DEPTH_OFFSETS, radius=PATCH_RADIUS,
    chunk_size=1024,
):
    """Return patch costs, common support and geometric scores for anchors.

    Extrinsics obey X_src = rotation @ X_ref + translation. The optional
    plane_distance preserves the trained rasterizer's nominal plane convention.
    """
    axis = torch.arange(-radius, radius + 1, device=pixels.device, dtype=pixels.dtype)
    dy, dx = torch.meshgrid(axis, axis, indexing="ij")
    patch_offsets = torch.stack((dx.flatten(), dy.flatten()), dim=-1)
    factors = 1 + pixels.new_tensor(offsets)
    costs, supports, displacements, angles = [], [], [], []
    for start in range(0, len(pixels), chunk_size):
        stop = start + chunk_size
        p = pixels[start:stop]
        z = depth[start:stop]
        unit_ray = homogeneous(p) @ inverse_k.T
        local_normal = normal[start:stop]
        b = -(local_normal * unit_ray).sum(-1) * z
        if plane_distance is not None:
            b = plane_distance[start:stop]
        in_front = torch.isfinite(z) & (z > 0) & (b.abs() > 1e-8)
        b = torch.where(in_front, b, torch.ones_like(b))

        patch = p[:, None, :] + patch_offsets
        rays = homogeneous(patch) @ inverse_k.T
        normal_dot_ray = (rays * local_normal[:, None]).sum(-1)
        rotated_rays = rays @ rotation.T
        plane_offset = b[:, None, None] * factors[None, :, None]
        source_rays = rotated_rays[:, None] - (
            normal_dot_ray[:, None, :, None] * translation / plane_offset[..., None]
        )
        patch_src = pixel_projection(source_rays, src_k)
        patch_in_front = (normal_dot_ray * b[:, None] < 0).all(-1)
        ref_samples = sample(ref_rgb, patch)
        texture = ref_samples.std(dim=1, unbiased=False).amax(-1)
        support = (
            in_front & patch_in_front & (texture >= MIN_TEXTURE)
            & inside(patch, ref_rgb).all(-1)
            & inside(patch_src, src_rgb).all(dim=(-2, -1))
            & (source_rays[..., 2] > 0).all(dim=(-2, -1))
        )
        src_samples = sample(src_rgb, torch.nan_to_num(patch_src))
        costs.append(lncc_cost(ref_samples[:, None], src_samples))
        supports.append(support)

        ref_xyz = unit_ray * z[:, None]
        src_relative = ref_xyz @ rotation.T + translation
        rays3d = torch.nn.functional.normalize(ref_xyz @ rotation.T, dim=-1)
        other3d = torch.nn.functional.normalize(src_relative, dim=-1)
        sin_angle = torch.linalg.cross(rays3d, other3d, dim=-1).norm(dim=-1)
        cos_angle = (rays3d * other3d).sum(-1)
        angles.append(torch.atan2(sin_angle, cos_angle))
        displacements.append(depth_displacement(unit_ray, z, src_k, rotation, translation))
    return (
        torch.cat(costs), torch.cat(supports), torch.cat(displacements), torch.cat(angles),
    )


def depth_displacement(ray, depth, intrinsics, rotation, translation):
    """Largest displacement in source pixels for a 1% depth perturbation."""
    rotated = ray @ rotation.T
    source = rotated * depth[:, None] + translation
    nominal = pixel_projection(source, intrinsics)
    plus = pixel_projection(source + 0.01 * depth[:, None] * rotated, intrinsics)
    minus = pixel_projection(source - 0.01 * depth[:, None] * rotated, intrinsics)
    return torch.maximum((plus - nominal).norm(dim=-1), (minus - nominal).norm(dim=-1))


def score_margin(costs):
    return costs[:, 1:].amin(dim=1) - costs[:, 0]


def retained_indices(scores, count):
    return torch.argsort(scores, descending=True, stable=True)[:count]
