"""Budget-matched selection used by the experiment's DP-GS training entry point."""

import torch

from anchor_probe import photometric_profile, retained_indices, score_margin


@torch.no_grad()
def filter_seeds(
    mask, confidence, rendered, points, image, source_image, ref_camera,
    src_camera, rotation, translation, method, fraction, patch_radius,
):
    seeds = torch.nonzero(mask.reshape(-1)).flatten()
    if not len(seeds):
        return mask, (0, 0, 0)
    costs, support, _, angles = photometric_profile(
        image, source_image, points.reshape(-1, 2)[seeds] / ref_camera.ncc_scale,
        rendered["plane_depth"].reshape(-1)[seeds],
        rendered["rendered_normal"].permute(1, 2, 0).reshape(-1, 3)[seeds],
        ref_camera.get_inv_k(ref_camera.ncc_scale), src_camera.get_k(src_camera.ncc_scale),
        rotation, translation, radius=patch_radius,
        plane_distance=rendered["rendered_distance"].reshape(-1)[seeds],
    )
    indices = seeds[support]
    rank_by = {
        "confidence": confidence.reshape(-1)[seeds],
        "angle": angles,
        "margin": score_margin(costs),
    }[method][support]
    retained = round(len(indices) * fraction)
    chosen = retained_indices(rank_by, retained)
    flat = mask.flatten().clone()
    flat[indices] = 0
    flat[indices[chosen]] = 1
    return flat.reshape_as(mask), (len(seeds), len(indices), retained + len(seeds) - len(indices))
