import os
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

try:
    import point_cloud_utils as pcu

    HAS_PCU = True
except ImportError:
    HAS_PCU = False


def _to_numpy(points):
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()
    return np.asarray(points, dtype=np.float64)


def normalize_to_unit_sphere(pc):
    center = (pc.max(axis=0) + pc.min(axis=0)) / 2.0
    pc_centered = pc - center
    scale = np.sqrt((pc_centered**2).sum(axis=1)).max()
    if scale < 1e-12:
        return pc_centered, center, scale
    return pc_centered / scale, center, scale


def chamfer_distance(pc_a, pc_b, normalize=True):
    pc_a = _to_numpy(pc_a)
    pc_b = _to_numpy(pc_b)
    if normalize:
        pc_b, center, scale = normalize_to_unit_sphere(pc_b)
        if scale < 1e-12:
            return 0.0
        pc_a = (pc_a - center) / scale

    tree_b = cKDTree(pc_b)
    dist_a2b, _ = tree_b.query(pc_a, k=1)
    tree_a = cKDTree(pc_a)
    dist_b2a, _ = tree_a.query(pc_b, k=1)
    return float((dist_a2b**2).mean() + (dist_b2a**2).mean())


def load_mesh_vf(path: str):
    if not path or not os.path.exists(path):
        return None, None
    if HAS_PCU:
        vertices, faces = pcu.load_mesh_vf(path)
        return vertices.astype(np.float64), faces.astype(np.int32)
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def point_to_surface_distance(pc, mesh_v, mesh_f, normalize_ref_pc=None):
    if mesh_v is None or mesh_f is None:
        return None
    pc = _to_numpy(pc)
    vertices = np.asarray(mesh_v, dtype=np.float64).copy()
    if normalize_ref_pc is not None:
        ref = _to_numpy(normalize_ref_pc)
        center = (ref.max(axis=0) + ref.min(axis=0)) / 2.0
        centered = ref - center
        scale = np.sqrt((centered**2).sum(axis=1)).max()
        if scale < 1e-12:
            return 0.0
        pc = (pc - center) / scale
        vertices = (vertices - center) / scale

    if HAS_PCU:
        dists, _, _ = pcu.closest_points_on_mesh(
            pc.astype(np.float32),
            vertices.astype(np.float32),
            mesh_f.astype(np.int32),
        )
        return float((dists**2).mean())

    tree = cKDTree(vertices)
    dists, _ = tree.query(pc, k=1)
    return float((dists**2).mean())


def metric_to_score(val_pred, val_noisy):
    if val_noisy < 1e-15:
        return 100.0 if val_pred < 1e-15 else 0.0
    score = 100.0 * (1.0 - val_pred / val_noisy)
    return max(0.0, min(100.0, score))


def summarize_scores(records: Iterable[Dict[str, float]]) -> Optional[Dict[str, float]]:
    values = {}
    for record in records:
        for name, value in record.items():
            if value is None:
                continue
            values.setdefault(name, []).append(float(value))
    if not values:
        return None
    summary = {name: float(np.mean(vals)) for name, vals in values.items() if vals}
    if "cd_score" in summary and "p2s_score" in summary:
        summary["final_score"] = 0.5 * summary["cd_score"] + 0.5 * summary["p2s_score"]
    elif "cd_score" in summary:
        summary["final_score"] = summary["cd_score"]
    return summary


def score_prediction(
    pred,
    noisy,
    clean,
    mesh_path=None,
    mesh_center=None,
    mesh_scale=None,
    patch_center=None,
    patch_scale=None,
):
    pred_np = _to_numpy(pred)
    noisy_np = _to_numpy(noisy)
    clean_np = _to_numpy(clean)

    cd_pred = chamfer_distance(pred_np, clean_np, normalize=True)
    cd_noisy = chamfer_distance(noisy_np, clean_np, normalize=True)
    record = {
        "cd_pred": cd_pred,
        "cd_noisy": cd_noisy,
        "cd_score": metric_to_score(cd_pred, cd_noisy),
    }

    if mesh_path:
        mesh_v, mesh_f = load_mesh_vf(mesh_path)
        if mesh_v is not None and mesh_center is not None and mesh_scale is not None:
            mesh_center = _to_numpy(mesh_center).reshape(1, 3)
            mesh_scale = float(np.asarray(mesh_scale))
            mesh_v = (mesh_v - mesh_center) / mesh_scale
        if mesh_v is not None and patch_center is not None and patch_scale is not None:
            patch_center = _to_numpy(patch_center).reshape(1, 3)
            patch_scale = float(np.asarray(patch_scale))
            if patch_scale >= 1e-12:
                mesh_v = (mesh_v - patch_center) / patch_scale
        p2s_pred = point_to_surface_distance(pred_np, mesh_v, mesh_f, normalize_ref_pc=clean_np)
        p2s_noisy = point_to_surface_distance(noisy_np, mesh_v, mesh_f, normalize_ref_pc=clean_np)
        if p2s_pred is not None and p2s_noisy is not None:
            record.update(
                {
                    "p2s_pred": p2s_pred,
                    "p2s_noisy": p2s_noisy,
                    "p2s_score": metric_to_score(p2s_pred, p2s_noisy),
                }
            )
    return record
