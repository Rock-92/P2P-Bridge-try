import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from torch.utils.data import Dataset


@dataclass
class ShapeNetSample:
    key: str
    mesh_path: str


def _list_mesh_samples(root: str, mesh_name: str = "models/model_normalized.obj") -> List[ShapeNetSample]:
    root_path = Path(root)
    samples = []
    for mesh_path in sorted(root_path.glob(f"**/{mesh_name}")):
        sample_dir = mesh_path.parent.parent
        samples.append(
            ShapeNetSample(
                key=sample_dir.relative_to(root_path).as_posix(),
                mesh_path=str(mesh_path),
            )
        )
    return samples


def _normalize_unit_sphere(points: np.ndarray):
    p_max = points.max(axis=0, keepdims=True)
    p_min = points.min(axis=0, keepdims=True)
    center = (p_max + p_min) / 2.0
    centered = points - center
    scale = np.sqrt((centered**2).sum(axis=1, keepdims=True)).max()
    if scale < 1e-12:
        scale = 1.0
    return (centered / scale).astype(np.float32), center.astype(np.float32), np.float32(scale)


def _sample_mesh_points(mesh_path: str, npoints: int) -> np.ndarray:
    mesh = trimesh.load(mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    points, _ = trimesh.sample.sample_surface(mesh, npoints)
    return points.astype(np.float32)


def _make_patch(noisy: np.ndarray, clean: np.ndarray, patch_size: int):
    seed_idx = np.random.randint(noisy.shape[0])
    seed = noisy[seed_idx : seed_idx + 1]
    k = min(patch_size, noisy.shape[0])
    _, idx = cKDTree(noisy).query(seed, k=k)
    idx = np.asarray(idx).reshape(-1)
    if idx.shape[0] < patch_size:
        pad = np.random.choice(idx, size=patch_size - idx.shape[0], replace=True)
        idx = np.concatenate([idx, pad], axis=0)

    pat_noisy = noisy[idx].copy()
    pat_clean = clean[idx].copy()
    center = pat_clean.mean(axis=0, keepdims=True)
    pat_noisy -= center
    pat_clean -= center
    scale = np.linalg.norm(pat_noisy, axis=1).max()
    if scale < 1e-12:
        scale = 1.0
    return pat_noisy / scale, pat_clean / scale, center.astype(np.float32), np.float32(scale)


class CompetitionShapeNetDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str,
        npoints: int = 10000,
        patch_size: int = 2048,
        noise_std_min: float = 0.01,
        noise_std_max: float = 0.02,
        noise_type: str = "laplace",
        val_ratio: float = 0.1,
        seed: int = 42,
        max_samples: Optional[int] = None,
        mesh_name: str = "models/model_normalized.obj",
    ):
        super().__init__()
        all_samples = _list_mesh_samples(root, mesh_name=mesh_name)
        rng = random.Random(seed)
        rng.shuffle(all_samples)
        val_count = max(1, int(len(all_samples) * val_ratio)) if len(all_samples) > 1 else len(all_samples)
        if split in {"val", "validation", "test"}:
            samples = all_samples[:val_count]
        else:
            samples = all_samples[val_count:] or all_samples
        if max_samples is not None and max_samples > 0:
            samples = samples[:max_samples]

        self.samples = samples
        self.npoints = int(npoints)
        self.patch_size = int(patch_size)
        self.noise_std_min = float(noise_std_min)
        self.noise_std_max = float(noise_std_max)
        self.noise_type = noise_type

    def __len__(self):
        return len(self.samples)

    def _add_noise(self, clean: np.ndarray):
        noise_std = np.random.uniform(self.noise_std_min, self.noise_std_max)
        if self.noise_type == "gaussian":
            noise = np.random.normal(0.0, noise_std, size=clean.shape)
        else:
            noise = np.random.laplace(0.0, noise_std, size=clean.shape)
        return (clean + noise.astype(np.float32)).astype(np.float32), np.float32(noise_std)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        clean = _sample_mesh_points(sample.mesh_path, self.npoints)
        clean, norm_center, norm_scale = _normalize_unit_sphere(clean)
        noisy, noise_std = self._add_noise(clean)
        pat_noisy, pat_clean, patch_center, patch_scale = _make_patch(noisy, clean, self.patch_size)

        return {
            "noisy_points": torch.from_numpy(pat_noisy.astype(np.float32)),
            "clean_points": torch.from_numpy(pat_clean.astype(np.float32)),
            "center": torch.from_numpy(patch_center.squeeze(0)),
            "scale": torch.tensor(patch_scale, dtype=torch.float32),
            "full_noisy_points": torch.from_numpy(noisy),
            "full_clean_points": torch.from_numpy(clean),
            "norm_center": torch.from_numpy(norm_center.squeeze(0)),
            "norm_scale": torch.tensor(norm_scale, dtype=torch.float32),
            "mesh_path": sample.mesh_path,
            "key": sample.key,
            "noise_std": torch.tensor(noise_std, dtype=torch.float32),
        }


class CompetitionNoisyTestDataset(Dataset):
    def __init__(self, root: str, data_name: str = "noisy.npy"):
        super().__init__()
        self.root = Path(root)
        self.files = sorted(self.root.glob(f"**/{data_name}"))
        self.data_name = data_name

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        points = np.load(path).astype(np.float32, copy=False)
        norm_points, center, scale = _normalize_unit_sphere(points)
        sample_dir = path.parent
        return {
            "noisy_points": torch.from_numpy(norm_points),
            "center": torch.from_numpy(center.squeeze(0)),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "key": sample_dir.relative_to(self.root).as_posix(),
            "path": str(path),
        }
