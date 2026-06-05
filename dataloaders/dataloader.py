import typing
from typing import Optional, Tuple

from omegaconf import DictConfig
from torch import Generator
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .arkitscenes import ArkitNPZ
from .competition import CompetitionShapeNetDataset
from .punet import get_dataset
from .scannetpp import NPZFolderTest, ScanNetPP


def save_iter(dataloader: DataLoader, sampler: Optional[DistributedSampler] = None) -> typing.Iterator:
    """Return a save iterator over the loader, which supports multi-gpu training using a distributed sampler.

    Args:
        dataloader (DataLoader): DataLoader object.
        sampler (Optional[DistributedSampler]): DistributedSampler object.

    Returns:
        typing.Iterator: Iterator object containing data.
    """
    iterator = iter(dataloader)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            if sampler is not None:
                sampler.set_epoch(sampler.epoch + 1)
            yield next(iterator)


def get_npz_loader(root: str, cfg: DictConfig) -> DataLoader:
    """Return a dataloader for a folder of npz files.

    Args:
        root (str): Path to the root directory.
        cfg (DictConfig): Config dictionary.

    Returns:
        DataLoader: DataLoader object.
    """
    ds = NPZFolderTest(root, features=cfg.data.point_features)
    loader = DataLoader(
        ds,
        batch_size=cfg.sampling.bs,
        shuffle=False,
        num_workers=int(cfg.data.workers),
        pin_memory=True,
        drop_last=False,
    )
    return loader


def get_dataloader(
    opt: DictConfig, sampling: bool = False
) -> Tuple[DataLoader, DataLoader, DistributedSampler, DistributedSampler]:
    """
    Return the training and testing dataloaders for the given configuration.

    Args:
        opt (DictConfig): Configuration dictionary.
        sampling (bool): Whether to use sampling.

    Returns:
        Tuple[DataLoader, DataLoader, DistributedSampler, DistributedSampler]: Training and testing dataloaders.
    """
    test_dataset = None
    collate_fn = None

    if opt.data.dataset == "ArKitPP":
        train_dataset = ArkitNPZ(
            root=opt.data.data_dir,
            mode="training",
            features=opt.data.point_features,
        )
        test_dataset = ArkitNPZ(
            root=opt.data.data_dir,
            mode="validation",
            features=opt.data.point_features,
        )
    elif opt.data.dataset == "ScanNetPP":
        train_dataset = ScanNetPP(
            root=opt.data.data_dir,
            mode="training",
            additional_features=opt.data.point_features is not None,
            augment=opt.data.augment,
        )
        test_dataset = ScanNetPP(
            root=opt.data.data_dir,
            mode="validation",
            additional_features=opt.data.point_features is not None,
            augment=opt.data.augment,
        )
    elif opt.data.dataset == "PUNet":
        train_dataset = get_dataset(
            dataset_root=opt.data.data_dir,
            split="train",
        )
        test_dataset = get_dataset(
            dataset_root=opt.data.data_dir,
            split="test",
        )
    elif opt.data.dataset == "CompetitionShapeNet":
        train_dataset = CompetitionShapeNetDataset(
            root=opt.data.clean_dir,
            split="train",
            npoints=opt.data.get("npoints", 10000),
            patch_size=opt.data.get("patch_size", opt.data.get("npoints", 2048)),
            noise_std_min=opt.data.get("noise_std_min", 0.01),
            noise_std_max=opt.data.get("noise_std_max", 0.02),
            noise_type=opt.data.get("noise_type", "laplace"),
            val_ratio=opt.data.get("val_ratio", 0.1),
            seed=opt.training.seed,
            max_samples=opt.data.get("max_train_samples", None),
            mesh_name=opt.data.get("mesh_name", "models/model_normalized.obj"),
        )
        test_dataset = CompetitionShapeNetDataset(
            root=opt.data.clean_dir,
            split="validation",
            npoints=opt.data.get("val_npoints", opt.data.get("npoints", 10000)),
            patch_size=opt.data.get("patch_size", opt.data.get("npoints", 2048)),
            noise_std_min=opt.data.get("noise_std_min", 0.01),
            noise_std_max=opt.data.get("noise_std_max", 0.02),
            noise_type=opt.data.get("noise_type", "laplace"),
            val_ratio=opt.data.get("val_ratio", 0.1),
            seed=opt.training.seed,
            max_samples=opt.data.get("max_val_samples", None),
            mesh_name=opt.data.get("mesh_name", "models/model_normalized.obj"),
        )
    else:
        raise NotImplementedError(f"Dataset {opt.data.dataset} not implemented!")

    # setup the samplers
    if opt.distribution_type == "multi":
        train_sampler = (
            DistributedSampler(train_dataset, num_replicas=opt.global_size, rank=opt.local_rank)
            if train_dataset is not None
            else None
        )
        test_sampler = (
            DistributedSampler(test_dataset, num_replicas=opt.global_size, rank=opt.local_rank)
            if test_dataset is not None
            else None
        )
    else:
        train_sampler = None
        test_sampler = None

    # setup the dataloaders
    train_dataloader = (
        DataLoader(
            train_dataset,
            batch_size=opt.training.bs if not sampling else opt.sampling.bs,
            sampler=train_sampler,
            shuffle=train_sampler is None,
            num_workers=int(opt.data.workers),
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,
        )
        if train_dataset is not None
        else None
    )

    test_dataloader = (
        DataLoader(
            test_dataset,
            batch_size=opt.training.bs if not sampling else opt.sampling.bs,
            sampler=test_sampler,
            shuffle=False,
            num_workers=int(opt.data.workers),
            pin_memory=True,
            drop_last=False,
            generator=Generator().manual_seed(opt.training.seed),
            collate_fn=collate_fn,
        )
        if test_dataset is not None
        else None
    )

    return train_dataloader, test_dataloader, train_sampler, test_sampler
