import os
import sys
import csv

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.utils.data
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

import wandb
from dataloaders.competition import CompetitionNoisyTestDataset
from dataloaders.dataloader import get_dataloader, save_iter
from dataloaders.punet import get_alignment_clean
from metrics.emd_assignment import emd_module
from metrics.competition_scores import score_prediction, summarize_scores
from models.evaluation import evaluate
from models.model_loader import load_diffusion, load_optim_sched
from models.train_utils import get_data_batch, getGradNorm, set_seed, setup_output_subdirs, to_cuda
from utils.args import parse_args


def _append_epoch_log(cfg: DictConfig, row: dict) -> None:
    path = os.path.join(cfg.output_dir, "epoch_log.csv")
    fieldnames = ["epoch", "step", "loss", "cd_score", "p2s_score", "final_score", "cd_pred", "cd_noisy", "p2s_pred", "p2s_noisy"]
    exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name) for name in fieldnames})


@torch.no_grad()
def evaluate_competition_epoch(model: torch.nn.Module, val_loader: DataLoader, cfg: DictConfig, step: int) -> dict:
    records = []
    max_batches = cfg.competition.get("eval_max_batches", 0) if "competition" in cfg else 0
    for batch_idx, eval_data in enumerate(val_loader):
        eval_data = to_cuda(eval_data, cfg.local_rank)
        data_batch = get_data_batch(batch=eval_data, cfg=cfg)
        x_start = data_batch["x_start"]
        model_out = model.sample(
            x_start=x_start,
            x_cond=data_batch["x_cond"],
            clip=cfg.diffusion.get("clip", False),
            use_ema=cfg.get("use_ema", False),
        )
        pred = model_out["x_pred"].transpose(1, 2).detach().cpu()
        noisy = x_start.transpose(1, 2).detach().cpu()
        clean = data_batch["x_gt"].transpose(1, 2).detach().cpu()
        mesh_paths = eval_data.get("mesh_path", [None] * pred.shape[0])
        norm_centers = eval_data.get("norm_center", [None] * pred.shape[0])
        norm_scales = eval_data.get("norm_scale", [None] * pred.shape[0])
        patch_centers = eval_data.get("center", [None] * pred.shape[0])
        patch_scales = eval_data.get("scale", [None] * pred.shape[0])
        if isinstance(norm_centers, torch.Tensor):
            norm_centers = norm_centers.detach().cpu()
        if isinstance(norm_scales, torch.Tensor):
            norm_scales = norm_scales.detach().cpu()
        if isinstance(patch_centers, torch.Tensor):
            patch_centers = patch_centers.detach().cpu()
        if isinstance(patch_scales, torch.Tensor):
            patch_scales = patch_scales.detach().cpu()

        for i in range(pred.shape[0]):
            records.append(
                score_prediction(
                    pred[i],
                    noisy[i],
                    clean[i],
                    mesh_path=mesh_paths[i] if isinstance(mesh_paths, list) else mesh_paths,
                    mesh_center=norm_centers[i] if isinstance(norm_centers, torch.Tensor) else None,
                    mesh_scale=norm_scales[i] if isinstance(norm_scales, torch.Tensor) else None,
                    patch_center=patch_centers[i] if isinstance(patch_centers, torch.Tensor) else None,
                    patch_scale=patch_scales[i] if isinstance(patch_scales, torch.Tensor) else None,
                )
            )
        if max_batches > 0 and batch_idx + 1 >= max_batches:
            break

    summary = summarize_scores(records) or {}
    logger.info(
        "Competition epoch score at step {}: final_score={:.4f}, cd_score={:.4f}, p2s_score={:.4f}",
        step,
        summary.get("final_score", 0.0),
        summary.get("cd_score", 0.0),
        summary.get("p2s_score", 0.0),
    )
    return summary


@torch.no_grad()
def predict_competition_test(model: torch.nn.Module, cfg: DictConfig) -> None:
    if "competition" not in cfg or not cfg.competition.get("predict_after_train", True):
        return
    test_dir = cfg.competition.get("test_noisy_dir", "test_noisy")
    result_dir = cfg.competition.get("result_dir", "result")
    ds = CompetitionNoisyTestDataset(test_dir, data_name=cfg.competition.get("test_noisy_name", "noisy.npy"))
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(cfg.data.workers),
        pin_memory=True,
        drop_last=False,
    )
    from denoise_object import patch_based_denoise

    if "steps" not in cfg:
        cfg.steps = cfg.competition.get("infer_steps", cfg.diffusion.get("sampling_timesteps", 5))
    if "k" not in cfg:
        cfg.k = cfg.competition.get("infer_seed_k", 3)
    model.eval()
    os.makedirs(result_dir, exist_ok=True)
    for batch in loader:
        key = batch["key"][0]
        noisy = batch["noisy_points"][0].to(cfg.local_rank)
        denoised, _ = patch_based_denoise(
            model=model,
            pcl_noisy=noisy,
            patch_size=cfg.competition.get("infer_patch_size", cfg.data.get("patch_size", cfg.data.get("npoints", 2048))),
            seed_k=cfg.competition.get("infer_seed_k", 3),
            cfg=cfg,
            save_intermediate=False,
        )
        denoised = denoised.detach().cpu() * batch["scale"][0].view(1, 1) + batch["center"][0].view(1, 3)
        out_dir = os.path.join(result_dir, key)
        os.makedirs(out_dir, exist_ok=True)
        npy_path = os.path.join(out_dir, cfg.competition.get("pred_name", "denoised.npy"))
        import numpy as np

        np.save(npy_path, denoised.numpy().astype(np.float32))
    logger.info("Generated competition predictions in {}", result_dir)


def init_processes(rank: int | str, size: int, fn: callable, args: DictConfig) -> None:
    """Initialize the distributed environment.

    Args:
        rank (int): Rank of the current process.
        size (int): Total number of processes.
        fn (function): Function to run.
        args (DictConfig): Configuration.
    """
    torch.cuda.set_device(rank)
    args.local_rank = rank
    args.global_rank = rank
    args.global_size = size
    args.gpu = rank

    # usual env init
    os.environ["MASTER_ADDR"] = args.master_address
    os.environ["MASTER_PORT"] = args.master_port
    dist.init_process_group(backend="nccl", init_method="env://", rank=rank, world_size=size)

    fn(args)

    dist.barrier()
    dist.destroy_process_group()


def train(cfg: DictConfig) -> None:
    is_main_process = cfg.local_rank == 0

    logger.remove()

    if is_main_process:
        (outf_syn,) = setup_output_subdirs(cfg.output_dir, "output")
        cfg.outf_syn = outf_syn
        fmt = (
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            + "<level>{level: <8}</level> | "
            + "<level>{message}</level>"
        )
        logger.add(sys.stdout, level="INFO", format=fmt)

    set_seed(cfg)
    torch.cuda.empty_cache()

    train_loader, val_loader, train_sampler, val_sampler = get_dataloader(cfg)

    model, ckpt = load_diffusion(cfg)

    optimizer, lr_scheduler = load_optim_sched(cfg, model, ckpt)
    logger.info("Training with config {}", cfg.config)

    # setup alignment function for PUNet
    if cfg.data.dataset == "PUNet":
        aligner = emd_module.emdModule()
        emd_align = get_alignment_clean(aligner)

        @torch.no_grad()
        def align_fn(noisy, clean):
            align_idxs = emd_align(noisy, clean).detach().long()
            align_idxs = align_idxs.unsqueeze(1).expand(-1, 3, -1)
            clean = torch.gather(clean, -1, align_idxs)
            # use the indices to align the clean points
            return clean

    else:
        align_fn = None

    if is_main_process:
        wandb.login()
        wandb.init(
            project=cfg.wandb_project,
            config=OmegaConf.to_container(cfg, resolve=True),
            entity=cfg.wandb_entity,
        )
        try:
            wandb.watch(model, log="all", log_freq=cfg.training.log_interval * 10)
        except Exception as e:
            logger.warning("Could not watch model. Skipping.")
            logger.warning(e)

    ampscaler = torch.cuda.amp.GradScaler(enabled=cfg.training.amp)

    train_iter = save_iter(train_loader, train_sampler)
    torch.cuda.empty_cache()
    logger.info("Setup training and evaluation iterators.")
    steps_per_epoch = max(1, len(train_loader))
    best_final_score = float("-inf")
    best_ckpt_path = os.path.join(cfg.output_dir, "best.pth")

    for step in range(cfg.start_step, cfg.training.steps):
        optimizer.zero_grad()

        # update the sampler for multi-node training
        if cfg.distribution_type == "multi":
            train_sampler.set_epoch(step // len(train_loader))

        loss_accum = torch.tensor(0.0, dtype=torch.float32, device=cfg.local_rank)

        for accum_iter in range(cfg.training.accumulation_steps):
            next_batch = next(train_iter)
            next_batch = to_cuda(next_batch, cfg.local_rank)

            data = next_batch
            data_batch = get_data_batch(batch=data, cfg=cfg, align_fn=align_fn)
            x_gt = data_batch["x_gt"]
            x_cond = data_batch["x_cond"]
            x_start = data_batch["x_start"]

            loss = model(x_gt, x1=x_start, x_cond=x_cond)
            loss /= cfg.training.accumulation_steps
            loss_accum += loss.detach()

            ampscaler.scale(loss).backward()

        ampscaler.unscale_(optimizer)
        if cfg.training.grad_clip.enabled:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip.value)

        ampscaler.step(optimizer)
        ampscaler.update()
        lr_scheduler.step()

        if model.ema is not None:
            model.ema.update()

        if cfg.distribution_type == "multi":
            dist.all_reduce(loss_accum)

        if step % cfg.training.log_interval == 0 and is_main_process:
            loss_accum /= cfg.global_size
            loss_accum = loss_accum.item()
            netpNorm, netgradNorm = getGradNorm(model.model)

            logger.info(
                "[{:>3d}/{:>3d}]\tloss: {:>10.6f},\t" "netpNorm: {:>10.2f},\tnetgradNorm: {:>10.4f}\t",
                step,
                cfg.training.steps,
                loss_accum,
                netpNorm,
                netgradNorm,
            )
            wandb.log(
                {
                    "loss": loss_accum,
                    "netpNorm": netpNorm,
                    "netgradNorm": netgradNorm,
                },
                step=step,
            )

        if (step + 1) % cfg.training.save_interval == 0:
            if is_main_process:
                save_dict = {
                    "step": step + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                }
                torch.save(save_dict, "%s/step_%d.pth" % (cfg.output_dir, step + 1))
                logger.info("Saved checkpoint to {}", cfg.output_dir)

            if cfg.distribution_type == "multi":
                dist.barrier()
                map_location = {"cuda:%d" % 0: "cuda:%d" % cfg.local_rank}
                model.load_state_dict(
                    torch.load(
                        "%s/step_%d.pth" % (cfg.output_dir, step + 1),
                        map_location=map_location,
                    )["model_state"]
                )

        if (step + 1) % cfg.training.viz_interval == 0:
            if cfg.distribution_type == "multi":
                dist.barrier()

            model.eval()
            if is_main_process:
                try:
                    evaluate(model, val_loader, cfg, step + 1)
                except Exception as e:
                    # print traceback and continue
                    print(sys.exc_info())
                    logger.warning("Could not evaluate model. Skipping.")
                    logger.warning(e)

            torch.cuda.empty_cache()
            model.train()

        is_epoch_end = (step + 1) % steps_per_epoch == 0
        if cfg.data.dataset == "CompetitionShapeNet" and is_epoch_end:
            if cfg.distribution_type == "multi":
                dist.barrier()

            model.eval()
            epoch = (step + 1) // steps_per_epoch
            score_summary = {}
            if is_main_process:
                try:
                    score_summary = evaluate_competition_epoch(model, val_loader, cfg, step + 1)
                    row = {
                        "epoch": epoch,
                        "step": step + 1,
                        "loss": loss_accum.detach().item() / max(1, cfg.global_size),
                        **score_summary,
                    }
                    _append_epoch_log(cfg, row)
                    if score_summary.get("final_score", float("-inf")) >= best_final_score:
                        best_final_score = score_summary["final_score"]
                        torch.save(
                            {
                                "step": step + 1,
                                "epoch": epoch,
                                "final_score": best_final_score,
                                "model_state": model.state_dict(),
                                "optimizer_state": optimizer.state_dict(),
                            },
                            best_ckpt_path,
                        )
                        logger.info(
                            "Saved best checkpoint to {} with final_score={:.4f}",
                            best_ckpt_path,
                            best_final_score,
                        )
                    wandb.log(
                        {
                            "cd_score": score_summary.get("cd_score"),
                            "p2s_score": score_summary.get("p2s_score"),
                            "final_score": score_summary.get("final_score"),
                        },
                        step=step + 1,
                    )
                except Exception as e:
                    print(sys.exc_info())
                    logger.warning("Could not run competition epoch evaluation. Skipping.")
                    logger.warning(e)

            torch.cuda.empty_cache()
            model.train()

    if cfg.data.dataset == "CompetitionShapeNet" and is_main_process:
        if os.path.exists(best_ckpt_path):
            logger.info("Loading best checkpoint for final test prediction: {}", best_ckpt_path)
            model.load_state_dict(torch.load(best_ckpt_path, map_location=f"cuda:{cfg.local_rank}")["model_state"])
        try:
            predict_competition_test(model, cfg)
        except Exception as e:
            print(sys.exc_info())
            logger.warning("Could not generate competition test predictions.")
            logger.warning(e)

    if is_main_process:
        wandb.finish()


if __name__ == "__main__":
    opt = parse_args()

    # save the opt to output_dir
    save_data = DictConfig({})
    save_data.data = opt.data
    save_data.diffusion = opt.diffusion
    save_data.model = opt.model
    save_data.sampling = opt.sampling
    save_data.training = opt.training
    OmegaConf.save(save_data, os.path.join(opt.output_dir, "opt.yaml"))

    opt.ngpus_per_node = torch.cuda.device_count()

    torch.set_float32_matmul_precision("high")

    if opt.distribution_type == "multi":
        # setup configurations
        opt.world_size = opt.ngpus_per_node * opt.world_size
        opt.training.bs = int(opt.training.bs / opt.ngpus_per_node)
        opt.sampling.bs = opt.training.bs

        mp.spawn(init_processes, nprocs=opt.world_size, args=(opt.world_size, train, opt))
    else:
        torch.cuda.set_device(0)
        opt.global_rank = 0
        opt.local_rank = 0
        opt.global_size = 1
        opt.gpu = 0
        train(opt)
