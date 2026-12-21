"""Train SDR-UIE on paired images."""
import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler
from dataset import discover_pairs, list_images, seed_worker
from runtime import load_config, set_seed, rng_state, restore_rng
from test import monitor_in_memory


def synchronize(accelerator):
    # Synchronize on the local CUDA device in distributed runs.
    if accelerator.num_processes > 1:
        torch.distributed.all_reduce(torch.ones(1, device=accelerator.device))


def clip_training_gradients(accelerator, optimizer, parameters, train):
    maximum = float(train.get("gradient_clip", 1.))
    if not train.get("clip_by_group", True):
        return accelerator.clip_grad_norm_(parameters, maximum), {}
    # Unscale once before clipping each optimizer group.
    accelerator.unscale_gradients(optimizer)
    norms = {group.get("name", str(index)): torch.nn.utils.clip_grad_norm_(group["params"], maximum)
             for index, group in enumerate(optimizer.param_groups)}
    return torch.stack([value.float() for value in norms.values()]).square().sum().sqrt(), norms


def resolve_pairs(config):
    data = config["data"]
    train = discover_pairs(Path(data["input_dir"]), Path(data["reference_dir"]))
    if data.get("test_input_dir"):
        paths = list_images(Path(data["test_input_dir"]))
        if not paths:
            raise ValueError("Specified test directory is empty")
        if {p.resolve() for p, _ in train} & {p.resolve() for p in paths}:
            raise ValueError("Training and specified test input files overlap")
        if data.get("test_reference_dir"):
            discover_pairs(Path(data["test_input_dir"]), Path(data["test_reference_dir"]))
    return train


def checkpoint_payload(model, optimizer, scheduler, accelerator, ema, config, epoch, batch, step, best, best_record=None):
    from checkpoint import compact_state
    states = [None] * accelerator.num_processes
    local = rng_state()
    if accelerator.num_processes > 1:
        torch.distributed.all_gather_object(states, local)
    else:
        states = [local]
    return {"schema": 1, "project": "SDR-UIE", "model_config": model.config,
            "model_state": compact_state(model),
            "ema_state": None if ema is None else ema.state_dict(),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "scaler_state": None if accelerator.scaler is None else accelerator.scaler.state_dict(),
            "rng_states": states, "world_size": accelerator.num_processes,
            "config": config, "epoch": epoch, "next_batch": batch, "global_step": step,
            "best_exploratory_psnr": best,
            "best_monitor_record": best_record,
            "selection_policy": "exploratory_test_selected" if config["train"].get("select_best_on_test", False) else "fixed_final_epoch"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--set", action="append", default=[])
    for key in ("input-dir", "reference-dir", "test-input-dir", "test-reference-dir", "output-dir", "resume", "init-checkpoint"):
        p.add_argument(f"--{key}", type=Path)
    args = p.parse_args()
    if not (Path(__file__).parent / "models/model.py").is_file():
        p.error("Training requires the full SDR-UIE source package.")
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, GradScalerKwargs
    from scene_dataset import SceneEpochDataset
    from checkpoint import atomic_save, load_weights, publish_global_best, EMA
    from monitoring import score_improved
    from models import SDRUIE
    from models.identity import canonical_model_config
    if not args.config and not args.resume:
        args.config = Path("configs/LSUI400.yaml")
    resume_payload = None
    if args.config:
        config = load_config(args.config, args.set)
    elif args.resume:
        if args.set:
            p.error("When resuming from embedded configuration, --set is disabled")
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        config = resume_payload["config"]
    else:
        p.error("--config or --resume is required")
    for key in ("input_dir", "reference_dir", "test_input_dir", "test_reference_dir"):
        if getattr(args, key) is not None:
            config["data"][key] = str(getattr(args, key))
    for key in ("output_dir", "resume", "init_checkpoint"):
        if getattr(args, key) is not None:
            config["train"][key] = str(getattr(args, key))
    if args.resume and not args.init_checkpoint:
        config["train"]["init_checkpoint"] = None
    if args.init_checkpoint and not args.resume:
        config["train"]["resume"] = None
    train, data = config["train"], config["data"]
    train.pop("verify_ddp_sync", None)
    if train.get("resume") and train.get("init_checkpoint"):
        raise ValueError("Use resume for same-stage continuation OR init_checkpoint for stage transition")
    if train.get("evaluate_initial") and (
        not (train.get("init_checkpoint") or train.get("resume"))
        or not train.get("select_best_on_test") or not data.get("test_input_dir")
    ):
        raise ValueError("Initial PSNR comparison requires a source checkpoint and paired test monitoring")
    if any(key.startswith("init_") and key != "init_checkpoint" for key in train):
        raise ValueError("Unsupported initialization option; use this project's own stage checkpoints only")
    if train.get("select_best_on_test", False) and not data.get("test_reference_dir"):
        raise ValueError("PSNR-based selection requires the specified paired test set")
    if int(train["epochs"]) < 1 or int(train.get("accumulation_steps", 1)) < 1:
        raise ValueError("epochs and accumulation_steps must be positive")
    accel = Accelerator(mixed_precision=train.get("precision", "bf16"),
            cpu=train.get("cpu", False), kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True),
            GradScalerKwargs(init_scale=float(train.get("amp_init_scale", 1024.)))])
    set_seed(config.get("seed", 42) + accel.process_index)
    output_dir = Path(train["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = resolve_pairs(config)
    dataset = SceneEpochDataset(pairs, crop_size=data.get("crop_size", 256),
                 scene_size=config["model"].get("scene_size", 128), max_samples=data.get("max_samples"),
                 scene_context=data.get("scene_context", True), full_view_fraction=data.get("full_view_fraction", 0.))
    dataset.seed = config.get("seed", 42)
    sampler = DistributedSampler(dataset, num_replicas=accel.num_processes,
                                  rank=accel.process_index, seed=dataset.seed, shuffle=True)
    loader = DataLoader(dataset, batch_size=train.get("batch_size", 2), sampler=sampler,
               num_workers=data.get("workers", 4), worker_init_fn=seed_worker,
               pin_memory=accel.device.type == "cuda", persistent_workers=False,
               generator=torch.Generator().manual_seed(dataset.seed), drop_last=False)
    model = SDRUIE(config["model"])
    config["model"] = model.config.copy()
    initial = train.get("resume") or train.get("init_checkpoint")
    ckpt = None
    if initial:
        ckpt = resume_payload if resume_payload is not None else torch.load(initial, map_location="cpu", weights_only=False)
        # Stage flags/loss weights may change, but the pretrained basis must not.
        for key in ("pretrained_model", "revision", "variant", "unet_trainable"):
            if model.config.get(key) != ckpt["model_config"].get(key):
                raise ValueError(f"Stage/resume backbone mismatch: {key}")
        if train.get("resume") and model.config != canonical_model_config(ckpt["model_config"]):
            raise ValueError("Resume cannot change model configuration; use init-checkpoint for a new stage")
        load_weights(model, ckpt)
    parameters = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(model.optimizer_groups(train), lr=float(train.get("learning_rate", 1e-4)),
              weight_decay=float(train.get("weight_decay", .01)), betas=(.9, .999))
    accumulation = int(train.get("accumulation_steps", 1))
    updates_per_epoch = math.ceil(len(loader)/accumulation)
    total_updates = updates_per_epoch * train["epochs"]
    warmup = int(train.get("warmup_steps", 100))
    def lr_scale(step):
        if step < warmup:
            return max(1e-3, (step+1)/max(1, warmup))
        return .01 + .99*.5*(1+math.cos(math.pi*min(1., (step-warmup)/max(1, total_updates-warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    # Own DistributedSampler avoids double sharding and permits deterministic resume.
    model, optimizer = accel.prepare(model, optimizer)
    core = accel.unwrap_model(model)
    ema = EMA(core, train.get("ema_decay", .999)) if train.get("ema", False) else None
    start_epoch, next_batch, global_step, best = 0, 0, 0, -math.inf
    best_record = None
    monitor_count = 0
    if train.get("resume"):
        if ckpt["world_size"] != accel.num_processes:
            raise ValueError("Exact RNG resume requires the same DDP world size; use init-checkpoint to change it")
        for key in ("epochs", "batch_size", "accumulation_steps", "learning_rate", "anchor_learning_rate", "backbone_learning_rate", "warmup_steps"):
            if train.get(key) != ckpt["config"]["train"].get(key):
                raise ValueError(f"Exact resume requires same train.{key}")
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if accel.scaler is not None and ckpt.get("scaler_state"):
            accel.scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch, next_batch, global_step = ckpt["epoch"], ckpt["next_batch"], ckpt["global_step"]
        best = ckpt["best_exploratory_psnr"]
        best_record = ckpt.get("best_monitor_record")
        monitor_count = ckpt.get("test_monitor_count", 0)
        if ema is not None:
            if ckpt.get("ema_state") is None:
                raise ValueError("Resume requested EMA but checkpoint lacks EMA")
            ema.state = ckpt["ema_state"]
        restore_rng(ckpt["rng_states"][accel.process_index])
        published = output_dir/"best_checkpoint.pt"
        if published.is_file():
            saved = torch.load(published, map_location="cpu", weights_only=False)
            candidate = saved.get("best_monitor_record") or {}
            if score_improved(float(candidate.get("PSNR", -math.inf)), best):
                best, best_record = float(candidate["PSNR"]), candidate
            del saved
    del ckpt, resume_payload
    accel.print(f"train={len(dataset)}; test={data.get('test_input_dir')}; world={accel.num_processes}; parameters={sum(p.numel() for p in parameters):,}")
    accel.print(f"SDR-UIE: color field={core.use_color_field}; diffusion={core.use_diffusion}; fusion={core.use_fusion}; "
                f"thumbnail={core.scene_size}; scene context={dataset.scene_context}")
    if core.diffusion.detail_stride or core.fusion.opponent:
        accel.print(f"Residual grids: coarse stride={core.diffusion.band_stride}; fine stride={core.diffusion.detail_stride}; "
                    f"RGB guidance={core.config.get('guided_detail', True)}; opponent axes={core.fusion.opponent}; "
                    f"split scales={core.split_scales}; zero-mean detail={core.diffusion.zero_mean_detail}; "
                    f"fusion mode={core.fusion_mode}")
    if dataset.full_view_fraction:
        accel.print(f"TRAIN VIEWS: full-frame probability={dataset.full_view_fraction:g}; output grid={dataset.crop_size}")
    accel.print(f"DDIM steps={core.diffusion.denoise_steps if core.use_diffusion else 0}; gradient clipping by group={train.get('clip_by_group', True)}")
    if train.get("select_best_on_test"):
        accel.print("Checkpoint selection: highest test PSNR (test set used for selection)")

    def save(name, epoch, batch):
        payload = checkpoint_payload(core, optimizer, scheduler, accel, ema, config, epoch, batch, global_step, best, best_record)
        payload["test_monitor_count"] = monitor_count
        payload["checkpoint_role"] = ("fixed_final_epoch" if name == "final_checkpoint.pt" else
                                      "test_selected_max_psnr" if name == "best_checkpoint.pt" else
                                      "resumable_state" if name == "latest_checkpoint.pt" else "intermediate_checkpoint")
        if accel.is_main_process:
            atomic_save(output_dir/name, payload)
            if name == "best_checkpoint.pt" and train.get("global_best_dir"):
                publish_global_best(output_dir/name, train["global_best_dir"],
                                    dict(best_record, stage=train.get("stage_name", output_dir.name)))
        synchronize(accel)

    def monitor(label):
        nonlocal best, best_record, monitor_count
        if not data.get("test_input_dir") or not data.get("test_reference_dir"):
            return
        monitor_count += 1
        state_before = rng_state()
        synchronize(accel)
        scores = None
        if accel.is_main_process:
            scores, count = monitor_in_memory(core, data["test_input_dir"], data["test_reference_dir"],
                     device=accel.device, max_side=train.get("test_max_side", 0),
                     precision=train.get("precision", "no"))
            print(f"Metrics completed: {count} images | PSNR={scores['PSNR']:.6f}, SSIM={scores['SSIM']:.6f}", flush=True)
        updated = False
        if train.get("select_best_on_test"):
            score = scores["PSNR"] if scores is not None else -math.inf
            ssim = scores["SSIM"] if scores is not None else math.nan
            score_tensor = torch.tensor([score, ssim], device=accel.device, dtype=torch.float64)
            if accel.num_processes > 1:
                torch.distributed.broadcast(score_tensor, src=0)
            if score_improved(float(score_tensor[0]), best, float(train.get("best_min_delta", 0.))):
                best = float(score_tensor[0])
                best_record = dict(PSNR=best, SSIM=float(score_tensor[1]), label=label, step=global_step,
                                   use_innovation1=core.use_color_field, use_innovation2=core.use_diffusion,
                                   use_innovation3=core.use_fusion,
                                   stage=train.get("stage_name", output_dir.name))
                restore_rng(state_before)
                save("best_checkpoint.pt", current_epoch, current_batch)
                updated = True
                accel.print(f"[BEST] PSNR={best:.6f} SSIM={float(score_tensor[1]):.6f} {label}; saved best_checkpoint.pt")
                if best >= float(train.get("target_psnr", 24.)):
                    accel.print(f"[TARGET] measured monitor PSNR {best:.6f} reached target {train.get('target_psnr', 24.)}; training continues to its configured epoch budget")
        if accel.is_main_process:
            print(f"[METRICS] {label} step={global_step} PSNR={scores['PSNR']:.6f} SSIM={scores['SSIM']:.6f} "
                  f"| stage best PSNR={best:.6f} | best_updated={int(updated)}", flush=True)
        synchronize(accel)
        restore_rng(state_before)
        model.train()

    if train.get("evaluate_initial") and not train.get("resume"):
        current_epoch, current_batch = 0, 0
        monitor("epoch_0000")
        # Save the initial score and optimizer state before the first update.
        save("latest_checkpoint.pt", current_epoch, current_batch)
    stopped = False
    for epoch in range(start_epoch, train["epochs"]):
        epoch_started = time.monotonic()
        diagnostic_sum, diagnostic_count = {}, 0
        dataset.epoch = epoch
        sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(loader):
            if epoch == start_epoch and batch_index < next_batch:
                continue
            start = time.perf_counter()
            group_start = batch_index // accumulation * accumulation
            group_size = min(accumulation, len(loader)-group_start)
            boundary = (batch_index+1) % accumulation == 0 or batch_index+1 == len(loader)
            context = nullcontext() if boundary else accel.no_sync(model)
            with context, accel.autocast():
                losses = model(batch["input"].to(accel.device), batch["target"].to(accel.device),
                               scene=batch["scene"].to(accel.device), box=batch["box"].to(accel.device),
                               scene_target=batch["scene_target"].to(accel.device))
                finite = torch.isfinite(losses["total"]).to(torch.int32)
                if int(accel.reduce(finite, reduction="sum")) != accel.num_processes:
                    raise FloatingPointError(f"Nonfinite training loss at {epoch}:{batch_index}")
                accel.backward(losses["total"]/group_size)
            if not boundary:
                continue
            norm, group_norms = clip_training_gradients(accel, optimizer, parameters, train)
            optimizer.step()
            skipped = accel.optimizer_step_was_skipped
            if not skipped:
                scheduler.step()
                if ema:
                    ema.update(core)
                global_step += 1
            gradient_diagnostics = {"diag_optimizer_skipped": float(skipped)}
            for name, module in (("color_field", core.color_field), ("diffusion", core.diffusion), ("fusion", core.fusion)):
                values = [p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None]
                gradient_diagnostics[f"diag_grad_{name}"] = float(torch.stack(values).sum().sqrt()) if values and not skipped else 0.
            optimizer.zero_grad(set_to_none=True)
            current_epoch, current_batch = epoch, batch_index+1
            record = {"epoch": epoch+1, "batch": batch_index+1, "global_step": global_step,
                      "lr": optimizer.param_groups[0]["lr"],
                      "learning_rates": {g.get("name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)},
                      "grad_norm": float(norm),
                      "group_grad_norms": {key:float(value) for key,value in group_norms.items()},
                      "seconds_last_microbatch": time.perf_counter()-start,
                      "max_cuda_memory_gb": torch.cuda.max_memory_allocated()/2**30 if accel.device.type == "cuda" else 0.,
                      **{k: float(accel.reduce(v.detach(), reduction="mean")) for k, v in losses.items()},
                      **gradient_diagnostics}
            if accel.is_main_process:
                print(f"epoch={epoch+1} step={global_step} loss={record['total']:.5f}", flush=True)
                for key,value in record.items():
                    if key.startswith("diag_"):
                        diagnostic_sum[key] = diagnostic_sum.get(key, 0.)+value
                diagnostic_count += 1
            every = int(train.get("test_every_steps", 0))
            if not skipped and every > 0 and global_step % every == 0:
                monitor(f"step_{global_step:08d}")
            save_interval = int(train.get("save_every_steps", 0))
            if not skipped and save_interval > 0 and global_step % save_interval == 0:
                save("latest_checkpoint.pt", epoch, batch_index+1)
            if train.get("stop_after_steps") and global_step >= train["stop_after_steps"]:
                save("latest_checkpoint.pt", epoch, batch_index+1)
                stopped = True
                break
        if stopped:
            break
        if accel.is_main_process and diagnostic_count:
            diagnostic_record = dict(epoch=epoch+1, **{key:value/diagnostic_count for key,value in diagnostic_sum.items()})
            print("[MECHANISM] "+" ".join(f"{key[5:]}={value/diagnostic_count:.6g}" for key,value in diagnostic_sum.items()), flush=True)
        next_batch = 0
        current_epoch, current_batch = epoch+1, 0
        archive_interval = int(train.get("save_every_epochs", 0))
        if train.get("save_each_epoch", False) or (archive_interval > 0 and (epoch+1) % archive_interval == 0):
            save(f"epoch_{epoch+1:04d}_checkpoint.pt", epoch+1, 0)
        test_every = int(train.get("test_every_epochs", 0))
        final = epoch+1 == train["epochs"]
        if final and train.get("save_final_checkpoint", False):
            save("final_checkpoint.pt", epoch+1, 0)
        if (test_every > 0 and (epoch+1) % test_every == 0) or (final and train.get("test_at_end", True)):
            monitor(f"epoch_{epoch+1:04d}")
        save("latest_checkpoint.pt", epoch+1, 0)
        accel.print(f"[EPOCH_END] epoch={epoch+1} seconds={time.monotonic()-epoch_started:.4f}")
    accel.print("Stopped with resumable checkpoint" if stopped else "Completed configured epochs; retained the monitored PSNR best and latest resume state")
    if accel.num_processes > 1:
        synchronize(accel)
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
