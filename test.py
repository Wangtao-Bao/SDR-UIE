"""SDR-UIE inference with original-size PNG output and SDR-UIE metrics."""
import argparse
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from PIL import Image
from dataset import list_images, pair_paths, image_to_tensor, tensor_to_image
from evaluation import evaluate_directory, full_reference_metrics, resize_for_evaluation
from runtime import select_torch_device, json_write, load_config


def resize_for_inference(image, max_side):
    if max_side <= 0 or max(image.shape[-2:]) <= max_side:
        return image
    h, w = image.shape[-2:]
    scale = max_side / max(h, w)
    return F.interpolate(image, size=(max(8, round(h*scale)), max(8, round(w*scale))), mode="bilinear", align_corners=False)


INFERENCE_FLIPS = ((), (-1,), (-2,), (-2, -1))


def predict_views(model, image, self_ensemble=False):
    original = model(image)
    if not self_ensemble:
        return original
    total = original["enhanced"].float()
    nfe = original.get("nfe")
    for dims in INFERENCE_FLIPS[1:]:
        view = model(torch.flip(image, dims))
        total = total + torch.flip(view["enhanced"].float(), dims)
        if nfe is not None:
            nfe += view["nfe"]
    return {**original, "enhanced": total / len(INFERENCE_FLIPS), "nfe": nfe}


def load_model(checkpoint, device, overrides=None, use_ema=False):
    from checkpoint import load_weights
    from models import SDRUIE
    from models.identity import SUPPORTED_ARCHITECTURE_IDS
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("model_config", {}).get("architecture_id") not in SUPPORTED_ARCHITECTURE_IDS:
        raise ValueError("Use a checkpoint trained with the current scene-band architecture")
    config = dict(ckpt["model_config"])
    config.update(overrides or {})
    model = SDRUIE(config)
    load_weights(model, ckpt, use_ema)
    return model.to(device).eval(), ckpt


def evaluate_outputs(output_dir, reference_dir, dataset_name, device, no_lpips=False, no_fid=False, report_dir=None):
    report_dir = Path(report_dir or output_dir)
    mode = "full-reference" if reference_dir else "no-reference"
    summary = evaluate_directory(Path(output_dir), dataset_name=dataset_name,
                  reference_dir=Path(reference_dir) if reference_dir else None, metrics=mode,
                  lpips_device=str(device), fid_device=str(device), no_lpips=no_lpips, no_fid=no_fid,
                  output_json=report_dir/"metrics_summary.json", output_csv=report_dir/"metrics_records.csv")
    if reference_dir:
        # Add the no-reference scores to the paired-image report.
        nr = evaluate_directory(Path(output_dir), dataset_name=dataset_name, metrics="no-reference",
                 output_json=report_dir/"no_reference_summary.json",
                 output_csv=report_dir/"no_reference_records.csv")
        summary["metrics"].update(nr["metrics"])
        path = report_dir/"metrics_summary.json"
        import json
        content = json.loads(path.read_text(encoding="utf-8"))
        content["summary"] = summary
        json_write(path, content)
    summary["protocol"] = "SDR-UIE: cv2.INTER_AREA 256x256 uint8 BGR"
    summary["omitted"] = [k for k, flag in (("LPIPS", no_lpips), ("FID", no_fid)) if flag and reference_dir]
    json_write(report_dir/"evaluation_protocol.json", summary)
    return summary


def predict_image(model, path, device, max_side, precision, self_ensemble=False):
    with Image.open(path) as handle:
        image = image_to_tensor(handle.convert("RGB")).unsqueeze(0).to(device)
    size = image.shape[-2:]
    network_input = resize_for_inference(image, max_side)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    with (torch.autocast(device_type=device.type, dtype=dtype) if dtype else nullcontext()):
        output = predict_views(model, network_input, self_ensemble)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    prediction = output["enhanced"]
    if prediction.shape[-2:] != size:
        prediction = F.interpolate(prediction, size=size, mode="bilinear", align_corners=False)
    return tensor_to_image(prediction), size, network_input.shape[-2:], elapsed, output


@torch.inference_mode()
def monitor_in_memory(model, input_dir, reference_dir, *, device, max_side=0, precision="no"):
    """Compute the same uint8 BGR metrics as PNG export, without files."""
    input_dir, reference_dir = Path(input_dir), Path(reference_dir)
    paths = list_images(input_dir)
    sources = {p.with_suffix(".png"): p for p in paths}
    if len({p.name.lower() for p in sources}) != len(paths):
        raise ValueError("Duplicate prediction PNG names")
    pairs = pair_paths(sorted(sources), list_images(reference_dir), input_dir, reference_dir)
    model.eval()
    psnr, ssim = [], []
    for pred_path, gt in pairs:
        pred, *_ = predict_image(model, sources[pred_path], device, max_side, precision)
        bgr = cv2.cvtColor(np.asarray(pred), cv2.COLOR_RGB2BGR)
        ref = cv2.imdecode(np.frombuffer(gt.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if ref is None:
            raise RuntimeError(f"Cannot decode reference image: {gt}")
        p, s = full_reference_metrics(resize_for_evaluation(ref), resize_for_evaluation(bgr))
        psnr.append(float(p))
        ssim.append(float(s))
    return dict(PSNR=sum(psnr)/len(psnr), SSIM=sum(ssim)/len(ssim)), len(psnr)


@torch.inference_mode()
def run_inference(model, input_dir, output_dir, *, device, reference_dir=None, dataset_name="custom",
                  max_side=0, max_images=None, metrics=True, no_lpips=False, no_fid=False,
                  precision="no", checkpoint_label=None, evaluation_role="evaluation", metric_set="full",
                  self_ensemble=False, save_report=True):
    if metric_set not in ("full", "psnr_ssim"):
        raise ValueError("metric_set must be full or psnr_ssim")
    if metrics and metric_set == "psnr_ssim" and not reference_dir:
        raise ValueError("PSNR/SSIM monitoring requires reference images")
    paths = list_images(Path(input_dir))
    if max_images:
        paths = paths[:max_images]
    if not paths:
        raise RuntimeError("No test inputs")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [p.stem.lower() for p in paths]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate stems would overwrite PNGs; rename inputs before testing")
    existing = {p.name.lower() for p in list_images(output_dir)}
    allowed = {f"{p.stem}.png".lower() for p in paths}
    if existing - allowed:
        raise ValueError("Output directory contains stale images; choose a fresh result directory")
    records = []
    model.eval()
    for path in paths:
        image, size, network_size, elapsed, output = predict_image(model, path, device, max_side, precision, self_ensemble)
        destination = output_dir/f"{path.stem}.png"
        image.save(destination)
        records.append({"input": str(path.resolve()), "output": str(destination.resolve()),
             "original_size": list(size), "network_size": list(network_size), "seconds": elapsed,
             "nfe": output.get("nfe"), "trace": output.get("trace")})
    summary = {"dataset": dataset_name, "checkpoint": str(checkpoint_label), "device": str(device),
               "precision": precision, "evaluation_role": evaluation_role,
               "inference_views": len(INFERENCE_FLIPS) if self_ensemble else 1,
               "images": len(records), "mean_seconds": sum(r["seconds"] for r in records)/len(records),
               "records": records, "metrics_include_io_time": False}
    if metrics:
        if metric_set == "psnr_ssim":
            from monitoring import evaluate_psnr_ssim
            summary["metrics"] = evaluate_psnr_ssim(output_dir, reference_dir, dataset_name, save_report=save_report)["metrics"]
        elif save_report:
            summary["metrics"] = evaluate_outputs(output_dir, reference_dir, dataset_name, device, no_lpips, no_fid)["metrics"]
        else:
            with tempfile.TemporaryDirectory(prefix="sdruie-eval-") as scratch:
                summary["metrics"] = evaluate_outputs(output_dir, reference_dir, dataset_name, device,
                                                       no_lpips, no_fid, report_dir=scratch)["metrics"]
        summary["metric_set"] = metric_set
    if save_report:
        json_write(output_dir/"inference_summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/retained_best.yaml"))
    p.add_argument("--checkpoint", type=Path, default=Path("runs/LSUI400/best_checkpoint.pt"))
    p.add_argument("--input-dir", type=Path, default=Path("Testdata/LSUI400/testimage"))
    p.add_argument("--reference-dir", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("results/LSUI400"))
    p.add_argument("--dataset-name", default="LSUI400")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=("no", "fp16", "bf16"), default="no")
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--max-images", type=int)
    p.add_argument("--metrics", choices=("auto", "none"), default="none")
    p.add_argument("--metric-set", choices=("full", "psnr_ssim"), default="psnr_ssim")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--no-fid", action="store_true")
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--self-ensemble", action="store_true", help="Average identity/H/V/HV after undoing flips; four predictions per image")
    p.add_argument("--save-report", action="store_true", help="Also save metric and inference reports")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    if not (Path(__file__).parent / "models/model.py").is_file():
        p.error("Inference requires the full SDR-UIE source package.")
    config = load_config(args.config, args.set) if args.config else {}
    if args.set and not args.config:
        p.error("--set requires --config")
    device = select_torch_device(torch, args.device)
    model, checkpoint = load_model(args.checkpoint, device, config.get("model"), args.use_ema)
    summary = run_inference(model, args.input_dir, args.output_dir, device=device,
             reference_dir=args.reference_dir, dataset_name=args.dataset_name, max_side=args.max_side,
             max_images=args.max_images, metrics=args.metrics != "none", no_lpips=args.no_lpips,
             no_fid=args.no_fid, precision=args.precision, checkpoint_label=args.checkpoint,
             metric_set=args.metric_set,
             self_ensemble=args.self_ensemble, save_report=args.save_report,
             evaluation_role=checkpoint.get("checkpoint_role", "fixed_final_epoch" if args.checkpoint.name == "final_checkpoint.pt" else "intermediate_checkpoint"))
    if summary.get("metrics"):
        print(" | ".join(f"{name}={value:.6f}" for name,value in summary["metrics"].items() if value is not None))
    print(f"Saved {summary['images']} images; mean {summary['mean_seconds']:.4f} seconds/image")


if __name__ == "__main__":
    main()
