# sweep_thr_val.py (FINAL UPDATED)
# - Supports model-type: attresunet / resunet / plain_unet / deeplabv3p / segformer
# - Respects training structure: deep_supervision / aux_heads / no_att / dropout_p (for our models)
# - For SMP baselines (deeplabv3p/segformer): seg-only, DS/Aux ignored; supports encoder-name/weights
# - Uses NPZSegDataset (no augment) and caches logits for fast threshold sweep
# - Loads ckpt robustly (strict=False fallback) and can auto-infer args from ckpt config.json if present

import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset_loader import NPZSegDataset
from model import AttentionResUNet, PlainUNet
from utils import load_checkpoint, compute_metrics_from_logits


def read_list(txt_path: str):
    return [x.strip() for x in Path(txt_path).read_text().splitlines() if x.strip()]


def _maybe_autofill_from_ckpt(args):
    """
    If user didn't pass model/input_keys/etc, try reading:
      <ckpt_dir>/../config.json  (your train.py writes outdir/config.json)
    Only fills fields if args still at default values.
    """
    try:
        ckpt_path = Path(args.ckpt).resolve()
        # expected: outdir/checkpoints/best_model.pt -> outdir/config.json
        cfg_json = ckpt_path.parent.parent / "config.json"
        if not cfg_json.exists():
            return args

        cfg = json.loads(cfg_json.read_text())

        # input_keys: only override if user didn't explicitly set (still default list)
        if getattr(args, "_input_keys_user", False) is False:
            ik = cfg.get("input_keys", None)
            if isinstance(ik, list) and len(ik) > 0:
                args.input_keys = ik

        # model type
        if getattr(args, "_model_type_user", False) is False:
            mt = cfg.get("model_type", None)
            if isinstance(mt, str) and mt:
                args.model_type = mt

        # base/norm
        if getattr(args, "_base_user", False) is False:
            b = cfg.get("base", None)
            if isinstance(b, int):
                args.base = b
        if getattr(args, "_norm_user", False) is False:
            n = cfg.get("norm", None)
            if isinstance(n, str) and n:
                args.norm = n

        # DS/Aux/no_att/dropout
        if getattr(args, "_ds_user", False) is False:
            args.deep_supervision = bool(cfg.get("deep_supervision", False))
        if getattr(args, "_aux_user", False) is False:
            args.aux_heads = bool(cfg.get("aux_heads", False))
        if getattr(args, "_noatt_user", False) is False:
            args.no_att = bool(cfg.get("no_att", False))
        if getattr(args, "_drop_user", False) is False:
            args.dropout_p = float(cfg.get("dropout_p", 0.0))

        # encoder args for SMP baselines
        if getattr(args, "_encname_user", False) is False:
            en = cfg.get("encoder_name", "")
            if isinstance(en, str) and en:
                args.encoder_name = en
        if getattr(args, "_encw_user", False) is False:
            ew = cfg.get("encoder_weights", "imagenet")
            if isinstance(ew, str) and ew:
                args.encoder_weights = ew

        print(f"[AutoFill] Loaded training config: {cfg_json}")
    except Exception as e:
        print(f"[AutoFill] skipped due to error: {e}")
    return args


@torch.no_grad()
def _forward_logits(model, x):
    """
    Compatible with:
      - plain seg output: Tensor (B,1,H,W)
      - deep supervision: list/tuple of tensors -> take last
      - aux heads: dict with key "seg" (and maybe "edge","sdf")
      - SMP models: Tensor (B,1,H,W)
    """
    out = model(x)

    if isinstance(out, dict):
        seg = out.get("seg", None)
        if seg is None:
            raise KeyError("Model output dict has no key 'seg'.")
    else:
        seg = out

    if isinstance(seg, (list, tuple)):
        logits = seg[-1]
    else:
        logits = seg

    return logits


def build_model(args):
    """
    Build model to match the checkpoint structure.
    NOTE:
      - plain_unet baseline: ignores DS/Aux/Att flags (seg-only).
      - resunet: AttentionResUNet with use_att=False
      - attresunet: AttentionResUNet with attention optional
      - deeplabv3p/segformer: SMP baselines seg-only, ignore DS/Aux
    """
    in_ch = len(args.input_keys)

    if args.model_type == "plain_unet":
        if args.deep_supervision or args.aux_heads or (not args.no_att):
            print("[INFO] plain_unet: ignoring deep_supervision/aux_heads/attention flags (seg-only).")
        return PlainUNet(in_channels=in_ch, base=args.base, norm=args.norm)

    if args.model_type == "resunet":
        return AttentionResUNet(
            in_channels=in_ch,
            base=args.base,
            norm=args.norm,
            use_att=False,
            deep_supervision=bool(args.deep_supervision),
            aux_heads=bool(args.aux_heads),
            dropout_p=float(args.dropout_p),
        )

    if args.model_type == "attresunet":
        return AttentionResUNet(
            in_channels=in_ch,
            base=args.base,
            norm=args.norm,
            use_att=(not args.no_att),
            deep_supervision=bool(args.deep_supervision),
            aux_heads=bool(args.aux_heads),
            dropout_p=float(args.dropout_p),
        )

    if args.model_type == "deeplabv3p":
        if args.deep_supervision or args.aux_heads:
            print("[INFO] deeplabv3p: seg-only baseline; ignoring deep_supervision/aux_heads.")
        import segmentation_models_pytorch as smp
        enc = (args.encoder_name or "resnet34").strip()
        ew = args.encoder_weights
        if ew is not None and str(ew).lower() in ("none", "null", ""):
            ew = None
        return smp.DeepLabV3Plus(
            encoder_name=enc,
            encoder_weights=ew,
            in_channels=in_ch,
            classes=1,
            activation=None,
        )

    if args.model_type == "segformer":
        if args.deep_supervision or args.aux_heads:
            print("[INFO] segformer: seg-only baseline; ignoring deep_supervision/aux_heads.")
        import segmentation_models_pytorch as smp
        enc = (args.encoder_name or "mit_b0").strip()
        ew = args.encoder_weights
        if ew is not None and str(ew).lower() in ("none", "null", ""):
            ew = None
        return smp.Segformer(
            encoder_name=enc,
            encoder_weights=ew,
            in_channels=in_ch,
            classes=1,
            activation=None,
        )

    raise RuntimeError(f"Unsupported model_type={args.model_type}")


@torch.no_grad()
def eval_thresholds(model, dl, thresholds, device):
    """
    Return:
      results: list of dicts per thr
      best: dict (best by IoU)
    """
    all_logits, all_tgt, all_valid = [], [], []

    model.eval()
    for b in dl:
        x = b["x"].to(device, non_blocking=True)
        tgt = b["target"].to(device, non_blocking=True)
        valid = b["valid"].to(device, non_blocking=True)

        logits = _forward_logits(model, x)  # (B,1,H,W)
        all_logits.append(logits.detach().cpu())
        all_tgt.append(tgt.detach().cpu())
        all_valid.append(valid.detach().cpu())

    results = []
    best = None

    for thr in thresholds:
        agg = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

        for logits, tgt, valid in zip(all_logits, all_tgt, all_valid):
            m = compute_metrics_from_logits(logits, tgt, valid, thr=float(thr))
            for k in agg:
                agg[k] += int(m[k])

        tp, fp, fn, tn = agg["tp"], agg["fp"], agg["fn"], agg["tn"]
        eps = 1e-9
        iou = tp / (tp + fp + fn + eps)
        dice = (2 * tp) / (2 * tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)

        row = {
            "thr": float(thr),
            "iou": float(iou),
            "dice": float(dice),
            "precision": float(precision),
            "recall": float(recall),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }
        results.append(row)

        if (best is None) or (row["iou"] > best["iou"]):
            best = row

    return results, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-list", required=True, type=str)
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--out-json", default="", type=str)

    ap.add_argument("--batch", default=64, type=int)
    ap.add_argument("--num-workers", default=8, type=int)

    ap.add_argument("--base", default=32, type=int)
    ap.add_argument("--norm", default="gn", type=str)
    ap.add_argument("--input-keys", nargs="+", default=["raw", "env", "rms"])

    # threshold sweep range
    ap.add_argument("--thr-min", default=0.01, type=float)
    ap.add_argument("--thr-max", default=0.30, type=float)
    ap.add_argument("--thr-step", default=0.01, type=float)

    # MUST match training config of the ckpt
    ap.add_argument("--model-type", default="attresunet",
                    choices=["attresunet", "resunet", "plain_unet", "deeplabv3p", "segformer"])
    ap.add_argument("--deep-supervision", action="store_true")
    ap.add_argument("--aux-heads", action="store_true")
    ap.add_argument("--no-att", action="store_true")
    ap.add_argument("--dropout-p", type=float, default=0.0)

    # SMP encoder args (only for deeplabv3p/segformer)
    ap.add_argument("--encoder-name", type=str, default="")
    ap.add_argument("--encoder-weights", type=str, default="imagenet")

    args = ap.parse_args()

    # mark whether user explicitly set these (to decide autofill)
    args._input_keys_user = "--input-keys" in " ".join(__import__("sys").argv)
    args._model_type_user = "--model-type" in " ".join(__import__("sys").argv)
    args._base_user = "--base" in " ".join(__import__("sys").argv)
    args._norm_user = "--norm" in " ".join(__import__("sys").argv)
    args._ds_user = "--deep-supervision" in " ".join(__import__("sys").argv)
    args._aux_user = "--aux-heads" in " ".join(__import__("sys").argv)
    args._noatt_user = "--no-att" in " ".join(__import__("sys").argv)
    args._drop_user = "--dropout-p" in " ".join(__import__("sys").argv)
    args._encname_user = "--encoder-name" in " ".join(__import__("sys").argv)
    args._encw_user = "--encoder-weights" in " ".join(__import__("sys").argv)

    # try autofill
    args = _maybe_autofill_from_ckpt(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = read_list(args.val_list)
    ds = NPZSegDataset(files, input_keys=args.input_keys, augment=None, return_aux=False)
    dl = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model = build_model(args).to(device)

    # robust ckpt load: strict first, fallback to strict=False if needed
    try:
        ckpt = load_checkpoint(args.ckpt, model, optimizer=None, map_location=device)
    except Exception as e:
        print(f"[WARN] strict load failed: {e}")
        print("[WARN] retry with strict=False")
        ckpt = load_checkpoint(args.ckpt, model, optimizer=None, map_location=device, strict=False)

    print(f"Loaded ckpt: {args.ckpt}")
    if isinstance(ckpt, dict) and "best_metric" in ckpt:
        print(f"ckpt.best_metric (saved): {ckpt['best_metric']}")

    # thresholds
    tmin, tmax, tstep = args.thr_min, args.thr_max, args.thr_step
    n = int(round((tmax - tmin) / tstep)) + 1
    thresholds_fine = [round(tmin + i * tstep, 6) for i in range(n)]
    thresholds_coarse = [round(i / 20, 2) for i in range(1, 20)]  # 0.05..0.95

    print(f"Fine sweep: {thresholds_fine[0]}..{thresholds_fine[-1]} step={tstep} (N={len(thresholds_fine)})")
    print(f"Coarse sweep: {thresholds_coarse[0]}..{thresholds_coarse[-1]} (N={len(thresholds_coarse)})")

    print("\n=== Fine sweep ===")
    fine_res, fine_best = eval_thresholds(model, dl, thresholds_fine, device)
    for r in fine_res:
        print(
            f"thr={r['thr']:.2f} iou={r['iou']:.4f} dice={r['dice']:.4f} "
            f"P={r['precision']:.4f} R={r['recall']:.4f}"
        )

    print("\n=== Coarse sweep ===")
    coarse_res, coarse_best = eval_thresholds(model, dl, thresholds_coarse, device)
    for r in coarse_res:
        print(
            f"thr={r['thr']:.2f} iou={r['iou']:.4f} dice={r['dice']:.4f} "
            f"P={r['precision']:.4f} R={r['recall']:.4f}"
        )

    best = fine_best if fine_best["iou"] >= coarse_best["iou"] else coarse_best

    print("\n==============================")
    print("BEST by IoU:")
    print(best)
    print("==============================\n")

    out_json = args.out_json
    if not out_json:
        out_json = str(Path(args.ckpt).with_suffix("").as_posix() + "_thr_sweep_val.json")

    payload = {
        "val_list": args.val_list,
        "ckpt": args.ckpt,
        "input_keys": args.input_keys,
        "model": {
            "model_type": args.model_type,
            "base": args.base,
            "norm": args.norm,
            "deep_supervision": bool(args.deep_supervision),
            "aux_heads": bool(args.aux_heads),
            "no_att": bool(args.no_att),
            "dropout_p": float(args.dropout_p),
            "encoder_name": getattr(args, "encoder_name", ""),
            "encoder_weights": getattr(args, "encoder_weights", "imagenet"),
        },
        "fine": {
            "thr_min": tmin,
            "thr_max": tmax,
            "thr_step": tstep,
            "results": fine_res,
            "best": fine_best,
        },
        "coarse": {"results": coarse_res, "best": coarse_best},
        "best": best,
    }
    Path(out_json).write_text(json.dumps(payload, indent=2))
    print("Saved:", out_json)


if __name__ == "__main__":
    main()
