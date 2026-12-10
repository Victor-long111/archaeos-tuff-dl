# run_train.py (FINAL UPDATED)
# - Supports model.type -> --model-type including: plain_unet / resunet / attresunet / deeplabv3p / segformer
# - Supports SMP encoder args: model.encoder_name / model.encoder_weights -> --encoder-name / --encoder-weights
# - Keeps: line-balanced sampler, balanced-batch sampler, w_seg, DS/Aux/Att flags, loss options, lists, etc.
# - Safe: passes DS/Aux flags even for baselines (train.py will warn/ignore as implemented)

import os
import sys
import argparse
import subprocess
from pathlib import Path
import yaml


def _as_bool(x, default=False):
    if x is None:
        return default
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    s = str(x).strip().lower()
    return s in ("1", "true", "yes", "y", "on")


def _norm_loss_type(loss_cfg: dict):
    """
    Map yaml loss.type to internal cli loss-type.
    Accept:
      - MaskedBCEDiceLoss / bce_dice / bce+dice
      - MaskedFocalDiceLoss / focal_dice / focal+dice
    """
    t = str(loss_cfg.get("type", "MaskedBCEDiceLoss")).strip().lower()
    t = t.replace("-", "_").replace("+", "_").replace(" ", "_")
    if "focal" in t:
        return "focal_dice"
    return "bce_dice"


def _get_any(d: dict, keys, default=None):
    """Return first existing key in d."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _norm_model_type(x: str) -> str:
    x = (x or "").strip().lower()
    x = x.replace(" ", "").replace("-", "").replace("_", "")
    alias = {
        "attresunet": "attresunet",
        "attentionresunet": "attresunet",
        "resunet": "resunet",
        "residualunet": "resunet",
        "residualu-net": "resunet",
        "plainunet": "plain_unet",
        "unet": "plain_unet",
        "plain_unet": "plain_unet",
        "deeplabv3p": "deeplabv3p",
        "deeplabv3plus": "deeplabv3p",
        "deeplabv3+": "deeplabv3p",
        "segformer": "segformer",
    }
    return alias.get(x, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="path to yaml config")
    ap.add_argument("--dry-run", action="store_true", help="only print command, do not run")
    ap.add_argument("--task", type=int, choices=range(9), help="Zero-based training matrix index")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp = cfg.get("experiment", {})
    data = cfg.get("data", {})
    model = cfg.get("model", {})
    train = cfg.get("train", {})
    loss = cfg.get("loss", {})
    metrics = cfg.get("metrics", {})
    debug = cfg.get("debug", {})          # optional
    sampler_cfg = cfg.get("sampler", {})  # optional

    if args.task is not None:
        matrix = cfg["matrix"]
        fractions, seeds = matrix["fractions"], matrix["seeds"]
        if len(set(fractions)) != 3 or len(set(seeds)) != 3:
            ap.error("Expected three different fractions and seeds.")
        f, s = divmod(args.task, len(seeds))
        sampler_cfg["pos_frac"] = fractions[f]
        exp["seed"] = seeds[s]
        tag = f"pos{round(100 * fractions[f]):02d}_seed{seeds[s]}"
        exp["outdir"] = str(Path(matrix["output_root"]) / tag)

    # ---- resolve train.py path (same folder as this run_train.py) ----
    this_dir = Path(__file__).resolve().parent
    train_py = this_dir / "train.py"
    if not train_py.exists():
        raise FileNotFoundError(f"train.py not found at: {train_py}")

    # ---- required fields ----
    outdir = exp.get("outdir", "")
    if not outdir:
        raise ValueError("experiment.outdir is required in config")

    patch_root = data.get("patch_root", "")
    if not patch_root:
        raise ValueError("data.patch_root is required in config")

    # allow optional different val_root
    val_root = data.get("val_root", "") or patch_root

    train_list = data.get("train_list", "")
    val_list = data.get("val_list", "")
    test_list = data.get("test_list", "")  # optional (train.py may ignore if not implemented)

    input_keys = data.get("input_keys", ["raw", "env", "rms", "ifreq"])

    python_exe = sys.executable

    # ---- model type ----
    model_type_raw = str(model.get("type", model.get("arch", "attresunet")))
    model_type = _norm_model_type(model_type_raw)

    # ---- optional: encoder settings for SMP models ----
    encoder_name = str(model.get("encoder_name", "") or "").strip()
    encoder_weights = str(model.get("encoder_weights", "imagenet") or "imagenet").strip()

    cmd = [
        python_exe, str(train_py),
        "--train-root", str(patch_root),
        "--val-root", str(val_root),
        "--outdir", str(outdir),
        "--epochs", str(train.get("epochs", 30)),
        "--batch", str(data.get("batch", 16)),
        "--lr", str(train.get("lr", 2e-4)),
        "--weight-decay", str(train.get("weight_decay", 1e-4)),
        "--num-workers", str(data.get("num_workers", 4)),
        "--thr", str(metrics.get("threshold", 0.5)),
        "--seed", str(exp.get("seed", 42)),
        "--base", str(model.get("base", 32)),
        "--norm", str(model.get("norm", "bn")),
        "--input-keys", *[str(k) for k in input_keys],
        "--model-type", model_type,
    ]

    # lists (preferred)
    if train_list and val_list:
        cmd += ["--train-list", str(train_list), "--val-list", str(val_list)]
    if test_list:
        cmd += ["--test-list", str(test_list)]  # harmless if train.py ignores

    # encoder args only when user provides (recommended) OR for SMP models (default fallback)
    # If you want always set defaults for SMP, keep this logic:
    if model_type in ("deeplabv3p", "segformer"):
        if not encoder_name:
            encoder_name = "resnet34" if model_type == "deeplabv3p" else "mit_b0"
        if encoder_weights.lower() in ("none", "null", ""):
            encoder_weights = "none"
        cmd += ["--encoder-name", encoder_name, "--encoder-weights", encoder_weights]
    else:
        # non-SMP: if user explicitly set encoder_name, still pass (train.py will just accept args)
        if encoder_name:
            cmd += ["--encoder-name", encoder_name, "--encoder-weights", encoder_weights]

    # ------------------------------------------------------------------
    # Model-family switches (valid mainly for attresunet/resunet).
    # Passing them for baselines is fine; train.py will ignore/warn.
    # ------------------------------------------------------------------

    # attention
    use_att = _as_bool(model.get("use_attention", True), default=True)
    if not use_att:
        cmd.append("--no-att")

    # dropout
    dropout_p = model.get("dropout_p", None)
    if dropout_p is not None:
        cmd += ["--dropout-p", str(float(dropout_p))]

    # deep supervision
    ds_on = _as_bool(model.get("deep_supervision", False), default=False)
    if ds_on:
        cmd.append("--deep-supervision")
        ds_w = model.get("ds_weights", None) or loss.get("ds_weights", None) or [0.125, 0.25, 0.5, 1.0]
        cmd += ["--ds-weights", *[str(float(x)) for x in ds_w]]

    # auxiliary heads
    aux_on = _as_bool(model.get("aux_heads", False), default=False)
    if aux_on:
        cmd.append("--aux-heads")

        # w_seg (allow user to set seg weight even with aux heads)
        w_seg = _get_any(loss, ["w_seg", "wSeg"], default=None)
        if w_seg is not None:
            cmd += ["--w-seg", str(float(w_seg))]

        w_edge = _get_any(loss, ["w_edge", "wEdge"], default=0.2)
        w_sdf = _get_any(loss, ["w_sdf", "wSdf"], default=0.1)
        sdf_delta = _get_any(loss, ["sdf_delta", "delta"], default=0.2)
        boundary_radius = _get_any(loss, ["boundary_radius", "radius"], default=1)
        sdf_clip = _get_any(loss, ["sdf_clip", "clip"], default=20.0)

        cmd += ["--w-edge", str(float(w_edge))]
        cmd += ["--w-sdf", str(float(w_sdf))]
        cmd += ["--sdf-delta", str(float(sdf_delta))]
        cmd += ["--boundary-radius", str(int(boundary_radius))]
        cmd += ["--sdf-clip", str(float(sdf_clip))]
    else:
        # even without aux heads, allow setting w_seg if user provides it
        w_seg = _get_any(loss, ["w_seg", "wSeg"], default=None)
        if w_seg is not None:
            cmd += ["--w-seg", str(float(w_seg))]

    # ---- loss branch ----
    loss_type = _norm_loss_type(loss)
    cmd += ["--loss-type", loss_type]

    if loss_type == "bce_dice":
        pos_w = _get_any(loss, ["pos_weight", "posWeight"], default=3.0)
        bce_w = _get_any(loss, ["bce_weight", "bce_w", "bceW"], default=0.7)
        dice_w = _get_any(loss, ["dice_weight", "dice_w", "diceW"], default=0.3)
        cmd += [
            "--pos-weight", str(float(pos_w)),
            "--bce-w", str(float(bce_w)),
            "--dice-w", str(float(dice_w)),
        ]
    else:
        focal_alpha = _get_any(loss, ["focal_alpha", "alpha"], default=0.25)
        focal_gamma = _get_any(loss, ["focal_gamma", "gamma"], default=2.0)
        focal_w = _get_any(loss, ["focal_weight", "focal_w", "focalW"], default=0.7)
        dice_w = _get_any(loss, ["dice_weight", "dice_w", "diceW"], default=0.3)
        cmd += [
            "--focal-alpha", str(float(focal_alpha)),
            "--focal-gamma", str(float(focal_gamma)),
            "--focal-w", str(float(focal_w)),
            "--dice-w", str(float(dice_w)),
        ]

    # grad clip
    if "grad_clip_norm" in train:
        cmd += ["--grad-clip-norm", str(float(train.get("grad_clip_norm")))]

    # amp / scheduler
    if _as_bool(train.get("amp", False), default=False):
        cmd.append("--amp")
    if _as_bool(train.get("use_scheduler", False), default=False):
        cmd.append("--use-scheduler")

    # resume
    resume = train.get("resume", "")
    if resume:
        cmd += ["--resume", str(resume)]

    # debug steps
    if "debug_steps" in debug:
        cmd += ["--debug-steps", str(int(debug.get("debug_steps", 0)))]

    # val debug
    if _as_bool(debug.get("val_debug", False), default=False):
        cmd.append("--val-debug")
        if "val_debug_every" in debug:
            cmd += ["--val-debug-every", str(int(debug.get("val_debug_every", 0)))]

    # train-eval loop
    if "train_eval_steps" in debug:
        cmd += ["--train-eval-steps", str(int(debug.get("train_eval_steps", 0)))]

    # ------------------------------------------------------------------
    # sampler switches
    # (A) batch-level balanced batches: BalancedBatchSampler
    # sampler:
    #   balanced_batch: true
    #   pos_per_batch: 8
    # (B) epoch-level sampling:
    #   - default: WeightedRandomSampler (pos/neg)
    #   - line-balanced sampler (sampler_mode=lineposneg), plus cap_per_line + posflags_cache
    # ------------------------------------------------------------------
    balanced_batch = _as_bool(sampler_cfg.get("balanced_batch", False), default=False)
    if balanced_batch:
        pos_per_batch = sampler_cfg.get("pos_per_batch", None)
        if pos_per_batch is None:
            bs = int(data.get("batch", 16))
            pos_per_batch = max(1, bs // 2)
        cmd += ["--balanced-batch", "--pos-per-batch", str(int(pos_per_batch))]
    else:
        use_sampler = _as_bool(sampler_cfg.get("use_sampler", False), default=False)
        if use_sampler:
            pos_frac = float(sampler_cfg.get("pos_frac", 0.5))
            pos_thr = float(sampler_cfg.get("pos_thr", 0.5))
            min_pos_px = int(sampler_cfg.get("min_pos_px", 8))
            mask_keys = sampler_cfg.get("mask_keys", ["mask", "gt", "label", "y", "target"])

            cmd += [
                "--use-sampler",
                "--pos-frac", str(pos_frac),
                "--pos-thr", str(pos_thr),
                "--min-pos-px", str(min_pos_px),
                "--mask-keys", *[str(k) for k in mask_keys],
            ]

            sampler_mode = str(sampler_cfg.get("sampler_mode", "") or "").strip()
            cap_per_line = sampler_cfg.get("cap_per_line", None)
            posflags_cache = str(sampler_cfg.get("posflags_cache", "") or "").strip()

            if sampler_mode:
                cmd += ["--sampler-mode", sampler_mode]

            if cap_per_line is not None and str(cap_per_line).strip() != "":
                cmd += ["--cap-per-line", str(int(cap_per_line))]

            if posflags_cache:
                cmd += ["--posflags-cache", posflags_cache]

    print("Command:")
    print(" ".join(cmd))

    if args.dry_run:
        return

    if not train_list or not val_list:
        ap.error("Provide both training and validation manifests.")
    sys.path.insert(0, str(this_dir.parent))
    from preprocessing.make_paper_splits import DEFAULT_TEST_LINES, canonical_line_id
    seen = set()
    for manifest in (train_list, val_list):
        paths = Path(manifest).read_text(encoding="utf-8").splitlines()
        if not any(row.strip() for row in paths):
            ap.error(f"Empty manifest: {manifest}")
        for row in paths:
            if not row.strip():
                continue
            patch = Path(row.strip()).resolve(strict=True)
            line = canonical_line_id(patch.name)
            if not line or line in DEFAULT_TEST_LINES:
                ap.error(f"Unknown or held-out profile: {patch.name}")
            if patch in seen:
                ap.error(f"Repeated patch path: {patch.name}")
            seen.add(patch)
    if not resume:
        Path(outdir).mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONPATH", None)

    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
