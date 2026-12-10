# inference.py (AUTO-ARCH LOAD FIXED v4 + POSTPROCESS + 3 QC PNGs)
import os
import re
import glob
import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from utils import ensure_dir, load_checkpoint
from model import AttentionResUNet
from dataset_loader import find_key_case_insensitive, zscore_valid_aware
from label_processor import IGNORE_VAL


# -----------------------------
# basic helpers
# -----------------------------
def _ensure_2d(a):
    if a is None:
        return None
    if a.ndim == 3:
        a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(f"Expect 2D array, got shape={a.shape}")
    return a


# -----------------------------
# attribute compute (optional)
# -----------------------------
def compute_env(raw_hw: np.ndarray, log1p: bool = True):
    try:
        from scipy.signal import hilbert
    except Exception as e:
        raise RuntimeError("scipy is required to compute env (scipy.signal.hilbert).") from e
    analytic = hilbert(raw_hw, axis=0)
    env = np.abs(analytic).astype(np.float32)
    if log1p:
        env = np.log1p(env).astype(np.float32)
    return env


def compute_rms(raw_hw: np.ndarray, win: int = 21):
    try:
        from scipy.ndimage import uniform_filter1d
    except Exception as e:
        raise RuntimeError("scipy is required to compute rms (scipy.ndimage.uniform_filter1d).") from e
    x2 = (raw_hw.astype(np.float32) ** 2)
    m = uniform_filter1d(x2, size=int(win), axis=0, mode="nearest")
    rms = np.sqrt(np.maximum(m, 0.0)).astype(np.float32)
    return rms


def compute_ifreq(raw_hw: np.ndarray,
                  dt_ms: float = 1.0,
                  smooth: int = 5,
                  clip: float = 250.0,
                  gate: bool = True,
                  gate_pct: float = 10.0):
    try:
        from scipy.signal import hilbert
        from scipy.ndimage import uniform_filter1d
    except Exception as e:
        raise RuntimeError("scipy is required to compute ifreq (hilbert + uniform_filter1d).") from e

    raw = raw_hw.astype(np.float32)
    analytic = hilbert(raw, axis=0)
    phase = np.unwrap(np.angle(analytic), axis=0).astype(np.float32)

    dphi = np.diff(phase, axis=0, prepend=phase[0:1, :])
    dt = float(dt_ms) / 1000.0
    dt = dt if dt > 0 else 1e-3
    ifreq = (dphi / (2.0 * np.pi * dt)).astype(np.float32)

    if smooth and int(smooth) > 1:
        ifreq = uniform_filter1d(ifreq, size=int(smooth), axis=0, mode="nearest").astype(np.float32)

    if gate:
        env = np.abs(analytic).astype(np.float32)
        thr = np.percentile(env, float(gate_pct))
        ifreq = np.where(env >= thr, ifreq, 0.0).astype(np.float32)

    ifreq = np.abs(ifreq)
    if clip and float(clip) > 0:
        ifreq = np.clip(ifreq, 0.0, float(clip)).astype(np.float32)
    return ifreq


# -----------------------------
# load full-line arrays
# -----------------------------
def load_line_arrays(npz_path: str, input_keys,
                     compute_missing: bool = False,
                     env_log1p: bool = True,
                     rms_win: int = 21,
                     dt_ms: float = 1.0,
                     ifreq_smooth: int = 5,
                     ifreq_clip: float = 250.0,
                     ifreq_gate: bool = True,
                     ifreq_gate_pct: float = 10.0,
                     save_augmented_npz: str = None):
    with np.load(npz_path, allow_pickle=False) as d:
        keys = list(d.files)

        msk_k = find_key_case_insensitive(keys, ["mask", "msk", "label", "gt"])
        mask = None
        if msk_k is not None:
            mask = _ensure_2d(d[msk_k]).astype(np.int16)

        raw_k = find_key_case_insensitive(keys, ["raw"])
        raw = None
        if raw_k is not None:
            raw = _ensure_2d(d[raw_k]).astype(np.float32)

        chans = []
        H = W = None
        computed = {}

        for name in input_keys:
            kk = find_key_case_insensitive(keys, [name])
            if kk is not None:
                x = _ensure_2d(d[kk]).astype(np.float32)
            else:
                if (not compute_missing) or (raw is None):
                    raise KeyError(f"{os.path.basename(npz_path)} missing key '{name}'")

                n = name.lower()
                if n == "env":
                    x = compute_env(raw, log1p=env_log1p)
                elif n == "rms":
                    x = compute_rms(raw, win=rms_win)
                elif n == "ifreq":
                    x = compute_ifreq(raw, dt_ms=dt_ms, smooth=ifreq_smooth,
                                      clip=ifreq_clip, gate=ifreq_gate, gate_pct=ifreq_gate_pct)
                elif n == "raw":
                    x = raw
                else:
                    raise KeyError(f"{os.path.basename(npz_path)} missing key '{name}' (no auto-compute rule).")
                computed[name] = x

            if H is None:
                H, W = x.shape
            if x.shape != (H, W):
                raise ValueError(f"key '{name}' shape {x.shape} != {(H, W)}")
            chans.append(x)

        x = np.stack(chans, axis=0)  # (C,H,W)

    if save_augmented_npz is not None and compute_missing and raw is not None:
        out = {"raw": raw.astype(np.float32)}
        for k, v in computed.items():
            out[k] = v.astype(np.float32)
        if mask is not None:
            out["mask"] = mask.astype(np.int16)
        np.savez_compressed(save_augmented_npz, **out)

    return x, mask


# -----------------------------
# output extraction
# -----------------------------
def _extract_logits(out):
    if isinstance(out, dict):
        for k in ["seg", "logits", "out", "main"]:
            if k in out:
                out = out[k]
                break
        else:
            raise KeyError(f"Model output dict has no seg/logits/out/main keys: {list(out.keys())}")

    if isinstance(out, (list, tuple)):
        out = out[-1]

    if not torch.is_tensor(out):
        raise TypeError(f"Unsupported logits type: {type(out)}")
    return out


# -----------------------------
# sdf conversions
# -----------------------------
def sdf_to_heat_boundary(sdf: np.ndarray, tau: float = 0.15):
    tau = max(float(tau), 1e-6)
    return np.exp(-np.abs(sdf) / tau).astype(np.float32)


def sdf_to_inside_prob(sdf: np.ndarray, tau: float = 0.15):
    tau = max(float(tau), 1e-6)
    return (1.0 / (1.0 + np.exp(-sdf / tau))).astype(np.float32)


# -----------------------------
# valid mask from raw (for normalization)
# -----------------------------
def build_valid_mask_from_raw(raw_hw: np.ndarray, pct: float = 10.0, ignore_val: int = IGNORE_VAL):
    env = np.abs(raw_hw).astype(np.float32)
    thr = np.percentile(env, float(pct))
    valid = (env >= thr)
    m = np.zeros_like(raw_hw, dtype=np.int16)
    m[~valid] = int(ignore_val)
    return m


# -----------------------------
# postprocess: remove small/short components (to reduce false positives)
# -----------------------------
def postprocess_binary(bin_hw: np.ndarray,
                       min_area: int = 0,
                       min_trace_span: int = 0,
                       min_time_span: int = 0):
    if (min_area <= 0) and (min_trace_span <= 0) and (min_time_span <= 0):
        return bin_hw.astype(np.uint8)

    try:
        from scipy.ndimage import label
    except Exception:
        print("[WARN] scipy not available, skip postprocess.")
        return bin_hw.astype(np.uint8)

    lab, n = label(bin_hw.astype(np.int8))
    if n <= 0:
        return bin_hw.astype(np.uint8)

    out = np.zeros_like(bin_hw, dtype=np.uint8)
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if ys.size == 0:
            continue
        area = int(ys.size)
        span_x = int(xs.max() - xs.min() + 1)
        span_y = int(ys.max() - ys.min() + 1)

        if (min_area > 0 and area < min_area):
            continue
        if (min_trace_span > 0 and span_x < min_trace_span):
            continue
        if (min_time_span > 0 and span_y < min_time_span):
            continue

        out[ys, xs] = 1
    return out


# -----------------------------
# sliding window inference
# -----------------------------
def sliding_window_infer(
    x_chw: np.ndarray,
    model,
    device: torch.device,
    patch=256,
    stride=128,
    norm_mask_hw=None,
    ignore_val=IGNORE_VAL,
    no_norm: bool = False,
    min_valid_norm: int = 32,
    return_aux: bool = False,
    pred_sdf_clip: float = 1.0,
    amp: bool = False,
):
    C, H, W = x_chw.shape

    seg_prob = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)

    edge_prob = None
    sdf_map = None
    if return_aux:
        edge_prob = np.zeros((H, W), dtype=np.float32)
        sdf_map = np.zeros((H, W), dtype=np.float32)

    wy = np.hanning(patch).astype(np.float32)
    wx = np.hanning(patch).astype(np.float32)
    win = np.outer(wy, wx)
    win = win / (win.max() + 1e-6)

    max_top = max(0, H - patch)
    max_left = max(0, W - patch)

    model.eval()

    use_amp = bool(amp) and (device.type == "cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp) if device.type == "cuda" else nullcontext()

    with torch.no_grad():
        top_list = list(range(0, max_top + 1, stride)) if max_top > 0 else [0]
        left_list = list(range(0, max_left + 1, stride)) if max_left > 0 else [0]

        for top in top_list:
            for left in left_list:
                t0 = min(top, max_top)
                l0 = min(left, max_left)

                crop = x_chw[:, t0:t0 + patch, l0:l0 + patch]  # (C,h,w)

                # normalize BEFORE padding
                if not no_norm:
                    if norm_mask_hw is not None:
                        m_crop = norm_mask_hw[t0:t0 + crop.shape[1], l0:l0 + crop.shape[2]]
                        crop = zscore_valid_aware(
                            crop.astype(np.float32),
                            m_crop.astype(np.int16),
                            ignore_val=int(ignore_val),
                            eps=1e-6,
                            min_valid=int(min_valid_norm),
                        )
                    else:
                        eps = 1e-6
                        mean = crop.mean(axis=(1, 2), keepdims=True)
                        std = crop.std(axis=(1, 2), keepdims=True)
                        crop = (crop - mean) / (std + eps)

                ph = patch - crop.shape[1]
                pw = patch - crop.shape[2]
                crop_t = torch.from_numpy(crop[None, ...]).to(device)  # (1,C,h,w)
                if ph > 0 or pw > 0:
                    crop_t = F.pad(crop_t, (0, max(0, pw), 0, max(0, ph)), mode="replicate")

                with autocast_ctx:
                    out = model(crop_t)

                logits = _extract_logits(out)
                p = torch.sigmoid(logits)[0, 0].float().detach().cpu().numpy().astype(np.float32)

                if ph > 0 or pw > 0:
                    p = p[:crop.shape[1], :crop.shape[2]]
                    win_use = win[:crop.shape[1], :crop.shape[2]]
                else:
                    win_use = win

                seg_prob[t0:t0 + crop.shape[1], l0:l0 + crop.shape[2]] += p * win_use
                wsum[t0:t0 + crop.shape[1], l0:l0 + crop.shape[2]] += win_use

                if return_aux and isinstance(out, dict):
                    if "edge" in out and out["edge"] is not None:
                        e_logits = out["edge"]
                        if isinstance(e_logits, (list, tuple)):
                            e_logits = e_logits[-1]
                        e = torch.sigmoid(e_logits)[0, 0].float().detach().cpu().numpy().astype(np.float32)
                        if ph > 0 or pw > 0:
                            e = e[:crop.shape[1], :crop.shape[2]]
                        edge_prob[t0:t0 + crop.shape[1], l0:l0 + crop.shape[2]] += e * win_use

                    if "sdf" in out and out["sdf"] is not None:
                        s = out["sdf"]
                        if isinstance(s, (list, tuple)):
                            s = s[-1]
                        s = s[0, 0].float().detach().cpu().numpy().astype(np.float32)
                        if pred_sdf_clip is not None and float(pred_sdf_clip) > 0:
                            s = np.clip(s, -float(pred_sdf_clip), float(pred_sdf_clip))
                        if ph > 0 or pw > 0:
                            s = s[:crop.shape[1], :crop.shape[2]]
                        sdf_map[t0:t0 + crop.shape[1], l0:l0 + crop.shape[2]] += s * win_use

    seg_prob = seg_prob / (wsum + 1e-6)

    if not return_aux:
        return seg_prob

    edge_prob = edge_prob / (wsum + 1e-6)
    sdf_map = sdf_map / (wsum + 1e-6)
    return {"seg_prob": seg_prob, "edge_prob": edge_prob, "sdf": sdf_map}


# -----------------------------
# plotting
# -----------------------------
def qc_plot(raw_like: np.ndarray,
            show_map: np.ndarray,
            mask=None,
            thr=0.5,
            out_png=None,
            title="",
            cmap_overlay="turbo",
            overlay_alpha=0.45,
            draw_contour=True,
            contour_mask=None):
    """
    show_map: continuous map (0-1 score or any continuous map) shown with imshow
    contour_mask: binary mask used for the contour (pred_bin or pred_bin_pp); if None, show_map >= thr is used
    """
    H, W = show_map.shape
    plt.figure(figsize=(14, 6))

    if raw_like is not None:
        v = np.std(raw_like) * 2.0 + 1e-6
        plt.imshow(raw_like, cmap="gray", aspect="auto", vmin=-v, vmax=v)
    else:
        plt.imshow(np.zeros((H, W), np.float32), cmap="gray", aspect="auto")

    plt.imshow(show_map, cmap=cmap_overlay, alpha=float(overlay_alpha), aspect="auto")

    if draw_contour:
        if contour_mask is None:
            pred = (show_map >= float(thr)).astype(np.float32)
        else:
            pred = (contour_mask > 0).astype(np.float32)
        plt.contour(pred, levels=[0.5], colors="lime", linewidths=1.2)

    if mask is not None:
        valid = (mask != IGNORE_VAL)
        pos = (mask == 1) & valid
        plt.contour(pos.astype(np.float32), levels=[0.5], colors="yellow", linewidths=1.2)

    plt.title(title)
    plt.xlabel("Trace")
    plt.ylabel("Time")
    plt.tight_layout()
    if out_png:
        plt.savefig(out_png, dpi=200)
        plt.close()
    else:
        plt.show()


# -----------------------------
# file resolving
# -----------------------------
def resolve_line_files(line_npz, line_dir, lines):
    files = []
    if line_npz is not None and len(line_npz) > 0:
        files.extend(line_npz)

    if line_dir is not None and lines is not None and len(lines) > 0:
        all_npz = glob.glob(os.path.join(line_dir, "**", "*.npz"), recursive=True)
        for token in lines:
            pat = re.compile(rf"(^|[_\-]){re.escape(token)}([_\.\-]|$)")
            hit = [p for p in all_npz if pat.search(os.path.basename(p))]
            if len(hit) == 0:
                hit = [p for p in all_npz if token in os.path.basename(p)]
            if len(hit) == 0:
                print(f"[WARN] No npz matched token='{token}' under {line_dir}")
            else:
                files.extend(sorted(hit))

    seen = set()
    uniq = []
    for p in files:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            uniq.append(ap)
    return uniq


# -----------------------------
# checkpoint arch inference
# -----------------------------
def infer_arch_from_ckpt(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("model", ckpt)
    keys = list(sd.keys()) if isinstance(sd, dict) else []

    has_ds = any(k.startswith("ds1.") or k.startswith("ds2.") or k.startswith("ds3.") for k in keys)
    has_edge = any(k.startswith("edge_head.") for k in keys)
    has_sdf = any(k.startswith("sdf_head.") for k in keys)
    has_aux = bool(has_edge or has_sdf)
    return has_ds, has_aux


# -----------------------------
# main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--line-npz", type=str, nargs="*", default=None)
    ap.add_argument("--line-dir", type=str, default=None)
    ap.add_argument("--lines", type=str, nargs="*", default=None)

    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--input-keys", nargs="+", default=["raw", "env", "rms"])
    ap.add_argument("--outdir", type=str, required=True)

    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--thr", type=float, default=0.5)

    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--norm", type=str, default="gn", choices=["bn", "gn", "none"])
    ap.add_argument("--no-att", action="store_true")

    ap.add_argument("--deep-supervision", action="store_true")
    ap.add_argument("--aux-heads", action="store_true")
    ap.add_argument("--auto-arch", action="store_true")
    ap.add_argument("--strict-load", action="store_true")

    ap.add_argument("--compute-missing", action="store_true")
    ap.add_argument("--save-augmented", action="store_true")

    ap.add_argument("--env-log1p", action="store_true")
    ap.add_argument("--rms-win", type=int, default=21)
    ap.add_argument("--dt-ms", type=float, default=1.0)
    ap.add_argument("--ifreq-smooth", type=int, default=5)
    ap.add_argument("--ifreq-clip", type=float, default=250.0)
    ap.add_argument("--ifreq-gate", action="store_true")
    ap.add_argument("--ifreq-gate-pct", type=float, default=10.0)

    ap.add_argument("--no-norm", action="store_true")
    ap.add_argument("--min-valid-norm", type=int, default=32)

    ap.add_argument("--valid-from-raw", action="store_true")
    ap.add_argument("--raw-valid-pct", type=float, default=10.0)

    ap.add_argument("--save-aux", action="store_true")
    ap.add_argument("--vis-mode", type=str, default="heat_seg",
                    choices=["seg", "heat_boundary", "sdf_inside", "heat_seg"])
    ap.add_argument("--sdf-tau", type=float, default=0.12)

    ap.add_argument("--pred-sdf-clip", type=float, default=1.0)
    ap.add_argument("--overlay-alpha", type=float, default=0.45)

    ap.add_argument("--post-min-area", type=int, default=160)
    ap.add_argument("--post-min-trace-span", type=int, default=70)
    ap.add_argument("--post-min-time-span", type=int, default=6)

    ap.add_argument("--amp", action="store_true")

    args = ap.parse_args()

    ensure_dir(args.outdir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_ckpt, aux_ckpt = infer_arch_from_ckpt(args.ckpt)
    if args.auto_arch:
        deep_supervision = bool(args.deep_supervision or ds_ckpt)
        aux_heads = bool(args.aux_heads or aux_ckpt)
    else:
        deep_supervision = bool(args.deep_supervision)
        aux_heads = bool(args.aux_heads)

    if args.save_aux:
        aux_heads = True

    print(f"[ARCH] ckpt_has_ds={ds_ckpt} ckpt_has_aux={aux_ckpt} | "
          f"use_deep_supervision={deep_supervision} use_aux_heads={aux_heads}")

    model = AttentionResUNet(
        in_channels=len(args.input_keys),
        base=args.base,
        norm=args.norm,
        use_att=(not args.no_att),
        deep_supervision=deep_supervision,
        aux_heads=aux_heads,
    ).to(device)

    # load checkpoint
    try:
        # Stage on CPU; load_state_dict copies parameters to the model's device.
        load_checkpoint(args.ckpt, model, optimizer=None, map_location="cpu")
    except RuntimeError:
        if args.strict_load:
            raise
        print("[WARN] strict load failed, retry with strict=False via raw state_dict load...")
        ckpt = torch.load(args.ckpt, map_location="cpu")
        sd = ckpt.get("model", ckpt)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("[WARN] strict=False load done.")
        if missing:
            print("[WARN] missing keys (first 20):", missing[:20])
        if unexpected:
            print("[WARN] unexpected keys (first 20):", unexpected[:20])

    print("Loaded:", args.ckpt)

    line_files = resolve_line_files(args.line_npz, args.line_dir, args.lines)
    if len(line_files) == 0:
        raise SystemExit("No input NPZ files found. Use --line-npz or --line-dir + --lines")
    print(f"Found {len(line_files)} line(s). Start inference...")

    for fp in line_files:
        bn = os.path.basename(fp).replace(".npz", "")
        subdir = os.path.join(args.outdir, bn)
        ensure_dir(subdir)

        aug_npz_path = os.path.join(subdir, f"{bn}_aug.npz") if args.save_augmented else None

        x, mask = load_line_arrays(
            fp, args.input_keys,
            compute_missing=bool(args.compute_missing),
            env_log1p=bool(args.env_log1p),
            rms_win=int(args.rms_win),
            dt_ms=float(args.dt_ms),
            ifreq_smooth=int(args.ifreq_smooth),
            ifreq_clip=float(args.ifreq_clip),
            ifreq_gate=bool(args.ifreq_gate),
            ifreq_gate_pct=float(args.ifreq_gate_pct),
            save_augmented_npz=aug_npz_path
        )

        norm_mask = mask
        if norm_mask is None and args.valid_from_raw:
            norm_mask = build_valid_mask_from_raw(
                raw_hw=x[0],
                pct=float(args.raw_valid_pct),
                ignore_val=IGNORE_VAL
            )

        out = sliding_window_infer(
            x, model, device=device,
            patch=args.patch, stride=args.stride,
            norm_mask_hw=norm_mask,
            ignore_val=IGNORE_VAL,
            no_norm=bool(args.no_norm),
            min_valid_norm=int(args.min_valid_norm),
            return_aux=bool(args.save_aux),
            pred_sdf_clip=float(args.pred_sdf_clip),
            amp=bool(args.amp),
        )

        if isinstance(out, dict):
            seg_prob = out["seg_prob"]
            edge_prob = out.get("edge_prob", None)
            sdf_map = out.get("sdf", None)
        else:
            seg_prob = out
            edge_prob = None
            sdf_map = None

        heat_boundary = None
        inside_prob = None
        if sdf_map is not None:
            heat_boundary = sdf_to_heat_boundary(sdf_map, tau=float(args.sdf_tau))
            inside_prob = sdf_to_inside_prob(sdf_map, tau=float(args.sdf_tau))

        if args.vis_mode == "seg":
            show_map = seg_prob
        elif args.vis_mode == "heat_boundary":
            if heat_boundary is None:
                raise RuntimeError("vis-mode=heat_boundary requires sdf output. Use --save-aux.")
            show_map = heat_boundary
        elif args.vis_mode == "sdf_inside":
            if inside_prob is None:
                raise RuntimeError("vis-mode=sdf_inside requires sdf output. Use --save-aux.")
            show_map = inside_prob
        else:
            if heat_boundary is None:
                raise RuntimeError("vis-mode=heat_seg requires sdf output. Use --save-aux.")
            show_map = heat_boundary * seg_prob

        # --- binary + postprocess ---
        pred_bin = (show_map >= float(args.thr)).astype(np.uint8)
        pred_bin_pp = postprocess_binary(
            pred_bin,
            min_area=int(args.post_min_area),
            min_trace_span=int(args.post_min_trace_span),
            min_time_span=int(args.post_min_time_span),
        )

        # Save NPZ
        out_npz = os.path.join(subdir, f"{bn}_pred.npz")
        payload = {
            "seg_prob": seg_prob.astype(np.float32),
            "thr": float(args.thr),
            "input_keys": np.array(args.input_keys, dtype=object),
            "vis_mode": str(args.vis_mode),
            "pred_bin": pred_bin.astype(np.uint8),
            "pred_bin_pp": pred_bin_pp.astype(np.uint8),
            "post_min_area": int(args.post_min_area),
            "post_min_trace_span": int(args.post_min_trace_span),
            "post_min_time_span": int(args.post_min_time_span),
        }
        if args.save_aux and edge_prob is not None:
            payload["edge_prob"] = edge_prob.astype(np.float32)
        if args.save_aux and sdf_map is not None:
            payload["sdf"] = sdf_map.astype(np.float32)
            payload["heat_boundary"] = heat_boundary.astype(np.float32)
            payload["inside_prob"] = inside_prob.astype(np.float32)
            payload["sdf_tau"] = float(args.sdf_tau)

        np.savez_compressed(out_npz, **payload)
        print("Saved:", out_npz)

        # ---- 3 QC PNGs ----
        raw_like = x[0]

        # (1) raw + heatmap(show_map) + contour(pred_bin)
        out_png1 = os.path.join(subdir, f"{bn}_qc1_{args.vis_mode}_thr{args.thr}_raw+heat+bin.png")
        qc_plot(
            raw_like=raw_like,
            show_map=show_map.astype(np.float32),
            mask=mask,
            thr=float(args.thr),
            out_png=out_png1,
            title=f"{bn} | {args.vis_mode} | thr={args.thr} | contour=BIN",
            overlay_alpha=float(args.overlay_alpha),
            contour_mask=pred_bin
        )
        print("QC1 png:", out_png1)

        # (2) raw + heatmap(show_map) + contour(pred_bin_pp)
        out_png2 = os.path.join(subdir, f"{bn}_qc2_{args.vis_mode}_thr{args.thr}_raw+heat+pp.png")
        qc_plot(
            raw_like=raw_like,
            show_map=show_map.astype(np.float32),
            mask=mask,
            thr=float(args.thr),
            out_png=out_png2,
            title=f"{bn} | {args.vis_mode} | thr={args.thr} | PP(area>={args.post_min_area}, x>={args.post_min_trace_span}, y>={args.post_min_time_span})",
            overlay_alpha=float(args.overlay_alpha),
            contour_mask=pred_bin_pp
        )
        print("QC2 png:", out_png2)

        # (3) raw + fill(pred_bin_pp) (no heatmap)
        out_png3 = os.path.join(subdir, f"{bn}_qc3_thr{args.thr}_raw+pp_fill.png")
        qc_plot(
            raw_like=raw_like,
            show_map=pred_bin_pp.astype(np.float32),
            mask=mask,
            thr=0.5,
            out_png=out_png3,
            title=f"{bn} | BIN_PP(fill) | thr={args.thr}",
            overlay_alpha=0.35,
            draw_contour=False
        )
        print("QC3 png:", out_png3)


if __name__ == "__main__":
    main()
