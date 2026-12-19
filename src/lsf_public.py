import glob
import io
import zipfile
from pathlib import Path

import numpy as np
import torch

import dr_lib as D
import lsf3_lib as L
import lsf8_lib as H
import lsf_infer as I
from paths import DATA, IMAGENET_R34

SEEDS = (42, 123, 2026, 7, 2027)
ARM = "LSF0D"
REF_ZIP = "lsf_ablation_v1_results_*.zip"
BUNDLE_SHA = "320fdbff22b0bbe997dd91b47ee06b8db134d47d21a1a62d182058e15b8a3063"
TOL2 = dict(gpu=dict(mean=0.002, agree=0.99), cpu=dict(mean=0.01, agree=0.95))
TOL3_FLOOR = 0.005
TASKS = ("kappa_C", "lesion_dice_B", "disc_cup_dice_E", "vessel_dice_D")


def resolve_paths(project, overrides=None):
    P_ = Path(project)
    p = dict(dr_cache=DATA / "dr_cache", anat_cache=DATA / "anat_cache", model=P_ / "outputs" / "final_model" / "lsf_final_v1.pt",
             results=P_ / "reference", weights=IMAGENET_R34, work=P_ / "outputs" / "reproduce")
    p.update({k: Path(v) for k, v in (overrides or {}).items() if k in p})
    return p


def reference_outputs(results_dir):
    zs = sorted(glob.glob(str(Path(results_dir) / REF_ZIP)))
    if not zs:
        raise FileNotFoundError(f"no {REF_ZIP} in {results_dir}")
    z = zipfile.ZipFile(zs[-1])
    out = {}
    for s in SEEDS:
        r = dict(np.load(io.BytesIO(z.read(f"lsf_ablation_v1/eval/{ARM}_s{s}.npz"))))
        r.pop("train_seconds", None)
        out[s] = r
    return out


def states_from_bundle(bundle_path, check_sha=True):
    if check_sha and I._sha(bundle_path) != BUNDLE_SHA:
        raise ValueError("the model file is not the released one (sha256 differs)")
    ck = torch.load(bundle_path, map_location="cpu", weights_only=True)
    members = list(L.ARMS3[ARM]["members"])
    return {int(s): dict(shared=st["shared"], local=st["local"], members=members) for s, st in ck["states"].items()}


def subset(sets, ads, n):
    if n is None:
        return sets, ads
    return {k: v.head(n).reset_index(drop=True) for k, v in sets.items()}, {k: v.head(n).reset_index(drop=True) for k, v in ads.items()}


def compare_outputs(new, ref, mode, n=None):
    mode = "gpu" if mode == "cuda" else mode
    tol = TOL2[mode]
    rows, ok = [], True
    for k in sorted(new):
        a = np.asarray(new[k], float)
        b = np.asarray(ref[k], float)
        if k.startswith("sa|"):
            if n is not None:
                continue
            d = float(np.nanmax(np.abs(a - b)))
            rows.append(dict(array=k, diff=d, agree=None, ok=bool(d <= tol["mean"])))
        else:
            b = b[: len(a)]
            d = float(abs(np.nanmean(a) - np.nanmean(b)))
            agree = float(np.mean(D.grade_from_probs(a) == D.grade_from_probs(b))) if k.startswith("g|") else None
            rows.append(dict(array=k, diff=d, agree=agree, ok=bool(d <= tol["mean"] and (agree is None or agree >= tol["agree"]))))
        ok &= rows[-1]["ok"]
    return dict(mode=mode, n_per_set=n, rows=rows, passed=bool(ok))


def level2(bundle_path, roots, sets, ads, device, cfg, work, n=None, seeds=SEEDS, log=print):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    tag = "all" if n is None else f"first{n}"
    todo = [s for s in seeds if not (work / f"level2_{tag}_s{s}.npz").exists()]
    if todo:
        states = states_from_bundle(bundle_path)
        s2, a2 = subset(sets, ads, n)
        for s in todo:
            np.savez(work / f"level2_{tag}_s{s}.npz", **H.evaluate_f8(states[s], roots, s2, a2, device, cfg))
            log(f"[level 2] seed {s} evaluated")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return {s: dict(np.load(work / f"level2_{tag}_s{s}.npz")) for s in seeds}


def task_values4(res, sets, ads):
    v = H.task_values(res, sets, ads)
    y = sets["ddr_test"]["dr"].to_numpy().astype(np.int64)
    return dict(kappa_C=float(D.qwk(y, v["grade_C"])), lesion_dice_B=float(np.nanmean(v["lesion_B"])), disc_cup_dice_E=float(np.nanmean(v["dc_E"])), vessel_dice_D=float(np.nanmean(v["ves_D"])))


def level3_tolerances(refs, sets, ads):
    vals = {t: np.array([task_values4(refs[s], sets, ads)[t] for s in SEEDS]) for t in TASKS}
    return {t: float(max(2 * v.std(ddof=1), TOL3_FLOOR)) for t, v in vals.items()}, {t: v.tolist() for t, v in vals.items()}


def level3(roots, sets, ads, device, cfg, work, seed=42, log=print):
    work = Path(work)
    (work / "state").mkdir(parents=True, exist_ok=True)
    f = work / f"level3_s{seed}.npz"
    if not f.exists():
        st = L.fed_train3(ARM, roots, sets, seed, device, cfg, work / "state" / f"{ARM}_s{seed}.pt", log=log)
        np.savez(f, **H.evaluate_f8(st, roots, sets, ads, device, cfg))
        del st
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return dict(np.load(f))


def compare_level3(new, refs, sets, ads, seed=42):
    tol, per_seed = level3_tolerances(refs, sets, ads)
    a, b = task_values4(new, sets, ads), task_values4(refs[seed], sets, ads)
    rows = [dict(task=t, retrained=a[t], released=b[t], diff=a[t] - b[t], tolerance=tol[t], ok=bool(abs(a[t] - b[t]) <= tol[t])) for t in TASKS]
    return dict(seed=seed, rows=rows, released_seed_values=per_seed, passed=bool(all(r["ok"] for r in rows)))


def smoke_public(work_dir, device="cpu"):
    import shutil
    import pilot_lib as P
    import lsf3b_lib as B
    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    dev = torch.device(device)
    dr = D.synthetic_cache(work / "fake_dr", n=8)
    an = L.synthetic_anat_cache(work / "fake_anat", n=8)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        cfg = dict(H.CFG8, size=64, rounds=2, local_steps=2, bs_grade=4, bs_seg=2, workers=0, eval_workers=0, eval_bs=4, eval_seg_bs=2, seeds=(0,), amp=False, bins=256,
                   adapt_c=6, adapt_dd_patients=2, adapt_pa_patients=2, adapt_bs=2)
        roots = {"dr": dr, "anat": an}
        _, M = L.load_all(dr, an)
        sets = L.split_sets3(M)
        ads = B.adapt_sets(sets, cfg)
        r3 = level3(roots, sets, ads, dev, cfg, work / "l3", seed=0, log=lambda *a: None)
        st = B.load_state3(work / "l3" / "state" / f"{ARM}_s0.pt", ARM, dev)
        r2 = H.evaluate_f8(st, roots, *subset(sets, ads, 3), dev, cfg)
        c2 = compare_outputs(r2, r3, "cpu", 3)
        return dict(level2_passed=c2["passed"], n_arrays=len(c2["rows"]), level3_keys=len(r3))
    finally:
        P.R34_WEIGHTS = saved
