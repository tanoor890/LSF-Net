import json
import time
from pathlib import Path

import cv2
import numpy as np

import lsf4_lib as F
import lsf_infer as I

SETS6 = ("ddr_valid", "ddr_test", "idrid_test", "deepdrid_eval", "maples")
CFG6 = dict(Ns=(0, 5, 10, 20, 50, 100), draws=200, seed=0, lam=1.0, bmax=4.0, ece_bins=15, q_low=0.10, q_high=0.90, min_class=3, ref_draws=20,
            l1_gain=0.02, l2_floor=-0.02, l3_ratio=1.5, l1_n=20, l3_n=50)


def predict_set(system, root, rows, log=print, every=500):
    n = len(rows)
    probs, areas = np.zeros((n, 4), np.float32), np.zeros((n, 4), np.float32)
    vcdr, plaus = np.full(n, np.nan, np.float32), np.zeros(n, bool)
    t0 = time.time()
    for i, p in enumerate(rows["path"]):
        img = cv2.imread(str(Path(root) / p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(str(Path(root) / p))
        r = system.predict(img)
        probs[i] = r["grade_probs"]
        areas[i] = [r["lesion_area_fraction"][k] for k in I.LESION_NAMES]
        vcdr[i] = np.nan if r["vcdr"] is None else r["vcdr"]
        plaus[i] = r["plausibility"]["ok"]
        if (i + 1) % every == 0:
            log(f"  {i + 1}/{n} photos, eta {(n - i - 1) * (time.time() - t0) / (i + 1) / 60:.1f} min")
    return dict(uid=rows["uid"].to_numpy().astype(str), probs=probs, areas=areas, vcdr=vcdr, plausible=plaus, y=rows["dr"].to_numpy().astype(np.int64), group=rows["group"].to_numpy().astype(str))


def run_outputs(system, sets, out_dir, log=print):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (root, rows) in sets.items():
        f = out / f"outputs_{name}.npz"
        if f.exists():
            log(f"[{name}] done already")
            continue
        t0 = time.time()
        log(f"[{name}] {len(rows)} photos")
        np.savez(f, **predict_set(system, root, rows, log))
        log(f"[{name}] saved in {(time.time() - t0) / 60:.1f} min")
    return out


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_offset(z, t, lam=1.0, bmax=4.0, iters=50):
    b = 0.0
    for _ in range(iters):
        s = 1.0 / (1.0 + np.exp(-(z + b)))
        g = float((t - s).sum() - lam * b)
        h = float(-(s * (1 - s)).sum() - lam)
        step = g / h
        b = float(np.clip(b - step, -bmax, bmax))
        if abs(step) < 1e-9:
            break
    return b


def fit_recalibration(probs, y, method, lam=1.0, bmax=4.0):
    z = _logit(probs)
    t = (np.asarray(y)[:, None] > np.arange(4)[None]).astype(float)
    if method == "G1":
        return fit_offset(z.ravel(), t.ravel(), lam, bmax)
    return np.array([fit_offset(z[:, j], t[:, j], lam, bmax) for j in range(4)])


def recalibrate(probs, b):
    return 1.0 / (1.0 + np.exp(-(_logit(probs) + b)))


def kappa(y, p, K=5):
    O = np.zeros((K, K))
    np.add.at(O, (np.asarray(y), np.asarray(p)), 1)
    n = O.sum()
    i, j = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
    W = (i - j) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(n, 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def grade_metrics(y, probs):
    pg = (probs > 0.5).sum(1)
    yr, pr = y >= 2, probs[:, 1] >= 0.5
    return dict(kappa=kappa(y, pg), acc=float((pg == y).mean()), sens=float(pr[yr].mean()) if yr.any() else float("nan"), spec=float((~pr)[~yr].mean()) if (~yr).any() else float("nan"),
                ece=F.ece(probs[:, 1], yr.astype(float), 15), brier=float(np.mean((probs[:, 1] - yr) ** 2)))


def fit_flag(area, y, th0, cfg):
    hi, lo = area[y >= 2], area[y <= 1]
    a_low = float(np.quantile(hi, cfg["q_low"])) if len(hi) >= cfg["min_class"] else th0[0]
    a_high = float(np.quantile(lo, cfg["q_high"])) if len(lo) >= cfg["min_class"] else th0[1]
    return a_low, a_high


def flag_stats(probs, y, area, th):
    pg = (probs > 0.5).sum(1)
    fl = F.flag_photos(pg, area, th[0], th[1])
    wrong = pg != y
    ok = fl.any() and (~fl).any() and wrong[~fl].mean() > 0
    return dict(rate=float(fl.mean()), ratio=float(wrong[fl].mean() / wrong[~fl].mean()) if ok else float("nan"))


def draw_labelled(groups, n, rng):
    ug = np.unique(groups)
    by = {g: np.nonzero(groups == g)[0] for g in ug}
    chosen, count = [], 0
    for k in rng.permutation(len(ug)):
        chosen.append(by[ug[k]])
        count += len(by[ug[k]])
        if count >= n:
            break
    return np.concatenate(chosen)


def _one_draw(probs, areas, y, groups, lab, th0, method, cfg):
    mask = np.ones(len(y), bool)
    mask[np.isin(groups, np.unique(groups[lab]))] = False
    ev = np.nonzero(mask)[0]
    if len(ev) < 5:
        nm = dict(kappa=float("nan"), acc=float("nan"), sens=float("nan"), spec=float("nan"), ece=float("nan"), brier=float("nan"))
        nf = dict(rate=float("nan"), ratio=float("nan"))
        return nm, nm, nf, nf, len(lab)
    b = fit_recalibration(probs[lab], y[lab], method, cfg["lam"], cfg["bmax"])
    th = fit_flag(areas[lab].sum(1), y[lab], th0, cfg)
    m0, m1 = grade_metrics(y[ev], probs[ev]), grade_metrics(y[ev], recalibrate(probs[ev], b))
    f0 = flag_stats(probs[ev], y[ev], areas[ev].sum(1), th0)
    f1 = flag_stats(recalibrate(probs[ev], b), y[ev], areas[ev].sum(1), th)
    return m0, m1, f0, f1, len(lab)


def few_label_curve(probs, areas, y, groups, th0, cfg=CFG6, method="G1"):
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    for n in cfg["Ns"]:
        rows = []
        for d in range(1 if n == 0 else cfg["draws"]):
            if n == 0:
                m = grade_metrics(y, probs)
                f = flag_stats(probs, y, areas.sum(1), th0)
                rows.append((m, m, f, f, 0))
            else:
                rows.append(_one_draw(probs, areas, y, groups, draw_labelled(groups, n, rng), th0, method, cfg))
        out[n] = rows
    return out


def _q(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(median=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    return dict(median=float(np.median(x)), lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5)), n=int(len(x)))


def curve_table(curve):
    tab = {}
    for n, rows in curve.items():
        g = lambda k: [r[1][k] - r[0][k] for r in rows]
        tab[n] = dict(kappa=_q([r[1]["kappa"] for r in rows]), kappa_gain=_q(g("kappa")), acc_gain=_q(g("acc")), sens=_q([r[1]["sens"] for r in rows]), spec=_q([r[1]["spec"] for r in rows]),
                      ece=_q([r[1]["ece"] for r in rows]), ece_gain=_q(g("ece")), flag_ratio=_q([r[3]["ratio"] for r in rows]), flag_rate=_q([r[3]["rate"] for r in rows]), n_labelled=_q([r[4] for r in rows]))
    return tab


def _load(out_dir, name):
    return dict(np.load(Path(out_dir) / f"outputs_{name}.npz"))


def summarize_f6(out_dir, cfg=CFG6, log=print):
    ddr_valid = _load(out_dir, "ddr_valid")
    th0 = F.quantile_thresholds(ddr_valid["areas"].sum(1), ddr_valid["y"], cfg["q_low"], cfg["q_high"])
    res = dict(flag_thresholds_R4=dict(a_low=th0[0], a_high=th0[1]), sets={}, operating={})
    for name in SETS6:
        o = _load(out_dir, name)
        yr, pr = o["y"] >= 2, o["probs"][:, 1] >= 0.5
        op = dict(kappa=kappa(o["y"], (o["probs"] > 0.5).sum(1)), auroc=F.auroc(yr, o["probs"][:, 1]), ece=F.ece(o["probs"][:, 1], yr.astype(float), cfg["ece_bins"]), flag=flag_stats(o["probs"], o["y"], o["areas"].sum(1), th0))
        op.update(F.per_1000(pr, yr))
        res["operating"][name] = op
    claims = []
    gates = {}
    for name, label in (("deepdrid_eval", "development"), ("maples", "exploratory second use")):
        o = _load(out_dir, name)
        tabs = {m: curve_table(few_label_curve(o["probs"], o["areas"], o["y"], o["group"], th0, cfg, m)) for m in ("G1", "G2")}
        ref = few_label_curve(o["probs"], o["areas"], o["y"], o["group"], th0, dict(cfg, Ns=(len(o["y"]) // 2,), draws=cfg["ref_draws"]), "G1")
        res["sets"][name] = dict(label=label, G1=tabs["G1"], G2=tabs["G2"], reference_half=curve_table(ref))
        g1 = tabs["G1"]
        gain = g1[cfg["l1_n"]]["kappa_gain"]
        gates[f"L1_{name}"] = dict(median=gain["median"], lo=gain["lo"], passed=bool(gain["median"] >= cfg["l1_gain"] and gain["lo"] > 0))
        ratio = g1[cfg["l3_n"]]["flag_ratio"]
        gates[f"L3_{name}"] = dict(median=ratio["median"], lo=ratio["lo"], passed=bool(ratio["median"] >= cfg["l3_ratio"] and ratio["lo"] > 1.0))
        g100 = g1[100]["kappa_gain"]["median"]
        res["sets"][name]["smallest_N_reaching_90pct_of_gain_at_100"] = next((n for n in cfg["Ns"] if n > 0 and g100 > 0 and g1[n]["kappa_gain"]["median"] >= 0.9 * g100), None)
    dd = res["sets"]["deepdrid_eval"]["G1"][cfg["l1_n"]]["kappa_gain"]
    gates["L2_deepdrid_eval"] = dict(median=dd["median"], passed=bool(dd["median"] >= cfg["l2_floor"]))
    for name, tag in (("deepdrid_eval", "development"), ("maples", "exploratory")):
        claims.append(f"L1 {tag}: few labelled photos " + ("improve" if gates[f"L1_{name}"]["passed"] else "do not clearly improve") + f" the grade (N=20 median kappa gain {gates[f'L1_{name}']['median']:+.3f})")
    claims.append("L2: recalibration " + ("does not harm" if gates["L2_deepdrid_eval"]["passed"] else "HARMS") + " a well-aligned hospital (DeepDRiD, N=20)")
    for name, tag in (("deepdrid_eval", "development"), ("maples", "exploratory")):
        claims.append(f"L3 {tag}: the review flag " + ("can be set per hospital with 50 labels" if gates[f"L3_{name}"]["passed"] else "could not be repaired with up to 50 labels") + f" (median ratio {gates[f'L3_{name}']['median']:.2f})")
    res["gates"], res["claims"] = gates, claims
    log(json.dumps(res, indent=1, default=float))
    log("F6: " + " | ".join(claims))
    return res


def smoke_f6(work_dir, device="cpu", log=print):
    import shutil
    import tempfile
    import dr_lib as D
    import lsf3_lib as L
    import pilot_lib as P
    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        import torch
        dr = D.synthetic_cache(work / "dr", n=8)
        an = L.synthetic_anat_cache(work / "an", n=4)
        roots, M = L.load_all(dr, an)
        sets = L.split_sets3(M)
        paths = {}
        for s in (0, 1):
            torch.manual_seed(s)
            proto = L.DRNet3(sep_dec=True)
            keys = P.bn_key_set(proto)
            sd = proto.state_dict()
            torch.save(dict(shared={k: v.clone() for k, v in sd.items() if k not in keys}, local={h: {k: sd[k].clone() for k in keys} for h in "ABCDE"}, round=1), work / f"s{s}.pt")
            paths[s] = work / f"s{s}.pt"
        I.make_bundle(paths, dict(frozen_rule="R4", size=64), work / "b.pt")
        system = I.LSFSystem(work / "b.pt", device)
        pool = {name: (roots["dr"], sets[key].head(24)) for name, key in (("ddr_valid", "ddr_valid"), ("ddr_test", "ddr_test"), ("idrid_test", "idrid_test"), ("deepdrid_eval", "deepdrid"), ("maples", "deepdrid"))}
        run_outputs(system, pool, work / "out", log=log)
        return summarize_f6(work / "out", dict(CFG6, Ns=(0, 5, 20, 50, 100), draws=5, ref_draws=3), log=lambda *a: None)
    finally:
        P.R34_WEIGHTS = saved
