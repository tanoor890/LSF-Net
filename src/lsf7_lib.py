import json
from pathlib import Path

import numpy as np
import pandas as pd

import lsf4_lib as F
import lsf6_lib as H6

CFG7 = dict(Ns=(10, 20, 40, 80), draws=1000, seed=0, lam_grid=(1.0, 4.0, 16.0, 64.0), lam_n=20, lam_draws=200, lam_floor=-0.03, lam_default=64.0, bmax=4.0, boot=10000, ece_bins=15, quota=0.20,
            g1_s=dict(kappa=0.70, auroc=0.85), g1_m=dict(kappa=0.60, auroc=0.85), g3_n=40, g3_gain=0.01, g3_floor=-0.03, g4_ns=(20, 40), g4_floor=-0.03, g5_dk=-0.02, ratio_floor=1.0)
FRESH = {"sustech": dict(cache="sustech_cache", K=5, cap=4, label="SUSTech-SYSU (ICDR)"), "msfresh": dict(cache="messidor_fresh_cache", K=4, cap=3, label="Messidor original photos (original grade)")}


def logit(p):
    return H6._logit(p)


def cummin(p):
    return np.minimum.accumulate(p, axis=1)


def grade(p, cap=4):
    return np.minimum((p > 0.5).sum(1), cap)


def fit_bcts(probs, y, iters=60, ridge=1e-6):
    z = logit(probs)
    n = len(y)
    t = (np.asarray(y)[:, None] > np.arange(4)[None]).astype(float)
    X = np.zeros((4 * n, 5))
    X[:, 0] = z.T.ravel()
    for j in range(4):
        X[j * n:(j + 1) * n, 1 + j] = 1.0
    tt = t.T.ravel()
    w = np.array([1.0, 0, 0, 0, 0])
    for _ in range(iters):
        s = 1.0 / (1.0 + np.exp(-(X @ w)))
        g = X.T @ (tt - s) - ridge * w
        h = -(X.T * (s * (1 - s))) @ X - ridge * np.eye(5)
        step = np.linalg.solve(h, g)
        w_new = w - step
        w_new[0] = np.clip(w_new[0], 0.25, 4.0)
        done = np.abs(w_new - w).max() < 1e-9
        w = w_new
        if done:
            break
    return dict(a=float(w[0]), c=[float(v) for v in w[1:]], T=float(1.0 / w[0]), b=[float(v / w[0]) for v in w[1:]])


def apply_bcts(probs, theta):
    z = logit(probs)
    return cummin(1.0 / (1.0 + np.exp(-(theta["a"] * z + np.asarray(theta["c"])[None]))))


def fit_shrunk(probs, y, lam, nthr=4, bmax=4.0):
    z = logit(probs)
    t = (np.asarray(y)[:, None] > np.arange(4)[None]).astype(float)
    b = np.zeros(4)
    for j in range(nthr):
        b[j] = H6.fit_offset(z[:, j], t[:, j], lam, bmax)
    return b


def apply_shrunk(probs, b):
    return cummin(1.0 / (1.0 + np.exp(-(logit(probs) + np.asarray(b)[None]))))


def class_probs(p):
    n = len(p)
    return np.concatenate([1 - p[:, :1], p[:, :-1] - p[:, 1:], p[:, -1:]], axis=1).reshape(n, 5)


def uncertainty(p):
    return 1.0 - np.clip(class_probs(cummin(p)), 0, 1).max(1)


def flag_quota(s, frac):
    k = int(np.ceil(frac * len(s)))
    f = np.zeros(len(s), bool)
    f[np.argsort(-s, kind="stable")[:k]] = True
    return f


def wrong_ratio(wrong, flag):
    if flag.any() and (~flag).any() and wrong[~flag].mean() > 0:
        return float(wrong[flag].mean() / wrong[~flag].mean())
    return float("nan")


def site_consistency_flag(g, area):
    hi, lo = area[g >= 2], area[g <= 1]
    a_low = np.quantile(hi, 0.10) if len(hi) else -np.inf
    a_high = np.quantile(lo, 0.90) if len(lo) else np.inf
    return F.flag_photos(g, area, a_low, a_high)


def kap(y, g, K):
    return H6.kappa(np.asarray(y), np.asarray(g), K)


def _boot_idx(n, B, seed):
    rng = np.random.default_rng(seed)
    for s in range(0, B, 500):
        yield rng.integers(0, n, size=(min(500, B - s), n))


def boot_kappa(y, g, K, B, seed):
    out = []
    for idx in _boot_idx(len(y), B, seed):
        for r in idx:
            out.append(kap(y[r], g[r], K))
    return np.array(out)


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(median=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    return dict(median=float(np.median(x)), lo=float(np.percentile(x, lo)), hi=float(np.percentile(x, hi)), n=int(len(x)))


def few_label_gains(probs, y, groups, N, lam, draws, seed, K, cap, set_id=0):
    rng = np.random.default_rng([seed, int(N), set_id])
    gains, base = [], []
    for _ in range(draws):
        lab = H6.draw_labelled(groups, N, rng)
        mask = np.ones(len(y), bool)
        mask[np.isin(groups, np.unique(groups[lab]))] = False
        ev = np.nonzero(mask)[0]
        if len(ev) < 20:
            gains.append(np.nan)
            base.append(np.nan)
            continue
        b = fit_shrunk(probs[lab], y[lab], lam, nthr=cap)
        k0 = kap(y[ev], grade(probs[ev], cap), K)
        k1 = kap(y[ev], grade(apply_shrunk(probs[ev], b), cap), K)
        gains.append(k1 - k0)
        base.append(k0)
    return np.array(gains), np.array(base)


def choose_lambda(f6_dir, cfg=CFG7, log=print):
    sets = {n: H6._load(f6_dir, n) for n in ("deepdrid_eval", "maples")}
    table = {}
    for lam in cfg["lam_grid"]:
        meds, lo_dd = [], None
        for sid, (n, o) in enumerate(sets.items()):
            g, _ = few_label_gains(o["probs"], o["y"], o["group"], cfg["lam_n"], lam, cfg["lam_draws"], cfg["seed"], 5, 4, set_id=sid)
            q = ci(g)
            meds.append(q["median"])
            if n == "deepdrid_eval":
                lo_dd = q["lo"]
        table[lam] = dict(mean_median_gain=float(np.mean(meds)), deepdrid_lo=lo_dd, medians=dict(zip(sets, meds)))
    ok = [lam for lam, r in table.items() if r["deepdrid_lo"] >= cfg["lam_floor"]]
    lam = max(ok, key=lambda l: table[l]["mean_median_gain"]) if ok else cfg["lam_default"]
    log(f"lambda table: {json.dumps(table, default=float)} -> lambda = {lam}")
    return float(lam), table


def zero_shot(probs, y, K, cap, B, seed):
    g = grade(probs, cap)
    ref = y >= 2
    kb = boot_kappa(y, g, K, B, seed)
    pr = probs[:, 1] >= 0.5
    return dict(n=int(len(y)), kappa=kap(y, g, K), kappa_ci=[float(np.percentile(kb, 2.5)), float(np.percentile(kb, 97.5))], auroc=F.auroc(ref, probs[:, 1]), sensitivity=float(pr[ref].mean()), specificity=float((~pr)[~ref].mean()),
                ece=F.ece(probs[:, 1], ref.astype(float), 15), accuracy=float((g == y).mean()))


def paired_ece_boot(p_before, p_after, ref, B, seed, bins=15):
    d = []
    for idx in _boot_idx(len(ref), B, seed):
        for r in idx:
            d.append(F.ece(p_before[r], ref[r].astype(float), bins) - F.ece(p_after[r], ref[r].astype(float), bins))
    return np.array(d)


def flag_ratio_boot(s, wrong, frac, B, seed):
    out = []
    n = len(s)
    k = int(np.ceil(frac * n))
    for idx in _boot_idx(n, B, seed):
        for r in idx:
            sb, wb = s[r], wrong[r]
            fl = np.zeros(n, bool)
            fl[np.argsort(-sb, kind="stable")[:k]] = True
            out.append(wrong_ratio(wb, fl))
    return np.array(out)


def evaluate_set(name, o, scot, lam, theta, cfg, set_id, log):
    spec = FRESH[name]
    probs, y, groups = o["probs"], o["y"].astype(np.int64), o["group"]
    K, cap = spec["K"], spec["cap"]
    r = dict(label=spec["label"], zero_shot=zero_shot(probs, y, K, cap, cfg["boot"], cfg["seed"]))
    g = grade(probs, cap)
    s = uncertainty(probs)
    wrong = (g != y)
    rb = flag_ratio_boot(s, wrong, cfg["quota"], cfg["boot"], cfg["seed"])
    fl = flag_quota(s, cfg["quota"])
    r["flag_v2a"] = dict(ratio=wrong_ratio(wrong, fl), ci=[float(np.nanpercentile(rb, 2.5)), float(np.nanpercentile(rb, 97.5))], wrong_rate_flagged=float(wrong[fl].mean()), wrong_rate_unflagged=float(wrong[~fl].mean()))
    fc = site_consistency_flag(g, o["areas"].sum(1))
    r["flag_v2c_descriptive"] = dict(rate=float((fl | fc).mean()), ratio=wrong_ratio(wrong, fl | fc), consistency_only_ratio=wrong_ratio(wrong, fc))
    pb = apply_bcts(probs, theta)
    ref = y >= 2
    db = paired_ece_boot(probs[:, 1], pb[:, 1], ref, cfg["boot"], cfg["seed"], cfg["ece_bins"])
    r["m1"] = dict(ece_before=F.ece(probs[:, 1], ref.astype(float), 15), ece_after=F.ece(pb[:, 1], ref.astype(float), 15), ece_reduction_ci=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                   kappa_before=kap(y, g, K), kappa_after=kap(y, grade(pb, cap), K))
    r["m2"] = {}
    for N in cfg["Ns"]:
        gains, base = few_label_gains(probs, y, groups, N, lam, cfg["draws"], cfg["seed"], K, cap, set_id)
        r["m2"][N] = dict(gain=ci(gains), baseline=ci(base))
    gates = dict(
        G1=dict(passed=bool(r["zero_shot"]["kappa"] >= cfg["g1_s" if name == "sustech" else "g1_m"]["kappa"] and r["zero_shot"]["auroc"] >= cfg["g1_s" if name == "sustech" else "g1_m"]["auroc"]), kappa=r["zero_shot"]["kappa"], auroc=r["zero_shot"]["auroc"]),
        G4=dict(passed=bool(all(r["m2"][n]["gain"]["lo"] >= cfg["g4_floor"] for n in cfg["g4_ns"])), lo={n: r["m2"][n]["gain"]["lo"] for n in cfg["g4_ns"]}, median={n: r["m2"][n]["gain"]["median"] for n in cfg["g4_ns"]}),
        G5=dict(passed=bool(r["m1"]["ece_reduction_ci"][0] > 0 and r["m1"]["kappa_after"] - r["m1"]["kappa_before"] >= cfg["g5_dk"]), ece_reduction_ci=r["m1"]["ece_reduction_ci"], dkappa=r["m1"]["kappa_after"] - r["m1"]["kappa_before"]),
        G6=dict(passed=bool(r["flag_v2a"]["ci"][0] > cfg["ratio_floor"]), ratio=r["flag_v2a"]["ratio"], lo=r["flag_v2a"]["ci"][0]))
    if name == "sustech":
        sco = scot.astype(np.int64)
        under_s, under_i = (g < sco).astype(float), (g < y).astype(float)
        d = []
        for idx in _boot_idx(len(y), cfg["boot"], cfg["seed"]):
            d.append(under_s[idx].mean(1) - under_i[idx].mean(1))
        d = np.concatenate(d)
        r["scottish"] = dict(under_vs_scottish=float(under_s.mean()), under_vs_icdr=float(under_i.mean()), diff=float(under_s.mean() - under_i.mean()), diff_ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                             kappa_vs_scottish=kap(sco, g, 5), kappa_icdr_vs_scottish_labels=kap(sco, y, 5))
        gates["G2"] = dict(passed=bool(r["scottish"]["diff_ci"][0] > 0), diff=r["scottish"]["diff"], lo=r["scottish"]["diff_ci"][0])
        gains, base = few_label_gains(probs, sco, groups, cfg["g3_n"], lam, cfg["draws"], cfg["seed"], 5, 4, set_id + 50)
        q = ci(gains)
        ceiling, k0 = r["scottish"]["kappa_icdr_vs_scottish_labels"], r["scottish"]["kappa_vs_scottish"]
        r["m2_scottish_N40"] = dict(gain=q, baseline=ci(base), fraction_of_gap_closed=float(q["median"] / (ceiling - k0)) if ceiling > k0 else float("nan"))
        gates["G3"] = dict(passed=bool(q["median"] >= cfg["g3_gain"] and q["lo"] >= cfg["g3_floor"]), median=q["median"], lo=q["lo"])
    r["gates"] = gates
    log(f"[{name}] " + " ".join(f"{k}={'PASS' if v['passed'] else 'fail'}" for k, v in gates.items()))
    return r


def exploratory_set(name, o, lam, theta, th_cfg, set_id):
    probs, y, groups = o["probs"], o["y"].astype(np.int64), o["group"]
    g = grade(probs)
    s = uncertainty(probs)
    wrong = g != y
    fl = flag_quota(s, th_cfg["quota"])
    pb = apply_bcts(probs, theta)
    ref = y >= 2
    out = dict(kappa=kap(y, g, 5), flag_v2a_ratio=wrong_ratio(wrong, fl), ece_before=F.ece(probs[:, 1], ref.astype(float), 15), ece_after=F.ece(pb[:, 1], ref.astype(float), 15), kappa_after_bcts=kap(y, grade(pb), 5), m2={})
    for N in th_cfg["Ns"]:
        gains, base = few_label_gains(probs, y, groups, N, lam, th_cfg["lam_draws"], th_cfg["seed"], 5, 4, set_id + 100)
        out["m2"][N] = ci(gains)
    return out


def lock_spec(path, spec):
    path = Path(path)
    spec = json.loads(json.dumps(spec, default=float))
    if path.exists():
        with open(path) as f:
            same = json.load(f) == spec
        if not same:
            raise RuntimeError("the frozen F7 specification differs from the one in f7_lock.json: F7 may not be re-run with different code, settings or data")
        return False
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
    return True


def load_fresh(fresh_dir, cache_roots):
    sets, scot = {}, None
    for name in FRESH:
        o = dict(np.load(Path(fresh_dir) / f"outputs_{name}.npz"))
        sets[name] = o
        if name == "sustech":
            meta = pd.read_csv(Path(cache_roots[name]) / "meta.csv").set_index("uid")
            scot = meta.loc[o["uid"].astype(str), "dr_sco"].to_numpy()
            assert (meta.loc[o["uid"].astype(str), "dr"].to_numpy() == o["y"]).all()
    return sets, scot


def evaluate_f7(fresh_dir, f6_dir, cache_roots, cfg=CFG7, log=print):
    sets, scot = load_fresh(fresh_dir, cache_roots)
    lam, lam_table = choose_lambda(f6_dir, cfg, log)
    ddr = H6._load(f6_dir, "ddr_valid")
    theta = fit_bcts(ddr["probs"], ddr["y"])
    res = dict(lam=lam, lam_table={str(k): v for k, v in lam_table.items()}, bcts_theta=theta, sets={}, exploratory={})
    for i, name in enumerate(FRESH):
        res["sets"][name] = evaluate_set(name, sets[name], scot, lam, theta, cfg, i, log)
    for i, name in enumerate(("deepdrid_eval", "maples")):
        res["exploratory"][name] = exploratory_set(name, H6._load(f6_dir, name), lam, theta, cfg, i)
    gates = {}
    for name in FRESH:
        for gname, v in res["sets"][name]["gates"].items():
            gates[f"{gname}_{name}"] = v
    gates["G6_both"] = dict(passed=bool(all(res["sets"][n]["gates"]["G6"]["passed"] for n in FRESH)))
    res["gates"] = gates
    claims = []
    for name in FRESH:
        sp = res["sets"][name]
        z = sp["zero_shot"]
        claims.append(f"G1 {name}: zero-shot kappa {z['kappa']:.3f}, referable AUROC {z['auroc']:.3f} -> " + ("transfers" if sp["gates"]["G1"]["passed"] else "does NOT meet the transfer gate"))
        claims.append(f"G4 {name}: few labels (N=20/40) are " + ("safe" if sp["gates"]["G4"]["passed"] else "NOT safe") + f" at a matched convention (2.5th pct gains {sp['gates']['G4']['lo']})")
        claims.append(f"G5 {name}: label-free calibration " + ("reduces" if sp["gates"]["G5"]["passed"] else "does not reliably reduce") + f" ECE ({sp['m1']['ece_before']:.3f} -> {sp['m1']['ece_after']:.3f})")
        claims.append(f"G6 {name}: flag v2 ratio {sp['gates']['G6']['ratio']:.2f} (lower bound {sp['gates']['G6']['lo']:.2f}) -> " + ("works" if sp["gates"]["G6"]["passed"] else "not established"))
    s = res["sets"]["sustech"]
    claims.append("G2 sustech: against Scottish labels the system under-grades " + ("more" if s["gates"]["G2"]["passed"] else "NOT clearly more") + f" than against ICDR (diff {s['gates']['G2']['diff']:+.3f})")
    claims.append("G3 sustech (Scottish as the new convention): N=40 recalibration " + ("repairs" if s["gates"]["G3"]["passed"] else "does not clearly repair") + f" the moved cut-point (median gain {s['gates']['G3']['median']:+.4f}, headroom about {s['scottish']['kappa_icdr_vs_scottish_labels'] - s['scottish']['kappa_vs_scottish']:.3f})")
    res["claims"] = claims
    log("F7: " + " | ".join(claims))
    return res


def smoke_f7(work_dir, log=print):
    import shutil
    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    f6, fr = work / "f6", work / "fresh"
    f6.mkdir(parents=True)
    fr.mkdir(parents=True)
    def synth(n, shift, seed):
        rng = np.random.default_rng(seed)
        y = rng.choice(5, n, p=[0.45, 0.1, 0.25, 0.1, 0.1])
        lat = (y[:, None] - np.arange(4)[None] - 0.5) * 2.0 + rng.normal(0, 1.0, (n, 4)) + shift
        p = np.sort(1 / (1 + np.exp(-lat)), axis=1)[:, ::-1].astype(np.float32)
        a = np.zeros((n, 4), np.float32)
        a[:, 0] = np.where(y >= 2, 0.01, 0.0002) * rng.uniform(0.5, 1.5, n)
        return dict(uid=np.array([f"u{seed}_{i}" for i in range(n)]), probs=p, areas=a, vcdr=np.full(n, 0.5, np.float32), plausible=np.ones(n, bool), y=y, group=np.array([f"g{i // 2}" for i in range(n)]))
    for i, (name, n, sh) in enumerate((("ddr_valid", 400, 0.0), ("deepdrid_eval", 300, 0.0), ("maples", 120, 1.5))):
        np.savez(f6 / f"outputs_{name}.npz", **synth(n, sh, i))
    roots = {}
    for i, (name, n) in enumerate((("sustech", 260), ("msfresh", 200))):
        o = synth(n, 0.3, 10 + i)
        if name == "msfresh":
            o["y"] = np.minimum(o["y"], 3)
        np.savez(fr / f"outputs_{name}.npz", **o)
        d = work / FRESH[name]["cache"]
        d.mkdir()
        m = pd.DataFrame(dict(uid=o["uid"], dr=o["y"], dr_sco=np.where(o["y"] == 2, np.random.default_rng(3).choice([2, 3], n), o["y"])))
        m.to_csv(d / "meta.csv", index=False)
        roots[name] = d
    return evaluate_f7(fr, f6, roots, dict(CFG7, draws=20, lam_draws=10, boot=60), log=lambda *a: None)
