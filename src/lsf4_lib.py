import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

import dr_lib as D
import lsf3_lib as L
import lsf3b_lib as B
import pilot_lib as P

cv2.setNumThreads(1)
RULES4 = ("R3a", "R3b")
F4A_ARMS = B.F3B_ARMS
CFG4 = dict(B.CFG3B, alpha=0.5, tau=0.5, min_comp=20, dilate=3, blur_sigma=15.0, q_low=0.10, q_high=0.90, flag_ratio=1.5, flag_max_rate=0.25,
            ece_bins=15, thr_ref=0.5, boot_a=2000, fund_thr=0.04)
GATE4 = dict(cap=0.80, u_grade=-0.02, u_papila=-0.05, r1_gates=1)
HOSPITAL_GAIN = {
    "A IDRiD": dict(holds="lesion masks (MA, HE, EX, SE), optic disc, DR grade on a few photos", gains="vessels, cup, and the shared encoder trained on four other hospitals"),
    "B DDR lesion subset": dict(holds="lesion masks only", gains="DR grade, optic disc, cup, vessels"),
    "C DDR grade-only": dict(holds="DR grade only", gains="lesion maps (MA, HE, EX, SE), disc, cup, vessels"),
    "D FIVES": dict(holds="vessel masks only", gains="lesion maps, DR grade, disc, cup"),
    "E Chaksu": dict(holds="optic disc and cup masks only", gains="lesion maps, DR grade, vessels"),
}


def compose_bn(local, arm, choice, h_own=None):
    tr = L.trainers(arm)
    members = list(L.ARMS3[arm]["members"])
    out = {}
    for k in next(iter(local.values())):
        part = L.group_of(k)
        t = tr.get(part, []) or members
        pick = None
        if h_own is not None and h_own in local and h_own in t:
            pick = h_own
        elif choice.get(part[0]) in t:
            pick = choice[part[0]]
        if pick is not None:
            out[k] = local[pick][k]
            continue
        vals = [local[c][k] for c in t]
        out[k] = vals[0] if k.endswith("num_batches_tracked") else torch.stack([v.float() for v in vals]).mean(0).to(vals[0].dtype)
    return out


def parts_in_use(arm, channels):
    sep = L.ARMS3[arm]["sep_dec"]
    chs = set(channels or ())
    parts = ["enc"]
    if any((c in L.ANATC) or (c in L.LESC and not sep) for c in chs):
        parts.append("dec")
    if sep and any(c in L.LESC for c in chs):
        parts.append("decl")
    return parts


def kl_sym(mn, vn, mh, vh, eps=1e-5):
    vn, vh = vn.double().clamp(min=eps), vh.double().clamp(min=eps)
    d2 = (mn.double() - mh.double()) ** 2
    return float((0.5 * ((vn + d2) / vh + (vh + d2) / vn - 2.0)).mean())


@torch.no_grad()
def record_bn_inputs(model, roots, rows, device, cfg, channels, grade, part):
    acc, hooks = {}, []
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) and L.group_of(name + ".running_mean") == (part,):
            def hook(mod, inp, out, name=name):
                x = inp[0].detach().double()
                s = acc.setdefault(name, [torch.zeros(x.shape[1], dtype=torch.float64, device=x.device), torch.zeros(x.shape[1], dtype=torch.float64, device=x.device), 0])
                s[0] += x.sum((0, 2, 3))
                s[1] += (x * x).sum((0, 2, 3))
                s[2] += x.shape[0] * x.shape[2] * x.shape[3]
            hooks.append(m.register_forward_hook(hook))
    model.eval()
    dl = torch.utils.data.DataLoader(B.ImgSet(roots, rows, cfg["size"]), batch_size=cfg["adapt_bs"], num_workers=cfg["eval_workers"], shuffle=False)
    try:
        for x in dl:
            with D._autocast(device, cfg["amp"]):
                model(x.to(device), seg_channels=tuple(channels), grade=grade)
    finally:
        for h in hooks:
            h.remove()
    stats = {}
    for name, (s0, s1, n) in acc.items():
        mean = s0 / n
        stats[name] = (mean.float(), (s1 / n - mean ** 2).clamp(min=0).float(), n)
    return stats


def part_distance(stats, local_h):
    if not stats:
        return float("inf")
    d = [kl_sym(mn, vn, local_h[name + ".running_mean"], local_h[name + ".running_var"]) for name, (mn, vn, _) in stats.items()]
    return float(np.mean(d))


def select_choice(arm, st, model, roots, rows, device, cfg, channels, grade, h_own=None):
    tr = L.trainers(arm)
    members = list(L.ARMS3[arm]["members"])
    choice, dists = {}, {}
    for part in parts_in_use(arm, channels):
        t = tr.get((part,), []) or members
        if h_own is not None and h_own in t:
            choice[part] = h_own
            continue
        if len(t) == 1:
            choice[part] = t[0]
            continue
        d = {}
        for g in t:
            model.load_state_dict({**st["shared"], **compose_bn(st["local"], arm, {**choice, part: g}, h_own)})
            d[g] = part_distance(record_bn_inputs(model, roots, rows, device, cfg, channels, grade, part), st["local"][g])
        choice[part] = sorted(d, key=lambda g: (d[g], g))[0]
        dists[part] = d
    return choice, dists


def blend_with_adapted(model, sel, alpha):
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) and name in sel:
            rs, vs = sel[name]
            rn, vn = m.running_mean.clone(), m.running_var.clone()
            mb = alpha * rn + (1 - alpha) * rs
            vb = alpha * (vn + (rn - mb) ** 2) + (1 - alpha) * (vs + (rs - mb) ** 2)
            m.running_mean.copy_(mb)
            m.running_var.copy_(vb)


def build_model(arm, st, choice, rule, roots, rows, device, cfg, channels, grade, h_own=None, model=None):
    model = model if model is not None else L.DRNet3(sep_dec=L.ARMS3[arm]["sep_dec"]).to(device)
    model.load_state_dict({**st["shared"], **compose_bn(st["local"], arm, choice, h_own)})
    if rule == "R3b" and rows is not None:
        sel = {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)}
        B.adapt_bn(model, roots, rows, device, cfg, channels=channels, grade=grade)
        blend_with_adapted(model, sel, cfg["alpha"])
    model.eval()
    return model


def deploy(arm, st, rule, roots, rows, device, cfg, channels, grade, h_own=None):
    model = L.DRNet3(sep_dec=L.ARMS3[arm]["sep_dec"]).to(device)
    if rule == "R1" or rows is None:
        choice, dists = {}, {}
    else:
        choice, dists = select_choice(arm, st, model, roots, rows, device, cfg, channels, grade, h_own)
    return build_model(arm, st, choice, rule, roots, rows, device, cfg, channels, grade, h_own, model), dict(choice=choice, dist=dists)


def evaluate_f4a(arm, st, roots, sets, ads, device, cfg):
    spec = L.ARMS3[arm]
    out = {}
    deps = []
    if arm in ("LSF0", "LSF0D"):
        deps.append(("C", "lesion", ads["adapt_C"], (0, 1, 2, 3), False, "C"))
    if {4, 5} <= set(spec["channels"]):
        deps.append(("PAPILA", "papila", ads["adapt_papila_test"], (4, 5), False, None))
    if spec["grade"]:
        deps.append(("DeepDRiD", "deepdrid", ads["adapt_deepdrid"], (), True, None))
    for key, kind, adapt_rows, chs, grade, h_own in deps:
        model = L.DRNet3(sep_dec=spec["sep_dec"]).to(device)
        choice, dists = select_choice(arm, st, model, roots, adapt_rows, device, cfg, chs, grade, h_own)
        out[f"choice|{key}"] = np.array([f"{p}={h}" for p, h in sorted(choice.items())])
        for p, d in dists.items():
            out[f"dist|{key}|{p}"] = np.array([[ord(h), v] for h, v in sorted(d.items())], dtype=np.float64)
        for rule in RULES4:
            build_model(arm, st, choice, rule, roots, adapt_rows, device, cfg, chs, grade, h_own, model)
            if kind == "lesion":
                r = L.eval_seg(model, roots, ads["lesion_ddr_test"], device, cfg, (0, 1, 2, 3))
                out[f"sd|lesion_ddr_test|C_{rule}"], out[f"sa|lesion_ddr_test|C_{rule}"] = r["dice"], r["ap"]
            elif kind == "papila":
                r = L.eval_seg(model, roots, ads["papila_eval"], device, cfg, (4, 5), mask2=True)
                out[f"sd|papila_eval|{rule}"], out[f"sd2|papila_eval|{rule}"], out[f"sa|papila_eval|{rule}"] = r["dice"], r["dice2"], r["ap"]
            else:
                out[f"g|deepdrid_eval|{rule}"] = D.predict_grade(model, roots["dr"], ads["deepdrid_eval"], device, cfg)
        del model
    return out


def run_f4a(roots, device, f3_dir, out_dir, cfg=CFG4, arms=F4A_ARMS, log=print):
    f3_dir, out = Path(f3_dir), Path(out_dir)
    (out / "eval_f4").mkdir(parents=True, exist_ok=True)
    _, M = L.load_all(roots["dr"], roots["anat"])
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    log(f"adaptation photos: C {len(ads['adapt_C'])}, DeepDRiD {len(ads['adapt_deepdrid'])} (evaluation {len(ads['deepdrid_eval'])}), PAPILA {len(ads['adapt_papila_test'])} (evaluation {len(ads['papila_eval'])})")
    for seed in cfg["seeds"]:
        for arm in arms:
            f = out / "eval_f4" / f"{arm}_s{seed}.npz"
            if f.exists():
                log(f"[{arm} s{seed}] done already")
                continue
            sp = f3_dir / "state" / f"{arm}_s{seed}.pt"
            if not sp.exists():
                raise FileNotFoundError(f"saved F3 state missing: {sp}")
            t0 = time.time()
            res = evaluate_f4a(arm, B.load_state3(sp, arm, device), roots, sets, ads, device, cfg)
            np.savez(f, **res)
            log(f"[{arm} s{seed}] F4a evaluated {len(res)} arrays in {time.time() - t0:.0f}s; choices {[str(res[k]) for k in res if k.startswith('choice|')]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out


def summarize_f4a(f3_dir, out_dir, M, cfg=CFG4, gate=GATE4, log=print):
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    f3 = L.collect_f3(f3_dir, list(L.ARMS3), cfg["seeds"])
    v3 = json.load(open(Path(f3_dir) / "verdict.json"))
    chosen, bdc = v3["chosen_arm"], v3["baselines"]["dc"]
    S = cfg["seeds"]
    r4 = {}
    for arm in F4A_ARMS:
        for s in S:
            f = Path(out_dir) / "eval_f4" / f"{arm}_s{s}.npz"
            if not f.exists():
                raise RuntimeError(f"missing F4a result {f}")
            r4.setdefault(arm, {})[s] = dict(np.load(f))
    yd = ads["deepdrid_eval"]["dr"].to_numpy().astype(np.int64)
    gd, gp = ads["deepdrid_eval"]["group"].to_numpy(), ads["papila_eval"]["group"].to_numpy()
    def lap(a, rule):
        return float(np.nanmean(np.mean([r4[a][s][f"sa|lesion_ddr_test|C_{rule}"][:4] for s in S], 0)))
    def home_lap(a):
        return float(np.nanmean(np.mean([f3[a][s]["sa|lesion_ddr_test|B"][:4] for s in S], 0)))
    def gpred(a, rule):
        return D.grade_from_probs(np.mean([r4[a][s][f"g|deepdrid_eval|{rule}"] for s in S], 0))
    def pap(a, rule, chs=(4, 5)):
        d1 = np.nanmean(np.mean([r4[a][s][f"sd|papila_eval|{rule}"][:, list(chs)] for s in S], 0), 1)
        d2 = np.nanmean(np.mean([r4[a][s][f"sd2|papila_eval|{rule}"][:, list(chs)] for s in S], 0), 1)
        return 0.5 * (d1 + d2)
    out = dict(chosen_arm=chosen, disc_cup_baseline=bdc, variants={})
    for rule in RULES4:
        res = dict(lesion_at_C=lap(chosen, rule), lesion_at_B_home=home_lap(chosen))
        res["lesion_ratio"] = res["lesion_at_C"] / res["lesion_at_B_home"] if res["lesion_at_B_home"] > 0 else 0.0
        res["D3"] = bool(res["lesion_at_C"] >= gate["cap"] * res["lesion_at_B_home"])
        d = D.paired_kappa_diff(yd, gpred(chosen, rule), gpred("K_GR", rule), gd, cfg["boot"])
        pp = L.boot_mean_diff(pap(chosen, rule), pap(bdc, rule), gp, cfg["boot"])
        res["deepdrid"] = dict(diff=d[0], lo=d[1], hi=d[2])
        res["papila"] = dict(diff=pp[0], lo=pp[1], hi=pp[2])
        res["D1"] = bool(d[1] >= gate["u_grade"])
        res["D2"] = bool(pp[1] >= gate["u_papila"])
        res["n_gates"] = int(res["D1"]) + int(res["D2"]) + int(res["D3"])
        res["sum_point_diff"] = float(d[0] + pp[0])
        res["table"] = dict(deepdrid_kappa={a: D.qwk(yd, gpred(a, rule)) for a in ("K_GR", "LSF0", "LSF0D")},
                            papila_dice={a: float(np.nanmean(pap(a, rule))) for a in ("LOC_E", "K_DC", "LSF0", "LSF0D")},
                            papila_disc_cup_LSF0D=dict(disc=float(np.nanmean(pap("LSF0D", rule, (4,)))), cup=float(np.nanmean(pap("LSF0D", rule, (5,))))),
                            lesion_ap_at_C={a: lap(a, rule) for a in ("LSF0", "LSF0D")})
        out["variants"][rule] = res
    sel = {}
    for arm in ("LSF0D", "LSF0", "K_GR", "K_DC"):
        for s in S:
            for k, v in r4[arm][s].items():
                if k.startswith("choice|"):
                    sel.setdefault(f"{arm}|{k[7:]}", Counter()).update([",".join(map(str, v))])
    out["selector_choices"] = {k: dict(c) for k, c in sel.items()}
    f3b = Path(out_dir).parent / "lsf3b_reeval_v1" / "verdict_f3b.json"
    if f3b.exists():
        out["reference_F3b"] = {k: json.load(open(f3b))[k] for k in ("R1", "R2") if k in json.load(open(f3b))}
    ranked = sorted(RULES4, key=lambda r: (-out["variants"][r]["n_gates"], -out["variants"][r]["sum_point_diff"], r))
    best = ranked[0]
    if out["variants"][best]["n_gates"] > gate["r1_gates"]:
        out["frozen_rule"] = best
        v = f"FROZEN RULE = {best}: it passes {out['variants'][best]['n_gates']} of 3 development gates (R1 passes {gate['r1_gates']}); development gates are not claims, the fresh-set test (F5) decides"
    else:
        out["frozen_rule"] = "R1"
        v = "FROZEN RULE = R1: neither selector variant passes strictly more development gates than R1; the unseen-hospital weakness is reported as a limitation"
    out["verdict_F4a"] = v
    log(json.dumps(out, indent=1, default=float))
    log("F4a: " + v)
    return out


@torch.no_grad()
def predict_full(model, roots, rows, device, cfg, channels=(0, 1, 2, 3), grade=True):
    model.eval()
    dl = torch.utils.data.DataLoader(B.ImgSet(roots, rows, cfg["size"]), batch_size=cfg["eval_seg_bs"], num_workers=cfg["eval_workers"], shuffle=False)
    probs, areas = [], []
    for x in dl:
        x = x.to(device)
        with D._autocast(device, cfg["amp"]):
            seg, lg = model(x, seg_channels=tuple(channels), grade=grade)
        if lg is not None:
            probs.append(torch.sigmoid(lg.float()).cpu().numpy())
        if seg is not None and channels:
            fund = x.amax(1, keepdim=True) > cfg["fund_thr"]
            p = torch.sigmoid(seg.float())[:, list(channels)]
            areas.append((((p > cfg["tau"]) & fund).float().sum((2, 3)) / fund.float().sum((2, 3)).clamp(min=1)).cpu().numpy())
    return (np.concatenate(probs) if probs else np.zeros((0, 4)), np.concatenate(areas) if areas else np.zeros((0, len(channels))))


def lesion_components(mask, min_comp):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_comp]
    kept = np.isin(lab, keep) if keep else np.zeros_like(mask, dtype=bool)
    return kept, [int(stats[i, cv2.CC_STAT_AREA]) for i in keep]


def random_control(areas, fundus, rng, shape):
    ctrl = np.zeros(shape, np.uint8)
    ys, xs = np.nonzero(fundus)
    if len(ys) == 0:
        return ctrl.astype(bool)
    for a in areas:
        i = int(rng.integers(0, len(ys)))
        cv2.circle(ctrl, (int(xs[i]), int(ys[i])), max(1, int(round(np.sqrt(a / np.pi)))), 1, -1)
    return ctrl.astype(bool)


def delete_regions(img, mask, fundus, sigma, dilate):
    if dilate > 0:
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)).astype(bool)
    w = ((~mask) & fundus).astype(np.float32)
    num = cv2.GaussianBlur(img * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
    out = img.copy()
    out[mask] = (num / np.maximum(den, 1e-3))[mask]
    return out


@torch.no_grad()
def _ens(models, x, device, cfg, channels, grade):
    ps, gs = [], []
    for m in models:
        with D._autocast(device, cfg["amp"]):
            seg, lg = m(x, seg_channels=tuple(channels), grade=grade)
        if lg is not None:
            gs.append(torch.sigmoid(lg.float()))
        if seg is not None and channels:
            ps.append(torch.sigmoid(seg.float())[:, list(channels)])
    return (torch.stack(ps).mean(0) if ps else None), (torch.stack(gs).mean(0) if gs else None)


@torch.no_grad()
def deletion_test(models, roots, rows, device, cfg):
    ds = B.ImgSet(roots, rows, cfg["size"])
    uid = rows["uid"].tolist()
    res = dict(uid=[], n_comp=[], e_before=[], e_lesion=[], e_random=[])
    for i in range(len(ds)):
        x = ds[i][None].to(device)
        p, g0 = _ens(models, x, device, cfg, (0, 1, 2, 3), True)
        fund = (x[0].amax(0) > cfg["fund_thr"]).cpu().numpy()
        union = (p[0].amax(0) > cfg["tau"]).cpu().numpy() & fund
        kept, areas = lesion_components(union, cfg["min_comp"])
        if not areas:
            continue
        img = x[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
        rng = np.random.default_rng(1000 + i)
        ctrl = random_control(areas, fund, rng, kept.shape)
        e = []
        for mask in (kept, ctrl):
            xi = torch.from_numpy(delete_regions(img, mask, fund, cfg["blur_sigma"], cfg["dilate"]).transpose(2, 0, 1)).unsqueeze(0).to(device)
            e.append(float(_ens(models, xi, device, cfg, (), True)[1].sum()))
        res["uid"].append(uid[i])
        res["n_comp"].append(len(areas))
        res["e_before"].append(float(g0.sum()))
        res["e_lesion"].append(e[0])
        res["e_random"].append(e[1])
    return {k: np.array(v) for k, v in res.items()}


def _deployments(ads, sets):
    lesion = sets["lesion_ddr_test"]
    return [("C", "C", ads["adapt_C"], {"ddr_valid": sets["ddr_valid"], "ddr_test": sets["ddr_test"], "lesion_ddr_test": lesion}),
            ("A", "A", None, {"idrid_test": sets["idrid_test"]}),
            ("U", None, ads["adapt_deepdrid"], {"deepdrid_eval": ads["deepdrid_eval"]})]


def run_f4b(roots, device, f3_dir, out_dir, cfg=CFG4, rule="R3a", chosen="LSF0D", comparator="K_GR", log=print):
    f3_dir, out = Path(f3_dir), Path(out_dir) / "f4b"
    out.mkdir(parents=True, exist_ok=True)
    _, M = L.load_all(roots["dr"], roots["anat"])
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    for key, h_own, rows_u, ev in _deployments(ads, sets):
        done = out / f"pred_{key}.npz"
        if done.exists():
            log(f"[{key}] done already")
            continue
        t0 = time.time()
        arrs = {}
        models_c = []
        for seed in cfg["seeds"]:
            st = B.load_state3(f3_dir / "state" / f"{chosen}_s{seed}.pt", chosen, device)
            m, info = deploy(chosen, st, rule, roots, rows_u, device, cfg, (0, 1, 2, 3), True, h_own)
            arrs[f"choice|{chosen}|s{seed}"] = np.array([f"{p}={h}" for p, h in sorted(info["choice"].items())])
            for name, rows in ev.items():
                p, a = predict_full(m, roots, rows, device, cfg, (0, 1, 2, 3), True)
                arrs[f"{name}|lsf_probs_s{seed}"], arrs[f"{name}|lsf_areas_s{seed}"] = p, a
            if key == "C":
                models_c.append(m)
            else:
                del m
            del st
            st = B.load_state3(f3_dir / "state" / f"{comparator}_s{seed}.pt", comparator, device)
            m2, info2 = deploy(comparator, st, rule, roots, rows_u, device, cfg, (), True, h_own)
            arrs[f"choice|{comparator}|s{seed}"] = np.array([f"{p}={h}" for p, h in sorted(info2["choice"].items())])
            for name, rows in ev.items():
                if name == "lesion_ddr_test":
                    continue
                arrs[f"{name}|kgr_probs_s{seed}"] = predict_full(m2, roots, rows, device, cfg, (), True)[0]
            del m2, st
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if key == "C":
            sub = sets["lesion_ddr_test"]
            sub = sub[sub["dr"] >= 2]
            de = deletion_test(models_c, roots, sub, device, cfg)
            np.savez(out / "deletion.npz", **de)
            log(f"[deletion] {len(de['uid'])} of {len(sub)} photos with at least one predicted lesion component")
            del models_c
        np.savez(done, **arrs)
        log(f"[{key}] F4b predictions saved in {time.time() - t0:.0f}s")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def auroc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    if y.all() or (~y).all():
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2.0) / (y.sum() * (~y).sum()))


def ece(p, y, bins=15):
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            tot += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(tot)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_temperature(p_val, y_val):
    best, bt = None, 1.0
    for t in np.arange(0.5, 3.01, 0.05):
        q = np.clip(1 / (1 + np.exp(-_logit(p_val) / t)), 1e-6, 1 - 1e-6)
        nll = -np.mean(y_val * np.log(q) + (1 - y_val) * np.log(1 - q))
        if best is None or nll < best:
            best, bt = nll, float(t)
    return bt


def apply_temperature(p, t):
    return 1 / (1 + np.exp(-_logit(p) / t))


def quantile_thresholds(area_val, y_val, q_low, q_high):
    hi, lo = area_val[y_val >= 2], area_val[y_val <= 1]
    return (float(np.quantile(hi, q_low)) if len(hi) else float("nan"), float(np.quantile(lo, q_high)) if len(lo) else float("nan"))


def flag_photos(pg, area, a_low, a_high):
    return ((pg >= 2) & (area < a_low)) | ((pg <= 1) & (area > a_high))


def flag_ratio_ci(wrong, flag, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    wrong, flag = np.asarray(wrong, float), np.asarray(flag, bool)
    def ratio(w, f):
        if f.sum() == 0 or (~f).sum() == 0 or w[~f].mean() == 0:
            return float("nan")
        return float(w[f].mean() / w[~f].mean())
    point = ratio(wrong, flag)
    r = []
    for _ in range(n_boot):
        j = rng.integers(0, len(wrong), len(wrong))
        r.append(ratio(wrong[j], flag[j]))
    r = np.array(r)
    ok = r[~np.isnan(r)]
    return point, (float(np.percentile(ok, 2.5)) if len(ok) else float("nan")), (float(np.percentile(ok, 97.5)) if len(ok) else float("nan"))


def per_1000(pred_ref, y_ref, flag=None, wrong=None):
    n = len(y_ref)
    d = dict(referred=1000 * float(pred_ref.mean()), missed=1000 * float((y_ref & ~pred_ref).mean()), false_referrals=1000 * float((~y_ref & pred_ref).mean()),
             sensitivity=float(pred_ref[y_ref].mean()) if y_ref.any() else float("nan"), specificity=float((~pred_ref)[~y_ref].mean()) if (~y_ref).any() else float("nan"), n=n)
    if flag is not None:
        d["flagged"] = 1000 * float(flag.mean())
        d["wrong_caught_of_all_wrong"] = float(flag[wrong].mean()) if wrong.any() else float("nan")
    return d


def boot_ops(pred_ref, y_ref, flag, wrong, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    keys = ("referred", "missed", "false_referrals") + (("flagged",) if flag is not None else ())
    acc = {k: [] for k in keys}
    for _ in range(n_boot):
        j = rng.integers(0, len(y_ref), len(y_ref))
        o = per_1000(pred_ref[j], y_ref[j], None if flag is None else flag[j], None if wrong is None else wrong[j])
        for k in keys:
            acc[k].append(o[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}


def summarize_f4b(out_dir, M, cfg=CFG4, rule="R3a", chosen="LSF0D", comparator="K_GR", log=print):
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    base = Path(out_dir) / "f4b"
    S = cfg["seeds"]
    rows_of = {"ddr_valid": sets["ddr_valid"], "ddr_test": sets["ddr_test"], "idrid_test": sets["idrid_test"], "deepdrid_eval": ads["deepdrid_eval"]}
    pred = {}
    for key in ("C", "A", "U"):
        f = base / f"pred_{key}.npz"
        if not f.exists():
            raise RuntimeError(f"missing F4b result {f}")
        z = dict(np.load(f))
        for name in {k.split("|")[0] for k in z if "|lsf_probs_s" in k}:
            pred[name] = dict(lsf_probs=np.mean([z[f"{name}|lsf_probs_s{s}"] for s in S], 0), lsf_areas=np.mean([z[f"{name}|lsf_areas_s{s}"] for s in S], 0))
            if f"{name}|kgr_probs_s{S[0]}" in z:
                pred[name]["kgr_probs"] = np.mean([z[f"{name}|kgr_probs_s{s}"] for s in S], 0)
    out = dict(rule=rule, arm=chosen, comparator=comparator)
    de = dict(np.load(base / "deletion.npz")) if (base / "deletion.npz").exists() else {}
    g1 = dict(n=int(len(de.get("uid", []))))
    if g1["n"] >= 5:
        dl, dr_ = de["e_before"] - de["e_lesion"], de["e_before"] - de["e_random"]
        groups = rows_of_group(sets["lesion_ddr_test"], de["uid"])
        d, lo, hi = L.boot_mean_diff(dl, dr_, groups, cfg["boot_a"])
        g1.update(drop_lesion=float(dl.mean()), drop_random=float(dr_.mean()), diff=d, lo=lo, hi=hi, passed=bool(lo > 0))
    else:
        g1.update(passed=False, note="too few photos with a predicted lesion component")
    out["A1_G_E1"] = g1
    yv, yt, yu = (rows_of["ddr_valid"]["dr"].to_numpy().astype(int), rows_of["ddr_test"]["dr"].to_numpy().astype(int), rows_of["deepdrid_eval"]["dr"].to_numpy().astype(int))
    tot = lambda n: pred[n]["lsf_areas"].sum(1)
    a_low, a_high = quantile_thresholds(tot("ddr_valid"), yv, cfg["q_low"], cfg["q_high"])
    out["A2_thresholds"] = dict(a_low=a_low, a_high=a_high)
    g2 = {}
    for name, y in (("ddr_test", yt), ("deepdrid_eval", yu)):
        pg = D.grade_from_probs(pred[name]["lsf_probs"])
        fl = flag_photos(pg, tot(name), a_low, a_high)
        wrong = pg != y
        r, lo, hi = flag_ratio_ci(wrong, fl, cfg["boot_a"])
        g2[name] = dict(flag_rate=float(fl.mean()), wrong_flagged=float(wrong[fl].mean()) if fl.any() else float("nan"), wrong_unflagged=float(wrong[~fl].mean()) if (~fl).any() else float("nan"),
                        ratio=r, lo=lo, hi=hi)
    g2["ddr_test"]["passed"] = bool(g2["ddr_test"]["lo"] > 1.0 and g2["ddr_test"]["ratio"] >= cfg["flag_ratio"] and g2["ddr_test"]["flag_rate"] <= cfg["flag_max_rate"])
    out["A2_G_E2"] = g2
    pv = dict(lsf=pred["ddr_valid"]["lsf_probs"][:, 1], kgr=pred["ddr_valid"]["kgr_probs"][:, 1])
    temp = {k: fit_temperature(v, (yv >= 2).astype(float)) for k, v in pv.items()}
    out["A3_temperature"] = temp
    a3, a4 = {}, {}
    for name, y in (("ddr_test", yt), ("idrid_test", rows_of["idrid_test"]["dr"].to_numpy().astype(int)), ("deepdrid_eval", yu)):
        yr = y >= 2
        a3[name], a4[name] = {}, {}
        for arm_key, probs in (("lsf", pred[name]["lsf_probs"]), ("kgr", pred[name]["kgr_probs"])):
            p = probs[:, 1]
            a3[name][arm_key] = dict(auroc=auroc(yr, p), brier=float(np.mean((p - yr) ** 2)), ece=ece(p, yr, cfg["ece_bins"]), ece_after_temperature=ece(apply_temperature(p, temp[arm_key]), yr, cfg["ece_bins"]),
                                     brier_after_temperature=float(np.mean((apply_temperature(p, temp[arm_key]) - yr) ** 2)))
            pr = p >= cfg["thr_ref"]
            flag = wrong = None
            if arm_key == "lsf":
                pg = D.grade_from_probs(probs)
                flag, wrong = flag_photos(pg, tot(name), a_low, a_high), pg != y
            a4[name][arm_key] = per_1000(pr, yr, flag, wrong)
            a4[name][arm_key]["ci"] = boot_ops(pr, yr, flag, wrong, 1000)
    out["A3_calibration"], out["A4_operating_per_1000"] = a3, a4
    out["A5_hospital_gain"] = HOSPITAL_GAIN
    claims = []
    claims.append("ALLOWED: the grade depends on the predicted lesion regions (deleting them lowers the expected grade more than deleting equal-area random regions)" if g1["passed"] else "DROPPED: the grade-depends-on-predicted-lesions claim (gate G_E1 failed)")
    claims.append("ALLOWED: the consistency flag selects photos with more wrong grades" if g2["ddr_test"]["passed"] else "DROPPED: the consistency-flag claim (gate G_E2 failed)")
    out["claims"] = claims
    log(json.dumps(out, indent=1, default=float))
    log("F4b: " + " | ".join(claims))
    return out


def rows_of_group(rows, uids):
    g = rows.set_index("uid")["group"]
    return g.loc[list(uids)].to_numpy()


def smoke_f4(work_dir, device, log=print):
    work = Path(work_dir)
    dr = D.synthetic_cache(work / "fake_dr", n=8)
    an = L.synthetic_anat_cache(work / "fake_anat", n=8)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        cfg = dict(CFG4, size=64, rounds=2, local_steps=2, bs_grade=4, bs_seg=2, workers=0, eval_workers=0, eval_bs=4, eval_seg_bs=2, seeds=(0,), boot=30, boot_a=30, amp=False, bins=256,
                   adapt_c=6, adapt_dd_patients=2, adapt_pa_patients=2, adapt_bs=2, min_comp=2)
        roots = {"dr": dr, "anat": an}
        L.run_f3(roots, device, work / "f3", cfg, log=log)
        _, M = L.load_all(dr, an)
        s = L.summarize_f3(work / "f3", M, cfg, L.GATE3, log=lambda *a: None)
        json.dump(s, open(work / "f3" / "verdict.json", "w"), default=float)
        run_f4a(roots, device, work / "f3", work / "f4", cfg, log=log)
        a = summarize_f4a(work / "f3", work / "f4", M, cfg, GATE4, log=lambda *x: None)
        json.dump(a, open(work / "f4" / "verdict_f4a.json", "w"), default=float)
        run_f4b(roots, device, work / "f3", work / "f4", cfg, rule=a["frozen_rule"], log=log)
        return summarize_f4b(work / "f4", M, cfg, rule=a["frozen_rule"], log=log)
    finally:
        P.R34_WEIGHTS = saved
