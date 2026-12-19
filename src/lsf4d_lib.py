import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import dr_lib as D
import lsf3_lib as L
import lsf3b_lib as B
import lsf4_lib as F
import pilot_lib as P

RULES4D = ("R1", "R4", "R4S")
F4D_ARMS = ("LSF0D", "K_GR", "K_DC", "LOC_E")
S_PREFIXES = ("bn1", "layer1.", "layer2.")
CFG4D = dict(F.CFG4, alpha_s=0.5)
GATE4D = dict(cap=0.80, kappa_margin=-0.02)
HEAD_CHANNELS = {"lesion": (0, 1, 2, 3), "disc_cup": (4, 5), "vessel": (6,)}


def eligible_heads(arm):
    spec = L.ARMS3[arm]
    eff = L.client_channels(arm)
    out = {}
    for name, chs in HEAD_CHANNELS.items():
        used = tuple(c for c in chs if c in spec["channels"])
        if used:
            out[name] = [h for h in spec["members"] if set(used) <= eff[h]]
    if spec["grade"]:
        out["grade"] = list(L.trainers(arm)[("grade",)])
    return out


def restrict_blend(model, sel, alpha, prefixes=S_PREFIXES):
    for name, m in model.named_modules():
        if not isinstance(m, nn.BatchNorm2d) or name not in sel:
            continue
        rs, vs = sel[name]
        if any(name == p or name.startswith(p) for p in prefixes):
            rn, vn = m.running_mean.clone(), m.running_var.clone()
            mb = alpha * rn + (1 - alpha) * rs
            vb = alpha * (vn + (rn - mb) ** 2) + (1 - alpha) * (vs + (rs - mb) ** 2)
            m.running_mean.copy_(mb)
            m.running_var.copy_(vb)
        else:
            m.running_mean.copy_(rs)
            m.running_var.copy_(vs)


def owner_model(arm, st, h, rule, roots, rows_u, device, cfg, channels, grade):
    m = L.DRNet3(sep_dec=L.ARMS3[arm]["sep_dec"]).to(device)
    m.load_state_dict({**st["shared"], **F.compose_bn(st["local"], arm, {}, h_own=h)})
    if rule == "R4S" and rows_u is not None and channels and not grade:
        sel = {n: (mod.running_mean.clone(), mod.running_var.clone()) for n, mod in m.named_modules() if isinstance(mod, nn.BatchNorm2d)}
        B.adapt_bn(m, roots, rows_u, device, cfg, channels=channels, grade=False)
        restrict_blend(m, sel, cfg["alpha_s"])
    m.eval()
    return m


def deploy_models(arm, st, head, rule, roots, rows_u, device, cfg, h_own=None):
    chs = HEAD_CHANNELS.get(head, ())
    grade = head == "grade"
    if rule == "R1":
        return [F.deploy(arm, st, "R1", roots, None, device, cfg, tuple(c for c in chs if c in L.ARMS3[arm]["channels"]), grade, h_own)[0]]
    hosp = eligible_heads(arm)[head]
    if not hosp:
        raise ValueError(f"no eligible hospital for head {head} in arm {arm}")
    return [owner_model(arm, st, h, rule, roots, rows_u, device, cfg, tuple(c for c in chs if c in L.ARMS3[arm]["channels"]), grade) for h in hosp]


@torch.no_grad()
def eval_seg_multi(models, roots, rows, device, cfg, channels, mask2=False):
    for m in models:
        m.eval()
    ds = L.EvalSet7(roots, rows, cfg["size"], mask2)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["eval_seg_bs"], num_workers=cfg["eval_workers"], shuffle=False)
    n = len(ds)
    ch = tuple(sorted(channels))
    dice, dice2 = np.full((n, 7), np.nan), np.full((n, 7), np.nan)
    hist = {c: D.APHist(cfg["bins"], device) for c in ch}
    i0 = 0
    for x, gt, ann, gt2 in dl:
        b = len(x)
        x = x.to(device)
        ps = []
        for m in models:
            with D._autocast(device, cfg["amp"]):
                seg, _ = m(x, seg_channels=ch, grade=False)
            ps.append(torch.sigmoid(seg.float()))
        p = torch.stack(ps).mean(0)
        pb = p > 0.5
        gt, gt2, ann = gt.to(device).bool(), gt2.to(device).bool(), ann.to(device)
        d1, d2 = L.dice_batch(pb, gt), L.dice_batch(pb, gt2)
        for c in ch:
            sel = ann[:, c]
            if bool(sel.any()):
                idx = np.nonzero(sel.cpu().numpy())[0] + i0
                dice[idx, c] = d1[sel, c].cpu().numpy()
                if mask2:
                    dice2[idx, c] = d2[sel, c].cpu().numpy()
                hist[c].add(p[sel, c], gt[sel, c])
        i0 += b
    ap = np.full(7, np.nan)
    for c in ch:
        ap[c] = hist[c].ap()
    return dict(dice=dice, dice2=dice2, ap=ap)


@torch.no_grad()
def predict_grade_multi(models, root, rows, device, cfg):
    for m in models:
        m.eval()
    dl = torch.utils.data.DataLoader(D.EvalSet(root, rows, cfg["size"]), batch_size=cfg["eval_bs"], num_workers=cfg["eval_workers"], shuffle=False)
    out = []
    for x, _, _ in dl:
        x = x.to(device)
        ps = []
        for m in models:
            with D._autocast(device, cfg["amp"]):
                _, lg = m(x, seg=False, grade=True)
            ps.append(torch.sigmoid(lg.float()))
        out.append(torch.stack(ps).mean(0).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4))


def evaluate_f4d(arm, st, roots, sets, ads, device, cfg):
    spec = L.ARMS3[arm]
    out = {}
    elig = eligible_heads(arm)
    for h, hs in elig.items():
        out[f"eligible|{h}"] = np.array(hs)
    for rule in RULES4D:
        if arm == "LSF0D":
            ms = deploy_models(arm, st, "lesion", rule, roots, ads["adapt_C"], device, cfg, h_own="C")
            r = eval_seg_multi(ms, roots, ads["lesion_ddr_test"], device, cfg, (0, 1, 2, 3))
            out[f"sd|lesion_ddr_test|C_{rule}"], out[f"sa|lesion_ddr_test|C_{rule}"] = r["dice"], r["ap"]
            del ms
        if {4, 5} <= set(spec["channels"]):
            ms = deploy_models(arm, st, "disc_cup", rule, roots, ads["adapt_papila_test"], device, cfg, h_own=None)
            r = eval_seg_multi(ms, roots, ads["papila_eval"], device, cfg, (4, 5), mask2=True)
            out[f"sd|papila_eval|{rule}"], out[f"sd2|papila_eval|{rule}"], out[f"sa|papila_eval|{rule}"] = r["dice"], r["dice2"], r["ap"]
            del ms
        if spec["grade"] and rule != "R4S":
            ms = deploy_models(arm, st, "grade", rule, roots, None, device, cfg, h_own=None)
            out[f"g|deepdrid_eval|{rule}"] = predict_grade_multi(ms, roots["dr"], ads["deepdrid_eval"], device, cfg)
            del ms
    return out


def run_f4d(roots, device, f3_dir, out_dir, cfg=CFG4D, arms=F4D_ARMS, log=print):
    f3_dir, out = Path(f3_dir), Path(out_dir)
    (out / "eval_f4d").mkdir(parents=True, exist_ok=True)
    _, M = L.load_all(roots["dr"], roots["anat"])
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    for seed in cfg["seeds"]:
        for arm in arms:
            f = out / "eval_f4d" / f"{arm}_s{seed}.npz"
            if f.exists():
                log(f"[{arm} s{seed}] done already")
                continue
            sp = f3_dir / "state" / f"{arm}_s{seed}.pt"
            if not sp.exists():
                raise FileNotFoundError(f"saved F3 state missing: {sp}")
            t0 = time.time()
            res = evaluate_f4d(arm, B.load_state3(sp, arm, device), roots, sets, ads, device, cfg)
            np.savez(f, **res)
            log(f"[{arm} s{seed}] F4d evaluated {len(res)} arrays in {time.time() - t0:.0f}s")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out


def summarize_f4d(f3_dir, out_dir, M, cfg=CFG4D, gate=GATE4D, log=print):
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    f3 = L.collect_f3(f3_dir, ["LSF0D"], cfg["seeds"])["LSF0D"]
    S = cfg["seeds"]
    r = {}
    for arm in F4D_ARMS:
        for s in S:
            f = Path(out_dir) / "eval_f4d" / f"{arm}_s{s}.npz"
            if not f.exists():
                raise RuntimeError(f"missing F4d result {f}")
            r.setdefault(arm, {})[s] = dict(np.load(f))
    yd = ads["deepdrid_eval"]["dr"].to_numpy().astype(np.int64)
    gd, gp = ads["deepdrid_eval"]["group"].to_numpy(), ads["papila_eval"]["group"].to_numpy()
    def pap_seed(a, rule, s):
        d1 = np.nanmean(r[a][s][f"sd|papila_eval|{rule}"][:, [4, 5]], 1)
        d2 = np.nanmean(r[a][s][f"sd2|papila_eval|{rule}"][:, [4, 5]], 1)
        return 0.5 * (d1 + d2)
    def pap(a, rule):
        return np.mean([pap_seed(a, rule, s) for s in S], 0)
    def gpred(a, rule):
        rr = rule if rule != "R4S" else "R4"
        return D.grade_from_probs(np.mean([r[a][s][f"g|deepdrid_eval|{rr}"] for s in S], 0))
    def lap(a, rule):
        return float(np.nanmean(np.mean([r[a][s][f"sa|lesion_ddr_test|C_{rule}"][:4] for s in S], 0)))
    home = float(np.nanmean(np.mean([f3[s]["sa|lesion_ddr_test|B"][:4] for s in S], 0)))
    out = dict(seeds=list(S), eligibility={a: {h: [str(x) for x in v] for h, v in eligible_heads(a).items()} for a in F4D_ARMS})
    d = L.boot_mean_diff(pap("LSF0D", "R4"), pap("LSF0D", "R1"), gp, cfg["boot"])
    per_seed = {int(s): float(np.mean(pap_seed("LSF0D", "R4", s)) - np.mean(pap_seed("LSF0D", "R1", s))) for s in S}
    out["M0a_papila_disc_cup"] = dict(R4_minus_R1=d[0], lo=d[1], hi=d[2], per_seed=per_seed, R4=float(pap("LSF0D", "R4").mean()), R1=float(pap("LSF0D", "R1").mean()),
                                      passed=bool(d[1] > 0 and all(v > 0 for v in per_seed.values())))
    k = D.paired_kappa_diff(yd, gpred("LSF0D", "R4"), gpred("LSF0D", "R1"), gd, cfg["boot"])
    out["M0b_deepdrid_grade"] = dict(R4_minus_R1=k[0], lo=k[1], hi=k[2], kappa_R4=D.qwk(yd, gpred("LSF0D", "R4")), kappa_R1=D.qwk(yd, gpred("LSF0D", "R1")), passed=bool(k[1] > gate["kappa_margin"]))
    out["M0c_lesion_at_C"] = dict(R4=lap("LSF0D", "R4"), R1=lap("LSF0D", "R1"), R4S=lap("LSF0D", "R4S"), home_B=home, ratio_R4=lap("LSF0D", "R4") / home if home > 0 else 0.0, passed=bool(lap("LSF0D", "R4") >= gate["cap"] * home))
    ds = L.boot_mean_diff(pap("LSF0D", "R4S"), pap("LSF0D", "R4"), gp, cfg["boot"])
    out["R4S_vs_R4"] = dict(papila_diff=ds[0], lo=ds[1], hi=ds[2], lesion_at_C_R4S=lap("LSF0D", "R4S"), lesion_ratio_R4S=lap("LSF0D", "R4S") / home if home > 0 else 0.0)
    out["R4S_vs_R4"]["retained_for_F5"] = bool(ds[1] > 0 and out["R4S_vs_R4"]["lesion_ratio_R4S"] >= gate["cap"])
    info = {}
    for rule in ("R1", "R4"):
        kk = D.paired_kappa_diff(yd, gpred("LSF0D", rule), gpred("K_GR", rule), gd, cfg["boot"])
        pp = L.boot_mean_diff(pap("LSF0D", rule), pap("LOC_E", rule), gp, cfg["boot"])
        info[rule] = dict(deepdrid_LSF0D_minus_KGR=dict(diff=kk[0], lo=kk[1], hi=kk[2]), papila_LSF0D_minus_LOC_E=dict(diff=pp[0], lo=pp[1], hi=pp[2]),
                          deepdrid_kappa={a: D.qwk(yd, gpred(a, rule)) for a in ("K_GR", "LSF0D")}, papila_dice={a: float(pap(a, rule).mean()) for a in ("LOC_E", "K_DC", "LSF0D")})
    out["information_baselines"] = info
    out["information_papila_R4S"] = float(pap("LSF0D", "R4S").mean())
    ok = out["M0a_papila_disc_cup"]["passed"] and out["M0b_deepdrid_grade"]["passed"] and out["M0c_lesion_at_C"]["passed"]
    out["frozen_rule"] = "R4" if ok else "R1"
    out["verdict_F4d"] = ("FROZEN RULE = R4 (head-owner BatchNorm): M0a, M0b and M0c passed on the development sets; this is not a claim, the one-shot MAPLES-DR test (F5) decides" if ok
                          else "FROZEN RULE = R1: R4 failed a development gate (" + ", ".join(k_ for k_, v in (("M0a", out["M0a_papila_disc_cup"]["passed"]), ("M0b", out["M0b_deepdrid_grade"]["passed"]), ("M0c", out["M0c_lesion_at_C"]["passed"])) if not v)
                          + "); R4 is reported as exploratory and R1 stays the primary rule (Fallback A)")
    out["R4S_status"] = "retained for F5 as a secondary arm" if out["R4S_vs_R4"]["retained_for_F5"] else "dropped before F5 (did not beat R4 with an interval above 0)"
    log(json.dumps(out, indent=1, default=float))
    log("F4d: " + out["verdict_F4d"] + " | R4S: " + out["R4S_status"])
    return out


def smoke_f4d(work_dir, device, log=print):
    work = Path(work_dir)
    dr = D.synthetic_cache(work / "fake_dr", n=8)
    an = L.synthetic_anat_cache(work / "fake_anat", n=8)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        cfg = dict(CFG4D, size=64, rounds=2, local_steps=2, bs_grade=4, bs_seg=2, workers=0, eval_workers=0, eval_bs=4, eval_seg_bs=2, seeds=(0,), boot=30, boot_a=30, amp=False, bins=256,
                   adapt_c=6, adapt_dd_patients=2, adapt_pa_patients=2, adapt_bs=2)
        roots = {"dr": dr, "anat": an}
        L.run_f3(roots, device, work / "f3", cfg, arms=F4D_ARMS, log=log)
        _, M = L.load_all(dr, an)
        run_f4d(roots, device, work / "f3", work / "f4d", cfg, log=log)
        return summarize_f4d(work / "f3", work / "f4d", M, cfg, GATE4D, log=lambda *a: None)
    finally:
        P.R34_WEIGHTS = saved
