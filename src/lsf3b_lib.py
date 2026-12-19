import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import dr_lib as D
import pilot_lib as P
import lsf3_lib as L

CFG3B = dict(L.CFG3, adapt_c=64, adapt_dd_patients=16, adapt_pa_patients=32, adapt_bs=8)
GATE3B = dict(cap=0.80, u_grade=-0.02, u_papila=-0.05)
F3B_ARMS = ("LSF0", "LSF0D", "K_GR", "K_DC", "LOC_E")


def deploy_bn_train_aware(local, arm, h):
    tr = L.trainers(arm)
    members = list(L.ARMS3[arm]["members"])
    out = {}
    for k in next(iter(local.values())):
        t = tr.get(L.group_of(k), []) or members
        if h in local and h in t:
            out[k] = local[h][k]
            continue
        vals = [local[c][k] for c in t]
        out[k] = vals[0] if k.endswith("num_batches_tracked") else torch.stack([v.float() for v in vals]).mean(0).to(vals[0].dtype)
    return out


class ImgSet(torch.utils.data.Dataset):
    def __init__(self, roots, rows, size):
        self.roots, self.size = roots, size
        self.root, self.paths = rows["root"].tolist(), rows["path"].tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(D.load_rgb(self.roots[self.root[i]] / self.paths[i], self.size).astype(np.float32).transpose(2, 0, 1) / 255.0)


def adapt_bn(model, roots, rows, device, cfg, channels=(), grade=False):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    saved = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bns]
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    dl = torch.utils.data.DataLoader(ImgSet(roots, rows, cfg["size"]), batch_size=cfg["adapt_bs"], num_workers=cfg["eval_workers"], shuffle=False)
    with torch.no_grad():
        for x in dl:
            with D._autocast(device, cfg["amp"]):
                model(x.to(device), seg_channels=tuple(channels), grade=grade)
    for m, (rm, rv, nb) in zip(bns, saved):
        visited = int(m.num_batches_tracked) > 0
        m.eval()
        m.momentum = 0.1
        if not visited:
            m.running_mean.copy_(rm)
            m.running_var.copy_(rv)
            m.num_batches_tracked.copy_(nb)
    return model


def adapt_sets(sets, cfg):
    rng = np.random.default_rng(0)
    out = {}
    cg = L.client_data3(sets)["C"]["grade"]
    out["adapt_C"] = cg.iloc[np.sort(rng.choice(len(cg), size=min(cfg["adapt_c"], len(cg)), replace=False))]
    for name, n in (("deepdrid", cfg["adapt_dd_patients"]), ("papila_test", cfg["adapt_pa_patients"])):
        rows = sets[name]
        patients = np.array(sorted(rows.group.unique()))
        pick = set(rng.choice(patients, size=min(n, len(patients)), replace=False))
        out[f"adapt_{name}"] = rows[rows.group.isin(pick)]
        out[f"{name.replace('_test', '')}_eval"] = rows[~rows.group.isin(pick)]
    out["lesion_ddr_test"] = sets["lesion_ddr_test"]
    return out


def load_state3(path, arm, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    return dict(shared=ck["shared"], local=ck["local"], members=list(L.ARMS3[arm]["members"]))


def evaluate_f3b(arm, st, roots, sets, ads, device, cfg):
    spec = L.ARMS3[arm]
    model = L.DRNet3(sep_dec=spec["sep_dec"]).to(device)
    members, out = st["members"], {}
    def load(h):
        model.load_state_dict({**st["shared"], **deploy_bn_train_aware(st["local"], arm, h)})
    if arm in ("LSF0", "LSF0D"):
        for rule in ("R1", "R2"):
            load("C")
            if rule == "R2":
                adapt_bn(model, roots, ads["adapt_C"], device, cfg, channels=(0, 1, 2, 3))
            r = L.eval_seg(model, roots, ads["lesion_ddr_test"], device, cfg, (0, 1, 2, 3))
            out[f"sd|lesion_ddr_test|C_{rule}"], out[f"sa|lesion_ddr_test|C_{rule}"] = r["dice"], r["ap"]
    if {4, 5} <= set(spec["channels"]):
        for rule, h in (("R1", "avg"), ("R2", "avg"), ("OWN", "E")):
            if h == "E" and "E" not in members:
                continue
            load(h)
            if rule == "R2":
                adapt_bn(model, roots, ads["adapt_papila_test"], device, cfg, channels=(4, 5))
            r = L.eval_seg(model, roots, ads["papila_eval"], device, cfg, (4, 5), mask2=True)
            out[f"sd|papila_eval|{rule}"], out[f"sd2|papila_eval|{rule}"], out[f"sa|papila_eval|{rule}"] = r["dice"], r["dice2"], r["ap"]
    if spec["grade"]:
        for rule in ("R1", "R2"):
            load("avg")
            if rule == "R2":
                adapt_bn(model, roots, ads["adapt_deepdrid"], device, cfg, channels=(), grade=True)
            out[f"g|deepdrid_eval|{rule}"] = D.predict_grade(model, roots["dr"], ads["deepdrid_eval"], device, cfg)
    return out


def run_f3b(roots, device, f3_dir, out_dir, cfg=CFG3B, arms=F3B_ARMS, log=print):
    f3_dir, out = Path(f3_dir), Path(out_dir)
    (out / "eval_b").mkdir(parents=True, exist_ok=True)
    _, M = L.load_all(roots["dr"], roots["anat"])
    sets = L.split_sets3(M)
    ads = adapt_sets(sets, cfg)
    log(f"adaptation photos: C {len(ads['adapt_C'])}, DeepDRiD {len(ads['adapt_deepdrid'])} (evaluation {len(ads['deepdrid_eval'])}), PAPILA {len(ads['adapt_papila_test'])} (evaluation {len(ads['papila_eval'])})")
    for seed in cfg["seeds"]:
        for arm in arms:
            f = out / "eval_b" / f"{arm}_s{seed}.npz"
            if f.exists():
                log(f"[{arm} s{seed}] done already")
                continue
            sp = f3_dir / "state" / f"{arm}_s{seed}.pt"
            if not sp.exists():
                raise FileNotFoundError(f"saved F3 state missing: {sp}")
            t0 = time.time()
            res = evaluate_f3b(arm, load_state3(sp, arm, device), roots, sets, ads, device, cfg)
            np.savez(f, **res)
            log(f"[{arm} s{seed}] re-evaluated {len(res)} arrays in {time.time() - t0:.0f}s")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out


def summarize_f3b(f3_dir, out_dir, M, cfg=CFG3B, gate=GATE3B, log=print):
    sets = L.split_sets3(M)
    ads = adapt_sets(sets, cfg)
    f3 = L.collect_f3(f3_dir, list(L.ARMS3), cfg["seeds"])
    v3 = json.load(open(Path(f3_dir) / "verdict.json"))
    chosen, bdc = v3["chosen_arm"], v3["baselines"]["dc"]
    rb = {}
    for arm in F3B_ARMS:
        for s in cfg["seeds"]:
            f = Path(out_dir) / "eval_b" / f"{arm}_s{s}.npz"
            if not f.exists():
                raise RuntimeError(f"missing F3b result {f}")
            rb.setdefault(arm, {})[s] = dict(np.load(f))
    yd = ads["deepdrid_eval"]["dr"].to_numpy().astype(np.int64)
    gd, gp = ads["deepdrid_eval"]["group"].to_numpy(), ads["papila_eval"]["group"].to_numpy()
    S = cfg["seeds"]
    def lap(a, rule):
        return float(np.nanmean(np.mean([rb[a][s][f"sa|lesion_ddr_test|C_{rule}"][:4] for s in S], 0)))
    def home_lap(a):
        return float(np.nanmean(np.mean([f3[a][s]["sa|lesion_ddr_test|B"][:4] for s in S], 0)))
    def gpred(a, rule):
        return D.grade_from_probs(np.mean([rb[a][s][f"g|deepdrid_eval|{rule}"] for s in S], 0))
    def pap(a, rule):
        d1 = np.nanmean(np.mean([rb[a][s][f"sd|papila_eval|{rule}"][:, [4, 5]] for s in S], 0), 1)
        d2 = np.nanmean(np.mean([rb[a][s][f"sd2|papila_eval|{rule}"][:, [4, 5]] for s in S], 0), 1)
        return 0.5 * (d1 + d2)
    gb, gc = v3["G2"]["grade_at_B"], v3["G2"]["grade_at_C"]
    grade_ok = bool(gb >= gate["cap"] * gc)
    out = dict(chosen_arm=chosen, disc_cup_baseline=bdc,
               f3_inherited=dict(V=v3["V"]["passed"], G1_n_passed=v3["G1_n_passed"], G3=v3["G3"]["passed"], G2_grade_at_B=gb, G2_grade_at_C=gc, G2_grade_passed=grade_ok))
    for rule in ("R2", "R1"):
        res = dict(lesion_at_C=lap(chosen, rule), lesion_at_B_home=home_lap(chosen))
        res["lesion_ratio"] = res["lesion_at_C"] / res["lesion_at_B_home"] if res["lesion_at_B_home"] > 0 else 0.0
        res["G2b_passed"] = bool(res["lesion_at_C"] >= gate["cap"] * res["lesion_at_B_home"] and grade_ok)
        d = D.paired_kappa_diff(yd, gpred(chosen, rule), gpred("K_GR", rule), gd, cfg["boot"])
        pp = L.boot_mean_diff(pap(chosen, rule), pap(bdc, rule), gp, cfg["boot"])
        res["deepdrid"] = dict(diff=d[0], lo=d[1], hi=d[2], passed=bool(d[1] >= gate["u_grade"]))
        res["papila"] = dict(diff=pp[0], lo=pp[1], hi=pp[2], passed=bool(pp[1] >= gate["u_papila"]))
        res["Ub_passed"] = bool(res["deepdrid"]["passed"] and res["papila"]["passed"])
        res["table"] = dict(deepdrid_kappa={a: D.qwk(yd, gpred(a, rule)) for a in ("K_GR", "LSF0", "LSF0D")},
                            papila_dice={a: float(np.nanmean(pap(a, rule))) for a in ("LOC_E", "K_DC", "LSF0", "LSF0D")},
                            lesion_ap_at_C={a: lap(a, rule) for a in ("LSF0", "LSF0D")})
        out[rule] = res
    out["PAPILA_at_own_E_BN"] = {a: float(np.nanmean(pap(a, "OWN"))) for a in ("LOC_E", "K_DC", "LSF0", "LSF0D")}
    inh, r2 = out["f3_inherited"], out["R2"]
    if not (inh["V"] and inh["G1_n_passed"] == 4 and inh["G3"]):
        v = "F3b cannot upgrade the F3 verdict: V, G1 or G3 of F3 did not pass"
    elif not r2["G2b_passed"]:
        v = "STOP: the model still does not give lesion maps at a hospital without lesion labels, even with the corrected deployment rule (G2b failed)"
    elif r2["Ub_passed"]:
        v = "GO (full claim) after the corrected deployment rule (post-hoc protocol repair of F3)"
    else:
        v = "GO (weaker claim only) after the corrected deployment rule: capable, but the unseen-hospital check (DeepDRiD or PAPILA) failed"
    out["verdict_F3b"] = v
    log(json.dumps(out, indent=1, default=float))
    log("F3b VERDICT (the formal F3 verdict stays STOP): " + v)
    return out


def smoke_f3b(work_dir, device, log=print):
    work = Path(work_dir)
    dr = D.synthetic_cache(work / "fake_dr", n=8)
    an = L.synthetic_anat_cache(work / "fake_anat", n=8)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        cfg = dict(CFG3B, size=64, rounds=2, local_steps=2, bs_grade=4, bs_seg=2, workers=0, eval_workers=0, eval_bs=4, eval_seg_bs=2, seeds=(0,), boot=30, amp=False, bins=256,
                   adapt_c=6, adapt_dd_patients=2, adapt_pa_patients=2, adapt_bs=2)
        roots = {"dr": dr, "anat": an}
        L.run_f3(roots, device, work / "f3", cfg, log=log)
        _, M = L.load_all(dr, an)
        s = L.summarize_f3(work / "f3", M, cfg, L.GATE3, log=lambda *a: None)
        json.dump(s, open(work / "f3" / "verdict.json", "w"), default=float)
        run_f3b(roots, device, work / "f3", work / "f3b", cfg, log=log)
        return summarize_f3b(work / "f3", work / "f3b", M, cfg, GATE3B, log=log)
    finally:
        P.R34_WEIGHTS = saved
