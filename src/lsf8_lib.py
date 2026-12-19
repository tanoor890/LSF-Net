import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import dr_lib as D
import lsf3_lib as L
import lsf3b_lib as B
import lsf4d_lib as G
import pilot_lib as P

REF = "LSF0D"
MODE = {"LSF0D": "head", "LSF0D_RE": "head", "AGG_ALL": "all", "ENC_ONLY": "private"}
NEW_ARMS = ("AGG_ALL", "ENC_ONLY")
SEEDS8 = (42, 123, 2026, 7, 2027)
CFG8 = dict(G.CFG4D, seeds=SEEDS8, boot=2000, margin=-0.02, equiv=0.02, g0_kappa=0.02, g0_dice=0.01, integrity_seed=42)
TASKS8 = ("grade_kappa_C", "lesion_dice_B", "disc_cup_dice_E", "vessel_dice_D")
HOME_GRADE8 = (("ddr_valid", "C"), ("ddr_test", "C"), ("idrid_test", "A"))
HOME_SEG8 = (("lesion_valid", "B"), ("lesion_ddr_test", "B"), ("lesion_idrid_test", "A"), ("fives_valid", "D"), ("fives_test", "D"), ("chaksu_valid", "E"), ("chaksu_test", "E"))


def trainers8(mode):
    base = L.trainers(REF)
    members = list(L.ARMS3[REF]["members"])
    if mode == "head":
        return base
    if mode == "all":
        return {g: members for g in base}
    return {("enc",): members}


def fed_train8(arm, roots, sets, seed, device, cfg, state_path, log=print):
    mode = MODE[arm]
    spec = L.ARMS3[REF]
    members = list(spec["members"])
    eff = L.client_channels(REF)
    tr = trainers8(mode)
    chan_mask = L.mask_bits(spec["channels"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = L.make_model3(REF, device)
    bn_keys = P.bn_key_set(model)
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    nonbn = {k: v for k, v in init.items() if k not in bn_keys}
    if mode == "private":
        shared = {k: v for k, v in nonbn.items() if L.group_of(k) == ("enc",)}
        local_keys = list(bn_keys) + [k for k in nonbn if k not in shared]
    else:
        shared = nonbn
        local_keys = list(bn_keys)
    local = {h: {k: init[k].clone() for k in local_keys} for h in members}
    start = 1
    state_path = Path(state_path)
    if state_path.exists():
        ck = torch.load(state_path, map_location=device, weights_only=True)
        shared, local, start = ck["shared"], ck["local"], ck["round"] + 1
        log(f"[{arm} s{seed}] RESUMING after round {ck['round']}")
    R, E, size = cfg["rounds"], cfg["local_steps"], cfg["size"]
    cd = L.client_data3(sets)
    tg = {h: bool(L.HOSP3[h]["grade"] and spec["grade"]) for h in members}
    ts = {h: bool(eff[h]) for h in members}
    w = torch.tensor(cfg["chan_w"], dtype=torch.float32)
    loaders = {}
    for i, h in enumerate(members):
        if tg[h]:
            rows = cd[h]["grade"]
            loaders[(h, "g")] = D.infinite_loader(L.TrainSet7(roots, rows, "grade", size), cfg["bs_grade"], D.grade_weights(rows["dr"].to_numpy().astype(np.int64)), cfg["workers"], seed * 10 + i, R * E)
        if ts[h]:
            rows = cd[h]["seg"]
            loaders[(h, "s")] = D.infinite_loader(L.TrainSet7(roots, rows, "seg", size, chan_mask), cfg["bs_seg"], np.ones(len(rows)), cfg["workers"], seed * 10 + i + 5, R * E)
    t0 = time.time()
    for r in range(start, R + 1):
        lr_r = cfg["lr"] * 0.5 * (1 + math.cos(math.pi * (r - 1) / R))
        sds, losses = {}, []
        for h in members:
            model.load_state_dict({**shared, **local[h]})
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=lr_r, weight_decay=cfg["wd"])
            chs = tuple(sorted(eff[h]))
            for step in range(E):
                for g_ in opt.param_groups:
                    g_["lr"] = lr_r * min(1.0, (step + 1) / 10)
                xs, bg = [], 0
                if tg[h]:
                    xg, yg = next(loaders[(h, "g")])
                    xs.append(xg)
                    bg = len(xg)
                    yg = yg.to(device)
                if ts[h]:
                    xl, gl, al = next(loaders[(h, "s")])
                    xs.append(xl)
                    gl, al = gl.to(device), al.to(device)
                x = torch.cat(xs).to(device, non_blocking=True)
                with D._autocast(device, cfg["amp"]):
                    seg_lg, gr_lg = model(x, seg_channels=chs if ts[h] else (), grade=tg[h])
                loss = x.sum() * 0.0
                if tg[h]:
                    loss = loss + D.ordinal_bce(gr_lg[:bg], yg)
                if ts[h]:
                    loss = loss + L.seg_loss7(seg_lg[bg:], gl, al, w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                losses.append(float(loss.detach()))
            sds[h] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            local[h] = {k: sds[h][k] for k in local_keys}
        shared = L.aggregate3(shared, sds, tr)
        del sds
        el = time.time() - t0
        done = r - start + 1
        log(f"[{arm} s{seed}] round {r}/{R} mean loss {np.mean(losses):.4f}, {el / done:.0f} s/round, eta {(R - r) * el / done / 60:.1f} min")
        if r % 2 == 0 or r == R:
            tmp = state_path.with_suffix(".tmp")
            torch.save(dict(shared=shared, local=local, round=r), tmp)
            tmp.replace(state_path)
    del loaders
    return dict(shared=shared, local=local, members=members, seconds=float(time.time() - t0), rounds_run=R - start + 1)


def load_state8(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    return dict(shared=ck["shared"], local=ck["local"], members=list(L.ARMS3[REF]["members"]))


def _owner(st, h, device):
    m = L.DRNet3(sep_dec=True).to(device)
    m.load_state_dict({**st["shared"], **st["local"][h]})
    m.eval()
    return m


def evaluate_f8(st, roots, sets, ads, device, cfg):
    models, out = {}, {}
    def mdl(h):
        if h not in models:
            models[h] = _owner(st, h, device)
        return models[h]
    for name, h in HOME_GRADE8:
        out[f"g|{name}|{h}"] = D.predict_grade(mdl(h), roots["dr"], sets[name], device, cfg)
    for name, h in HOME_SEG8:
        r = L.eval_seg(mdl(h), roots, sets[name], device, cfg, L.SET_CH[name])
        out[f"sd|{name}|{h}"], out[f"sa|{name}|{h}"] = r["dice"], r["ap"]
    out["g|deepdrid_eval|owners"] = G.predict_grade_multi([mdl("A"), mdl("C")], roots["dr"], ads["deepdrid_eval"], device, cfg)
    r = G.eval_seg_multi([mdl("E")], roots, ads["papila_eval"], device, cfg, (4, 5), mask2=True)
    out["sd|papila_eval|E"], out["sd2|papila_eval|E"], out["sa|papila_eval|E"] = r["dice"], r["dice2"], r["ap"]
    del models
    return out


def run_f8(roots, device, work_dir, f3_dir, cfg=CFG8, arms=("LSF0D",) + NEW_ARMS, integrity=True, log=print):
    work, f3_dir = Path(work_dir), Path(f3_dir)
    for sub in ("eval", "state"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    _, M = L.load_all(roots["dr"], roots["anat"])
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    for seed in cfg["seeds"]:
        jobs = [(a, seed) for a in arms]
        if integrity and seed == cfg["integrity_seed"]:
            jobs.insert(1 if REF in arms else 0, ("LSF0D_RE", seed))
        for arm, s in jobs:
            f = work / "eval" / f"{arm}_s{s}.npz"
            if f.exists():
                log(f"[{arm} s{s}] done already")
                continue
            t0 = time.time()
            if arm == REF:
                sp = f3_dir / "state" / f"{REF}_s{s}.pt"
                if not sp.exists():
                    raise FileNotFoundError(f"saved F3 state missing: {sp}")
                st, secs = load_state8(sp, device), float("nan")
            else:
                st = fed_train8(arm, roots, sets, s, device, cfg, work / "state" / f"{arm}_s{s}.pt", log=log)
                secs = st["seconds"] / max(st["rounds_run"], 1) * cfg["rounds"]
            res = evaluate_f8(st, roots, sets, ads, device, cfg)
            res["train_seconds"] = np.array(secs)
            np.savez(f, **res)
            log(f"[{arm} s{s}] evaluated {len(res)} arrays in {time.time() - t0:.0f}s")
            del st
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return work


def task_values(res, sets, ads):
    out = dict(
        grade_C=D.grade_from_probs(res["g|ddr_test|C"]),
        lesion_B=np.nanmean(res["sd|lesion_ddr_test|B"][:, :4], 1),
        dc_E=np.nanmean(res["sd|chaksu_test|E"][:, [4, 5]], 1),
        ves_D=res["sd|fives_test|D"][:, 6],
        deep=D.grade_from_probs(res["g|deepdrid_eval|owners"]),
        pap=0.5 * (np.nanmean(res["sd|papila_eval|E"][:, [4, 5]], 1) + np.nanmean(res["sd2|papila_eval|E"][:, [4, 5]], 1)),
    )
    return out


def boot_seedmean_kappa(y, pa, pb, groups, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    y, g = np.asarray(y), np.asarray(groups)
    seeds = sorted(pa)
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.nonzero(inv == i)[0] for i in range(len(uniq))] if len(uniq) < len(g) else None
    point = float(np.mean([D.qwk(y, pa[s]) - D.qwk(y, pb[s]) for s in seeds]))
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y)) if members is None else np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        d[b] = np.mean([D.qwk(y[idx], pa[s][idx]) - D.qwk(y[idx], pb[s][idx]) for s in seeds])
    return point, float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))


def verdict(stats, margin=-0.02, equiv=0.02):
    ds = [stats[t][0] for t in TASKS8]
    n_lo = sum(1 for t in TASKS8 if stats[t][1] > 0)
    n_hi = sum(1 for t in TASKS8 if stats[t][2] < 0)
    if n_lo >= 2 and all(d >= margin for d in ds):
        return "H-help"
    if n_hi >= 2:
        return "H-worse"
    if all(abs(d) < equiv for d in ds):
        return "H-equiv"
    return "MIXED"


def cost_table():
    m = L.DRNet3(sep_dec=True)
    bn = P.bn_key_set(m)
    cnt = {}
    for k, v in m.state_dict().items():
        if k not in bn:
            g = L.group_of(k)
            cnt[g] = cnt.get(g, 0) + v.numel()
    total = sum(cnt.values())
    members = list(L.ARMS3[REF]["members"])
    out = {}
    for mode in ("head", "all", "private"):
        tr = trainers8(mode)
        per = {}
        for h in members:
            if mode == "all":
                per[h] = total
            elif mode == "private":
                per[h] = cnt.get(("enc",), 0)
            else:
                per[h] = sum(n for g, n in cnt.items() if h in tr.get(g, []))
        out[mode] = dict(total_non_bn_params=total, sent_per_hospital_per_round=per, sent_all_hospitals_per_round=int(sum(per.values())), megabytes_per_hospital_mean=float(np.mean(list(per.values())) * 4 / 1e6))
    return out


def integrity_check(work_dir, sets, ads, cfg=CFG8):
    work = Path(work_dir)
    s0 = cfg["integrity_seed"]
    f_re, f_ref = work / "eval" / f"LSF0D_RE_s{s0}.npz", work / "eval" / f"{REF}_s{s0}.npz"
    if not (f_re.exists() and f_ref.exists()):
        return dict(passed=None, note="integrity arm or reference not evaluated yet")
    a, b = task_values(dict(np.load(f_re)), sets, ads), task_values(dict(np.load(f_ref)), sets, ads)
    y_c = sets["ddr_test"]["dr"].to_numpy().astype(np.int64)
    d = dict(grade_kappa_C=abs(D.qwk(y_c, a["grade_C"]) - D.qwk(y_c, b["grade_C"])), lesion_dice_B=abs(np.nanmean(a["lesion_B"]) - np.nanmean(b["lesion_B"])),
             disc_cup_dice_E=abs(np.nanmean(a["dc_E"]) - np.nanmean(b["dc_E"])), vessel_dice_D=abs(np.nanmean(a["ves_D"]) - np.nanmean(b["ves_D"])))
    return dict(abs_diff={k: float(v) for k, v in d.items()}, passed=bool(d["grade_kappa_C"] <= cfg["g0_kappa"] and all(d[t] <= cfg["g0_dice"] for t in TASKS8[1:])))


def summarize_f8(work_dir, M, cfg=CFG8, log=print):
    work = Path(work_dir)
    sets = L.split_sets3(M)
    ads = B.adapt_sets(sets, cfg)
    S = list(cfg["seeds"])
    R = {}
    for arm in (REF,) + NEW_ARMS:
        for s in S:
            f = work / "eval" / f"{arm}_s{s}.npz"
            if not f.exists():
                raise RuntimeError(f"missing F8 result {f}")
            R.setdefault(arm, {})[s] = task_values(dict(np.load(f)), sets, ads)
    y_c = sets["ddr_test"]["dr"].to_numpy().astype(np.int64)
    g_c = sets["ddr_test"]["group"].to_numpy()
    y_d = ads["deepdrid_eval"]["dr"].to_numpy().astype(np.int64)
    g_d = ads["deepdrid_eval"]["group"].to_numpy()
    grp = dict(lesion_B=sets["lesion_ddr_test"]["group"].to_numpy(), dc_E=sets["chaksu_test"]["group"].to_numpy(), ves_D=sets["fives_test"]["group"].to_numpy(), pap=ads["papila_eval"]["group"].to_numpy())
    key = dict(lesion_dice_B="lesion_B", disc_cup_dice_E="dc_E", vessel_dice_D="ves_D")
    def seedmean(arm, k):
        return np.mean([R[arm][s][k] for s in S], 0)
    def metric(arm, task):
        if task == "grade_kappa_C":
            return float(np.mean([D.qwk(y_c, R[arm][s]["grade_C"]) for s in S]))
        return float(np.nanmean(seedmean(arm, key[task])))
    res = dict(per_arm={arm: {t: metric(arm, t) for t in TASKS8} for arm in R}, comparisons={}, verdicts={})
    for arm in NEW_ARMS:
        st = {}
        pa, pb = {s: R[REF][s]["grade_C"] for s in S}, {s: R[arm][s]["grade_C"] for s in S}
        st["grade_kappa_C"] = boot_seedmean_kappa(y_c, pa, pb, g_c, cfg["boot"], 0)
        for t, k in key.items():
            st[t] = L.boot_mean_diff(seedmean(REF, k), seedmean(arm, k), grp[k], cfg["boot"], 0)
        per_seed = {t: [float((D.qwk(y_c, R[REF][s]["grade_C"]) - D.qwk(y_c, R[arm][s]["grade_C"])) if t == "grade_kappa_C" else np.nanmean(R[REF][s][key[t]]) - np.nanmean(R[arm][s][key[t]])) for s in S] for t in TASKS8}
        res["comparisons"][arm] = dict(stats={t: dict(d=st[t][0], lo=st[t][1], hi=st[t][2], per_seed=per_seed[t]) for t in TASKS8})
        res["verdicts"][arm] = verdict(st, cfg["margin"], cfg["equiv"])
        un_d = float(np.mean([D.qwk(y_d, R[REF][s]["deep"]) - D.qwk(y_d, R[arm][s]["deep"]) for s in S]))
        res["comparisons"][arm]["exploratory_unseen"] = dict(deepdrid_kappa_ref_minus_arm=un_d, papila_dice_ref_minus_arm=float(np.nanmean(seedmean(REF, "pap")) - np.nanmean(seedmean(arm, "pap"))))
    res["exploratory_unseen_per_arm"] = {arm: dict(deepdrid_kappa=float(np.mean([D.qwk(y_d, R[arm][s]["deep"]) for s in S])), papila_dice=float(np.nanmean(seedmean(arm, "pap")))) for arm in R}
    res["cost"] = cost_table()
    res["train_seconds"] = {arm: float(np.nanmean([float(np.load(work / "eval" / f"{arm}_s{s}.npz")["train_seconds"]) for s in S])) for arm in NEW_ARMS}
    res["G0"] = integrity_check(work, sets, ads, cfg)
    claims = []
    for arm in NEW_ARMS:
        claims.append(f"head-wise averaging vs {arm}: {res['verdicts'][arm]}")
    res["claims"] = claims
    log(json.dumps(res, indent=1, default=float))
    return res


def smoke_f8(work_dir, device, log=print):
    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    dr = D.synthetic_cache(work / "fake_dr", n=8)
    an = L.synthetic_anat_cache(work / "fake_anat", n=8)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        cfg = dict(CFG8, size=64, rounds=2, local_steps=2, bs_grade=4, bs_seg=2, workers=0, eval_workers=0, eval_bs=4, eval_seg_bs=2, seeds=(0,), integrity_seed=0, boot=30, amp=False, bins=256,
                   adapt_c=6, adapt_dd_patients=2, adapt_pa_patients=2, adapt_bs=2, min_comp=2)
        roots = {"dr": dr, "anat": an}
        L.run_f3(roots, device, work / "f3", cfg, arms=(REF,), log=log)
        run_f8(roots, device, work / "f8", work / "f3", cfg, log=log)
        _, M = L.load_all(dr, an)
        return summarize_f8(work / "f8", M, cfg, log=lambda *a: None)
    finally:
        P.R34_WEIGHTS = saved
