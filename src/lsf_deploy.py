import json
import time
from pathlib import Path

import numpy as np

import lsf4_lib as F
import lsf6_lib as H6
import lsf7_lib as H7
import lsf_infer as I

DEPLOY_VERSION = 2
LIMITS = (
    "retrospective algorithmic evaluation on public data; no prospective or clinical validation",
    "the DR grade follows the ICDR rule; a hospital that grades by another rule needs the onboarding step (at least 20 locally graded photos) before its grade can be used",
    "the cup is segmented less accurately than the disc; lesion maps are a visual guide, not lesion counts",
    "the review flag is set per site: it flags a fixed share of that site's photos; it cannot detect errors caused by a different grading rule",
    "not tested on poor-quality, off-centre, widefield or smartphone photographs or on other eye diseases",
)


def make_config(bundle_sha, seeds, frozen_rule, thresholds, ref_unc, lam, quota, min_labels):
    return dict(version=DEPLOY_VERSION, bundle_sha256=bundle_sha, seeds=[int(s) for s in seeds], frozen_rule=frozen_rule, consistency_thresholds=dict(a_low=float(thresholds[0]), a_high=float(thresholds[1])),
                uncertainty=dict(score="1 - max class probability of the ordinal grade distribution", quota=float(quota), reference_threshold=float(ref_unc)),
                onboarding=dict(method="shrunk per-threshold logit offsets (L2), cumulative minimum afterwards", lam=float(lam), min_labels=int(min_labels)), limits=list(LIMITS), disclaimer=I.DISCLAIMER,
                created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def export_v2(project, force=False):
    P_ = Path(project)
    out_dir = P_ / "outputs" / "final_model"
    bundle, card_p = out_dir / "lsf_final_v1.pt", out_dir / "model_card.json"
    f6, f7 = P_ / "outputs" / "lsf_outputs_v1", P_ / "outputs" / "lsf_fresh_v1" / "f7_results.json"
    for p in (bundle, card_p, f6 / "outputs_ddr_valid.npz", f7):
        if not p.exists():
            raise FileNotFoundError(str(p))
    card = json.load(open(card_p))
    sha = I._sha(bundle)
    if card["bundle_sha256"] != sha:
        raise ValueError("the bundle does not match its model card")
    target = out_dir / "lsf_deploy_v2.json"
    if target.exists() and not force:
        c = json.load(open(target))
        if c.get("bundle_sha256") == sha:
            return c, False
    ddr = H6._load(f6, "ddr_valid")
    th = F.quantile_thresholds(ddr["areas"].sum(1), ddr["y"], H6.CFG6["q_low"], H6.CFG6["q_high"])
    ref = float(np.quantile(H7.uncertainty(ddr["probs"]), 1.0 - H7.CFG7["quota"]))
    lam = float(json.load(open(f7))["lam"])
    cfg = make_config(sha, card["seeds"], card["frozen_rule"], th, ref, lam, H7.CFG7["quota"], 20)
    json.dump(cfg, open(target, "w"), indent=1)
    return cfg, True


def uncertainty_scores(probs):
    return H7.uncertainty(np.asarray(probs, float))


def site_flags(probs, budget=0.20):
    return H7.flag_quota(uncertainty_scores(probs), budget)


def fit_onboarding(probs, grades, lam=4.0, min_labels=20):
    probs, grades = np.asarray(probs, float), np.asarray(grades).astype(int)
    if probs.ndim != 2 or probs.shape[1] != 4 or len(probs) != len(grades):
        raise ValueError("probs must be n x 4 and grades must have n entries")
    if len(grades) < min_labels:
        raise ValueError(f"onboarding needs at least {min_labels} graded photos, got {len(grades)}")
    if grades.min() < 0 or grades.max() > 4:
        raise ValueError("grades must be ICDR grades 0-4")
    return dict(offsets=[float(v) for v in H7.fit_shrunk(probs, grades, lam, nthr=4)], n=int(len(grades)), lam=float(lam))


def apply_onboarding(probs, offsets):
    q = H7.apply_shrunk(np.asarray(probs, float), np.asarray(offsets, float))
    return q, (q > 0.5).sum(1)


def label_cost_curve(probs, grades, Ns=(20, 40, 80), draws=200, lam=4.0, seed=0):
    probs, grades = np.asarray(probs, float), np.asarray(grades).astype(int)
    out = {}
    for N in Ns:
        if len(grades) < N + 20:
            continue
        gains, base = H7.few_label_gains(probs, grades, np.arange(len(grades)).astype(str), N, lam, draws, seed, 5, 4)
        out[int(N)] = dict(gain=H7.ci(gains), baseline_kappa=H7.ci(base)["median"])
    return out


def holdout_check(probs, grades, lam=4.0, folds=5, seed=0):
    probs, grades = np.asarray(probs, float), np.asarray(grades).astype(int)
    n = len(grades)
    idx = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(idx, folds)
    before, after = [], []
    for k in range(folds):
        te = parts[k]
        tr = np.concatenate([parts[j] for j in range(folds) if j != k])
        if len(tr) < 12 or len(te) < 4:
            continue
        b = H7.fit_shrunk(probs[tr], grades[tr], lam, nthr=4)
        before.append(H7.kap(grades[te], H7.grade(probs[te]), 5))
        after.append(H7.kap(grades[te], H7.grade(H7.apply_shrunk(probs[te], b)), 5))
    out = dict(kappa_before=float(np.nanmean(before)) if before else float("nan"), kappa_after=float(np.nanmean(after)) if after else float("nan"), folds_used=len(before))
    if len(before) < folds:
        out["note"] = "too few graded photos for a full hold-out check; the figures are noisy"
    return out


class LSFSystemV2:
    def __init__(self, bundle_path, config_path, device="cpu", amp=False):
        self.cfg = json.load(open(config_path))
        if self.cfg["version"] != DEPLOY_VERSION:
            raise ValueError("unknown deployment card version")
        if self.cfg["bundle_sha256"] != I._sha(Path(bundle_path)):
            raise ValueError("this bundle is not the one the deployment card was made for")
        self.system = I.LSFSystem(bundle_path, device, amp)
        self.meta = dict(self.system.meta, deployment=self.cfg)
        self.offsets = None

    def onboard(self, probs, grades):
        r = fit_onboarding(probs, grades, self.cfg["onboarding"]["lam"], self.cfg["onboarding"]["min_labels"])
        self.offsets = np.asarray(r["offsets"])
        return r

    def reset_onboarding(self):
        self.offsets = None

    def predict(self, img_bgr):
        r = self.system.predict(img_bgr)
        gp = np.asarray(r["grade_probs"], float)
        r["grade_probs_source"] = gp.copy()
        if self.offsets is not None:
            q, g = apply_onboarding(gp[None], self.offsets)
            gp = q[0]
            r["grade_probs"], r["grade"], r["expected_grade"], r["p_referable"] = gp, int(g[0]), float(gp.sum()), float(gp[1])
        s = float(uncertainty_scores(gp[None])[0])
        th = self.cfg["consistency_thresholds"]
        area = float(r["total_lesion_area"])
        cons = bool((r["grade"] >= 2 and area < th["a_low"]) or (r["grade"] <= 1 and area > th["a_high"]))
        unc = bool(s >= self.cfg["uncertainty"]["reference_threshold"])
        r["uncertainty"] = s
        r["flags"] = dict(uncertainty_vs_reference_site=unc, consistency=cons)
        r["review_flag"] = bool(unc or cons)
        notes = (["uncertain grade (above the reference-site threshold; for your own hospital use site_flags)"] if unc else []) + (["grade and lesion maps disagree"] if cons else [])
        r["flag_note"] = "; ".join(notes) if notes else "no flag"
        r["onboarded"] = self.offsets is not None
        r["disclaimer"] = self.cfg["disclaimer"]
        return r


def summary_v2(res):
    out = I.summary_json(res)
    out.update(uncertainty=res["uncertainty"], flags=res["flags"], onboarded=res["onboarded"], grade_probs_source=[float(v) for v in res["grade_probs_source"]])
    return out


def smoke_v2(work_dir, device="cpu"):
    import shutil
    import cv2
    import torch
    import lsf3_lib as L
    import pilot_lib as P
    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        paths = {}
        for s in (0, 1):
            torch.manual_seed(s)
            proto = L.DRNet3(sep_dec=True)
            keys = P.bn_key_set(proto)
            sd = proto.state_dict()
            torch.save(dict(shared={k: v.clone() for k, v in sd.items() if k not in keys}, local={h: {k: sd[k].clone() for k in keys} for h in "ABCDE"}, round=1), work / f"fake_s{s}.pt")
            paths[s] = work / f"fake_s{s}.pt"
        bundle = work / "fake_bundle.pt"
        I.make_bundle(paths, dict(frozen_rule="R4", flag_thresholds=dict(a_low=0.5, a_high=0.001), size=64), bundle)
        cfg = make_config(I._sha(bundle), (0, 1), "R4", (0.0005, 0.0001), 0.5, 4.0, 0.2, 20)
        json.dump(cfg, open(work / "deploy.json", "w"))
        system = LSFSystemV2(bundle, work / "deploy.json", device)
        img = np.zeros((200, 260, 3), np.uint8)
        cv2.circle(img, (130, 100), 90, (40, 90, 180), -1)
        res = system.predict(img)
        rng = np.random.default_rng(0)
        probs = np.sort(rng.random((60, 4)), 1)[:, ::-1]
        grades = rng.integers(0, 5, 60)
        system.onboard(probs, grades)
        res2 = system.predict(img)
        I.make_report(res2, work / "report", "smoke")
        return res, res2
    finally:
        P.R34_WEIGHTS = saved
