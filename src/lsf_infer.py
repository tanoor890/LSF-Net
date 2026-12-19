import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import dr_lib as D
import lsf3_lib as L
import lsf4_lib as F
import lsf4d_lib as G

BUNDLE_VERSION = 1
LESION_NAMES = ("microaneurysms", "haemorrhages", "exudates", "cotton_wool_spots")
DISCLAIMER = "RESEARCH PROTOTYPE - retrospective algorithmic evaluation only - not validated for clinical use"


def fundus_box(img):
    g = img.max(axis=2)
    h, w = g.shape
    small = cv2.resize(g, (max(w // 8, 1), max(h // 8, 1)), interpolation=cv2.INTER_AREA)
    thr = max(10, int(0.15 * np.percentile(small, 99)))
    m = cv2.morphologyEx((small > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return 0, 0, w, h
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = stats[k, :4]
    return (max(int(x) * 8, 0), max(int(y) * 8, 0), min(int(x + bw) * 8, w), min(int(y + bh) * 8, h))


def to_square(arr, box, size):
    x0, y0, x1, y1 = box
    crop = arr[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s) + crop.shape[2:], arr.dtype)
    t, l = (s - h) // 2, (s - w) // 2
    canvas[t:t + h, l:l + w] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def preprocess_photo(img_bgr, size=768, cache_size=1024):
    sq = to_square(img_bgr, fundus_box(img_bgr), cache_size)
    ok, enc = cv2.imencode(".jpg", sq, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sq = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
    return rgb if size == cache_size else cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_bundle(state_paths, meta, out_path, device="cpu"):
    states = {}
    for seed, p in sorted(state_paths.items()):
        ck = torch.load(p, map_location="cpu", weights_only=True)
        states[int(seed)] = dict(shared=ck["shared"], local=ck["local"])
    meta = dict(meta, version=BUNDLE_VERSION, arm="LSF0D", eligibility=G.eligible_heads("LSF0D"), seeds=sorted(int(s) for s in state_paths), size=int(meta.get("size", 768)), tau=0.5, fund_thr=0.04,
                min_comp=20, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source_state_sha256={str(s): _sha(p) for s, p in sorted(state_paths.items())})
    torch.save(dict(meta=meta, states=states), out_path)
    return meta


class LSFSystem:
    def __init__(self, bundle_path, device="cpu", amp=False):
        ck = torch.load(bundle_path, map_location="cpu", weights_only=True)
        assert ck["meta"]["version"] == BUNDLE_VERSION, "unknown bundle version"
        self.meta, self.device, self.amp = ck["meta"], torch.device(device), bool(amp)
        self.arm = self.meta["arm"]
        self.models, self.local, self.units = {}, {}, {}
        for seed, st in ck["states"].items():
            m = L.DRNet3(sep_dec=True)
            m.load_state_dict({**st["shared"], **st["local"][next(iter(st["local"]))]})
            self.models[seed] = m.to(self.device).eval()
            self.local[seed] = {h: {k: v.to(self.device) for k, v in d.items()} for h, d in st["local"].items()}

    def _unit(self, seed, h):
        if (seed, h) not in self.units:
            self.units[(seed, h)] = F.compose_bn(self.local[seed], self.arm, {}, h_own=h)
        return self.units[(seed, h)]

    @torch.no_grad()
    def _forward(self, seed, h, x, channels, grade):
        m = self.models[seed]
        m.load_state_dict(self._unit(seed, h), strict=False)
        with D._autocast(self.device, self.amp):
            seg, lg = m(x, seg_channels=tuple(channels), grade=grade)
        return (torch.sigmoid(seg.float()) if seg is not None else None), (torch.sigmoid(lg.float()) if lg is not None else None)

    @torch.no_grad()
    def predict(self, img_bgr, rule=None):
        rule = rule or self.meta["frozen_rule"]
        size = self.meta["size"]
        rgb = preprocess_photo(img_bgr, size)
        x = torch.from_numpy(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0).to(self.device)
        elig = self.meta["eligibility"]
        maps = {"lesion": [], "disc_cup": [], "vessel": []}
        grades = []
        for seed in self.models:
            if rule == "R4":
                for head, chs in G.HEAD_CHANNELS.items():
                    for h in elig[head]:
                        seg, _ = self._forward(seed, h, x, chs, False)
                        maps[head].append(seg[0, list(chs)])
                for h in elig["grade"]:
                    grades.append(self._forward(seed, h, x, (), True)[1][0])
            elif rule == "R1":
                seg, lg = self._forward(seed, None, x, tuple(range(7)), True)
                for head, chs in G.HEAD_CHANNELS.items():
                    maps[head].append(seg[0, list(chs)])
                grades.append(lg[0])
            else:
                raise ValueError(f"unknown rule {rule}")
        les = torch.stack(maps["lesion"]).mean(0).cpu().numpy()
        dc = torch.stack(maps["disc_cup"]).mean(0).cpu().numpy()
        ves = torch.stack(maps["vessel"]).mean(0).cpu().numpy()[0]
        gp = torch.stack(grades).mean(0).cpu().numpy()
        return self._summarise(rgb, x[0].cpu().numpy(), les, dc, ves, gp, rule)

    def _summarise(self, rgb, xchw, les, dc, ves, gp, rule):
        tau, mc = self.meta["tau"], self.meta["min_comp"]
        fund = xchw.max(0) > self.meta["fund_thr"]
        nf = max(int(fund.sum()), 1)
        les_m = (les > tau) & fund
        disc, cup, ves_m = (dc[0] > tau) & fund, (dc[1] > tau) & fund, (ves > tau) & fund
        areas = les_m.reshape(4, -1).sum(1) / nf
        comps = [len(F.lesion_components(les_m[i], mc)[1]) for i in range(4)]
        grade = int((gp > 0.5).sum())
        ncd, _, cst, _ = cv2.connectedComponentsWithStats(disc.astype(np.uint8), connectivity=8)
        disc_components = int(sum(1 for i in range(1, ncd) if cst[i, cv2.CC_STAT_AREA] >= 50))
        cup_outside = float((cup & ~disc).sum() / max(int(cup.sum()), 1))
        def vext(m):
            ys = np.nonzero(m.any(1))[0]
            return None if len(ys) == 0 else int(ys.max() - ys.min() + 1)
        dv, cv_ = vext(disc), vext(cup)
        vcdr = (cv_ / dv) if (dv and cv_ is not None) else None
        th = self.meta.get("flag_thresholds")
        total_area = float(areas.sum())
        flag = None
        if th:
            flag = bool(((grade >= 2) and total_area < th["a_low"]) or ((grade <= 1) and total_area > th["a_high"]))
        return dict(rule=rule, rgb=rgb, fundus=fund, lesion_prob=les, lesion_mask=les_m, disc_prob=dc[0], cup_prob=dc[1], vessel_prob=ves, disc=disc, cup=cup, vessel=ves_m,
                    grade_probs=gp, grade=grade, expected_grade=float(gp.sum()), p_referable=float(gp[1]), lesion_area_fraction=dict(zip(LESION_NAMES, map(float, areas))),
                    lesion_components=dict(zip(LESION_NAMES, comps)), total_lesion_area=total_area, vcdr=vcdr,
                    plausibility=dict(disc_components=disc_components, cup_outside_disc_fraction=cup_outside, ok=bool(disc_components == 1 and cup_outside < 0.2)),
                    review_flag=flag, flag_note="grade and lesion maps disagree" if flag else ("consistent" if flag is not None else "no thresholds in the bundle"), disclaimer=DISCLAIMER)


COLORS = {"lesion": [(0, 255, 255), (0, 0, 255), (0, 200, 0), (255, 0, 255)], "disc": (255, 128, 0), "cup": (255, 255, 255), "vessel": (255, 0, 0)}


def summary_json(res):
    keep = ("rule", "grade", "grade_probs", "expected_grade", "p_referable", "lesion_area_fraction", "lesion_components", "total_lesion_area", "vcdr", "plausibility", "review_flag", "flag_note", "disclaimer")
    out = {k: res[k] for k in keep}
    out["grade_probs"] = [float(v) for v in res["grade_probs"]]
    return out


def make_report(res, out_dir, stem):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(res["rgb"], cv2.COLOR_RGB2BGR)
    s = bgr.shape[0]
    les = bgr.copy()
    for i in range(4):
        les[res["lesion_mask"][i]] = COLORS["lesion"][i]
    les = cv2.addWeighted(bgr, 0.4, les, 0.6, 0)
    ana = bgr.copy()
    ana[res["vessel"]] = COLORS["vessel"]
    ana[res["disc"]] = COLORS["disc"]
    ana[res["cup"]] = COLORS["cup"]
    ana = cv2.addWeighted(bgr, 0.5, ana, 0.5, 0)
    txt = np.full((s, s, 3), 255, np.uint8)
    lines = [f"DR grade: {res['grade']}  (expected {res['expected_grade']:.2f})", f"P(referable, grade>=2): {res['p_referable']:.2f}", f"rule: {res['rule']}",
             "lesion area (% of fundus):"] + [f"  {k}: {100 * v:.3f}" for k, v in res["lesion_area_fraction"].items()] + \
        [f"cup/disc vertical ratio: {res['vcdr']:.2f}" if res["vcdr"] is not None else "cup/disc ratio: n/a", f"disc/cup plausibility: {'ok' if res['plausibility']['ok'] else 'CHECK'}",
         f"review flag: {res['flag_note']}", "", "RESEARCH PROTOTYPE", "not for clinical use"]
    scale = s / 768.0
    for i, t in enumerate(lines):
        cv2.putText(txt, t, (int(20 * scale), int((40 + 34 * i) * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 0, 180) if "flag" in t and res["review_flag"] else (20, 20, 20), max(1, int(2 * scale)))
    panel = np.vstack([np.hstack([bgr, les]), np.hstack([ana, txt])])
    cv2.imwrite(str(out / f"{stem}_report.png"), panel)
    json.dump(summary_json(res), open(out / f"{stem}_summary.json", "w"), indent=1)
    return out / f"{stem}_report.png"


def export_final(project, seeds=(42, 123, 2026, 7, 2027), force=False):
    P_ = Path(project)
    states = {int(s): P_ / "outputs" / "lsf3_fed_v1" / "state" / f"LSF0D_s{s}.pt" for s in seeds}
    missing = [str(p) for p in states.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"saved LSF0D states missing: {missing}")
    v4d = json.load(open(P_ / "outputs" / "lsf4d_r4_v1" / "verdict_f4d.json"))
    v4b = json.load(open(P_ / "outputs" / "lsf4_newhosp_v1" / "verdict_f4b.json"))
    out_dir = P_ / "outputs" / "final_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle, card = out_dir / "lsf_final_v1.pt", out_dir / "model_card.json"
    if bundle.exists() and card.exists() and not force:
        c = json.load(open(card))
        if c.get("bundle_sha256") == _sha(bundle) and c.get("seeds") == sorted(int(s) for s in seeds) and c.get("frozen_rule") == v4d["frozen_rule"]:
            return c, False
    meta = make_bundle(states, dict(frozen_rule=v4d["frozen_rule"], flag_thresholds=v4b["A2_thresholds"], r4s_status=v4d["R4S_status"], size=768), bundle)
    meta["bundle_sha256"] = _sha(bundle)
    meta["bundle_mb"] = round(bundle.stat().st_size / 1e6, 1)
    json.dump(meta, open(card, "w"), indent=1)
    return meta, True


def compare_grade(system, roots, rows, f3_dir, device, cfg):
    import lsf3b_lib as B
    rule = system.meta["frozen_rule"]
    refs = []
    for seed in system.meta["seeds"]:
        st = B.load_state3(Path(f3_dir) / "state" / f"LSF0D_s{seed}.pt", "LSF0D", device)
        ms = G.deploy_models("LSF0D", st, "grade", rule, roots, None, device, cfg, h_own=None)
        refs.append(G.predict_grade_multi(ms, roots["dr"], rows, device, cfg))
        del ms, st
    ref = np.mean(refs, 0)
    got = np.stack([system.predict(cv2.imread(str(Path(roots["dr"]) / p), cv2.IMREAD_COLOR))["grade_probs"] for p in rows["path"]])
    d = np.abs(ref - got)
    return dict(n=int(len(rows)), mean_abs_diff=float(d.mean()), max_abs_diff=float(d.max()), same_grade=float(((ref > 0.5).sum(1) == (got > 0.5).sum(1)).mean()))


def smoke_demo(work_dir, device="cpu"):
    import shutil
    import pilot_lib as P
    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        paths = {}
        for s in (0, 1):
            torch.manual_seed(s)
            proto = L.DRNet3(sep_dec=True)
            keys = P.bn_key_set(proto)
            sd = proto.state_dict()
            local = {h: {k: sd[k].clone() for k in keys} for h in "ABCDE"}
            torch.save(dict(shared={k: v.clone() for k, v in sd.items() if k not in keys}, local=local, round=1), work / f"fake_s{s}.pt")
            paths[s] = work / f"fake_s{s}.pt"
        make_bundle(paths, dict(frozen_rule="R4", flag_thresholds=dict(a_low=0.5, a_high=0.001), size=64), work / "fake_bundle.pt")
        system = LSFSystem(work / "fake_bundle.pt", device)
        img = np.zeros((200, 260, 3), np.uint8)
        cv2.circle(img, (130, 100), 90, (40, 90, 180), -1)
        res = system.predict(img)
        make_report(res, work / "fake_report", "smoke")
        return res
    finally:
        P.R34_WEIGHTS = saved
