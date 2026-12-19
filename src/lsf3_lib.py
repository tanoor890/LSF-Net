import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import dr_lib as D
import pilot_lib as P

LESC, ANATC = (0, 1, 2, 3), (4, 5, 6)
DEC_NAMES = ("u4", "d4", "u3", "d3", "u2", "d2", "u1", "d1", "uf", "df")
HOSP3 = {
    "A": dict(name="IDRiD", grade=True, seg=0b0011111),
    "B": dict(name="DDR-lesion", grade=False, seg=0b0001111),
    "C": dict(name="DDR-grade", grade=True, seg=0),
    "D": dict(name="FIVES", grade=False, seg=0b1000000),
    "E": dict(name="Chaksu", grade=False, seg=0b0110000),
}
ARMS3 = {
    "LOC_E": dict(members="E", grade=False, channels=(4, 5), sep_dec=False),
    "LOC_D": dict(members="D", grade=False, channels=(6,), sep_dec=False),
    "K_GR": dict(members="AC", grade=True, channels=(), sep_dec=False),
    "K_LES": dict(members="AB", grade=False, channels=(0, 1, 2, 3), sep_dec=False),
    "K_DC": dict(members="AE", grade=False, channels=(4, 5), sep_dec=False),
    "LSF0": dict(members="ABCDE", grade=True, channels=(0, 1, 2, 3, 4, 5, 6), sep_dec=False),
    "LSF0D": dict(members="ABCDE", grade=True, channels=(0, 1, 2, 3, 4, 5, 6), sep_dec=True),
}
CFG3 = dict(D.CFG, rounds=30, local_steps=100, workers=2, eval_workers=4, eval_seg_bs=4, bs_seg=4, boot=2000, lr=3e-4,
            chan_w=(2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0))
GATE3 = dict(v_grade=0.60, v_lesion=0.30, v_dc=0.80, v_ves=0.70, ni=-0.02, ni_lo=-0.04, ni_ap=-0.02, cap=0.80, benefit=0.02, u_grade=-0.02, u_papila=-0.05)
EVAL_GRADE3 = (("ddr_valid", "C"), ("ddr_test", "C"), ("ddr_test", "B"), ("idrid_test", "A"), ("idrid_test", "C"), ("deepdrid", "avg"))
EVAL_SEG3 = (("lesion_valid", "B"), ("lesion_ddr_test", "B"), ("lesion_ddr_test", "C"), ("lesion_idrid_test", "A"), ("lesion_idrid_test", "B"),
             ("fives_valid", "D"), ("fives_test", "D"), ("fives_test", "avg"),
             ("chaksu_valid", "E"), ("chaksu_test", "E"), ("chaksu_test", "avg"),
             ("papila_test", "avg"), ("papila_test", "E"))
SET_CH = {"lesion_valid": (0, 1, 2, 3), "lesion_ddr_test": (0, 1, 2, 3), "lesion_idrid_test": (0, 1, 2, 3, 4), "fives_valid": (6,), "fives_test": (6,),
          "chaksu_valid": (4, 5), "chaksu_test": (4, 5), "papila_test": (4, 5)}


def load_all(dr_root, anat_root):
    roots = {"dr": Path(dr_root), "anat": Path(anat_root)}
    parts = []
    for k, r in roots.items():
        m = pd.read_csv(r / "meta.csv").fillna({"excluded": "", "mask": "", "mask2": ""})
        m = m[m.excluded == ""].copy()
        m["root"] = k
        if "mask2" not in m:
            m["mask2"] = ""
        parts.append(m)
    return roots, pd.concat(parts, ignore_index=True, sort=False)


def split_sets3(M):
    dr = M[M.root == "dr"]
    sets = D.split_sets(dr)
    a = M[M.root == "anat"]
    for src in ("fives", "chaksu"):
        for sp in ("train", "valid", "test"):
            sets[f"{src}_{sp}"] = a[(a.source == src) & (a.split == sp)]
    sets["papila_test"] = a[a.source == "papila"]
    return sets


def client_data3(sets):
    g, l = sets["grade_train"], sets["lesion_train"]
    return dict(A=dict(grade=g[g.source == "idrid"], seg=l[l.source == "idrid"]), B=dict(grade=None, seg=l[l.source == "ddr"]),
                C=dict(grade=g[g.source == "ddr"], seg=None), D=dict(grade=None, seg=sets["fives_train"]), E=dict(grade=None, seg=sets["chaksu_train"]))


def mask_bits(channels):
    return sum(1 << c for c in channels)


def load_mask7(path, size):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m.shape[0] == size:
        return m
    out = np.zeros((size, size), np.uint8)
    for b in range(7):
        plane = ((m >> b) & 1).astype(np.float32)
        if not plane.any():
            continue
        r = cv2.resize(plane, (size, size), interpolation=cv2.INTER_AREA)
        thr = 1e-6 if b == 0 else (0.15 if b == 6 else (0.5 if b in (4, 5) else 0.25))
        out |= (r >= thr).astype(np.uint8) << b
    return out


def unpack7(m):
    return np.stack([(m >> b) & 1 for b in range(7)]).astype(np.uint8)


def bits_to_vec(bits):
    return torch.tensor([(int(bits) >> b) & 1 for b in range(7)], dtype=torch.bool)


class TrainSet7(torch.utils.data.Dataset):
    def __init__(self, roots, rows, kind, size, chan_mask=0b1111111, aug=True):
        self.roots, self.size, self.kind, self.aug, self.chan_mask = roots, size, kind, aug, chan_mask
        self.root = rows["root"].tolist()
        self.paths = rows["path"].tolist()
        self.masks = rows["mask"].tolist()
        self.y = rows["dr"].to_numpy().astype(np.int64)
        self.ann = rows["ann_bits"].to_numpy().astype(np.int64)
        self.calls = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        self.calls += 1
        rng = np.random.default_rng([torch.initial_seed() % (2 ** 31), i, self.calls])
        base = self.roots[self.root[i]]
        img = D.load_rgb(base / self.paths[i], self.size)
        mask = load_mask7(base / self.masks[i], self.size) if self.kind == "seg" else None
        x, mask = D.augment(img, mask, rng) if self.aug else (img.astype(np.float32) / 255.0, mask)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        if self.kind == "grade":
            return x, int(self.y[i])
        return x, torch.from_numpy(unpack7(np.ascontiguousarray(mask))), bits_to_vec(int(self.ann[i]) & self.chan_mask)


class EvalSet7(torch.utils.data.Dataset):
    def __init__(self, roots, rows, size, mask2=False):
        self.roots, self.size, self.use2 = roots, size, mask2
        self.root, self.paths = rows["root"].tolist(), rows["path"].tolist()
        self.masks, self.masks2 = rows["mask"].tolist(), rows["mask2"].tolist()
        self.ann = rows["ann_bits"].to_numpy().astype(np.int64)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        base = self.roots[self.root[i]]
        x = torch.from_numpy(D.load_rgb(base / self.paths[i], self.size).astype(np.float32).transpose(2, 0, 1) / 255.0)
        z = torch.zeros(7, self.size, self.size, dtype=torch.uint8)
        gt = torch.from_numpy(unpack7(load_mask7(base / self.masks[i], self.size))) if self.masks[i] else z
        gt2 = torch.from_numpy(unpack7(load_mask7(base / self.masks2[i], self.size))) if (self.use2 and self.masks2[i]) else z
        return x, gt, bits_to_vec(self.ann[i]), gt2


class Dec(nn.Module):
    def __init__(self):
        super().__init__()
        self.u4, self.d4 = nn.ConvTranspose2d(512, 256, 2, 2), P._block(512, 256)
        self.u3, self.d3 = nn.ConvTranspose2d(256, 128, 2, 2), P._block(256, 128)
        self.u2, self.d2 = nn.ConvTranspose2d(128, 64, 2, 2), P._block(128, 64)
        self.u1, self.d1 = nn.ConvTranspose2d(64, 64, 2, 2), P._block(128, 64)
        self.uf, self.df = nn.ConvTranspose2d(64, 32, 2, 2), P._block(32, 32)

    def forward(self, l1, l2, l3, l4, s1):
        d4 = self.d4(torch.cat([self.u4(l4), l3], 1))
        d3 = self.d3(torch.cat([self.u3(d4), l2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), l1], 1))
        d1 = self.d1(torch.cat([self.u1(d2), s1], 1))
        return self.df(self.uf(d1))


class DRNet3(P.R34UNet):
    def __init__(self, sep_dec=False):
        super().__init__()
        del self.head
        self.sep_dec = sep_dec
        self.head_seg = nn.ModuleList([nn.Conv2d(32, 1, 1) for _ in range(7)])
        self.head_grade = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 4))
        if sep_dec:
            self.decl = Dec()

    def _main_decode(self, l1, l2, l3, l4, s1):
        d4 = self.d4(torch.cat([self.u4(l4), l3], 1))
        d3 = self.d3(torch.cat([self.u3(d4), l2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), l1], 1))
        d1 = self.d1(torch.cat([self.u1(d2), s1], 1))
        return self.df(self.uf(d1))

    def forward(self, x, seg_channels=(0, 1, 2, 3, 4, 5, 6), grade=True, seg=None):
        if seg is False:
            seg_channels = ()
        H, W = x.shape[-2:]
        x = F.pad(x, (0, (32 - W % 32) % 32, 0, (32 - H % 32) % 32))
        x = (x - self.px_mean) / self.px_std
        s1 = F.relu(self.bn1(self.conv1(x)))
        l1 = self.layer1(self.maxpool(s1))
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        seg_logits = None
        chs = tuple(seg_channels or ())
        if chs:
            need_les = any(c in LESC for c in chs)
            need_main = any((c in ANATC) or (c in LESC and not self.sep_dec) for c in chs)
            fa = self._main_decode(l1, l2, l3, l4, s1) if need_main else None
            fl = self.decl(l1, l2, l3, l4, s1) if (self.sep_dec and need_les) else fa
            outs = []
            for c in range(7):
                if c in chs:
                    outs.append(self.head_seg[c](fl if c in LESC else fa))
                else:
                    outs.append(torch.zeros_like(x[:, :1]))
            seg_logits = torch.cat(outs, 1)[..., :H, :W]
        grade_logits = self.head_grade(l4.mean((2, 3))) if grade else None
        return seg_logits, grade_logits


def make_model3(arm, device):
    m = DRNet3(sep_dec=ARMS3[arm]["sep_dec"])
    P._load_r34_encoder(m)
    return m.to(device)


def seg_loss7(logits, gt, ann, w):
    lg, y, a = logits.float(), gt.float(), ann.float()
    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none").mean((2, 3))
    p = torch.sigmoid(lg)
    num = (a * (p * y).sum((2, 3))).sum(0)
    den = (a * (p.sum((2, 3)) + y.sum((2, 3)))).sum(0)
    n = a.sum(0)
    loss_c = (a * bce).sum(0) / n.clamp(min=1) + (1 - (2 * num + 1) / (den + 1))
    has = n > 0
    if not bool(has.any()):
        return lg.sum() * 0.0
    wt = w.to(lg.device)[has]
    return (loss_c[has] * wt).sum() / wt.sum()


def group_of(key):
    if key.startswith("head_grade."):
        return ("grade",)
    if key.startswith("head_seg."):
        return ("seg", int(key.split(".")[1]))
    if key.startswith("decl."):
        return ("decl",)
    if key.split(".")[0] in DEC_NAMES:
        return ("dec",)
    return ("enc",)


def client_channels(arm):
    spec = ARMS3[arm]
    mask = mask_bits(spec["channels"])
    return {h: {c for c in range(7) if (HOSP3[h]["seg"] & mask) >> c & 1} for h in spec["members"]}


def trainers(arm):
    spec, eff = ARMS3[arm], client_channels(arm)
    members = list(spec["members"])
    t = {("enc",): members, ("grade",): [h for h in members if HOSP3[h]["grade"] and spec["grade"]]}
    les = [h for h in members if eff[h] & set(LESC)]
    anat = [h for h in members if eff[h] & set(ANATC)]
    any_seg = [h for h in members if eff[h]]
    t[("decl",)] = les if spec["sep_dec"] else []
    t[("dec",)] = (anat if spec["sep_dec"] else any_seg)
    for c in range(7):
        t[("seg", c)] = [h for h in members if c in eff[h]]
    return t


def aggregate3(shared, sds, tr):
    out = {}
    for k, v in shared.items():
        clients = tr.get(group_of(k), [])
        out[k] = torch.stack([sds[c][k].float() for c in clients]).mean(0).to(v.dtype) if clients else v
    return out


def bn_for3(local, members, h):
    if h in local:
        return local[h]
    out = {}
    for k in next(iter(local.values())):
        vals = [local[c][k] for c in members]
        out[k] = vals[0] if k.endswith("num_batches_tracked") else torch.stack([v.float() for v in vals]).mean(0).to(vals[0].dtype)
    return out


def fed_train3(arm, roots, sets, seed, device, cfg, state_path, log=print):
    spec = ARMS3[arm]
    members = list(spec["members"])
    eff = client_channels(arm)
    tr = trainers(arm)
    chan_mask = mask_bits(spec["channels"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model3(arm, device)
    bn_keys = P.bn_key_set(model)
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    shared = {k: v for k, v in init.items() if k not in bn_keys}
    local = {h: {k: init[k].clone() for k in bn_keys} for h in members}
    start = 1
    state_path = Path(state_path)
    if state_path.exists():
        ck = torch.load(state_path, map_location=device, weights_only=True)
        shared, local, start = ck["shared"], ck["local"], ck["round"] + 1
        log(f"[{arm} s{seed}] RESUMING after round {ck['round']}")
    R, E, size = cfg["rounds"], cfg["local_steps"], cfg["size"]
    cd = client_data3(sets)
    tg = {h: bool(HOSP3[h]["grade"] and spec["grade"]) for h in members}
    ts = {h: bool(eff[h]) for h in members}
    w = torch.tensor(cfg["chan_w"], dtype=torch.float32)
    loaders = {}
    for i, h in enumerate(members):
        if tg[h]:
            rows = cd[h]["grade"]
            loaders[(h, "g")] = D.infinite_loader(TrainSet7(roots, rows, "grade", size), cfg["bs_grade"], D.grade_weights(rows["dr"].to_numpy().astype(np.int64)), cfg["workers"], seed * 10 + i, R * E)
        if ts[h]:
            rows = cd[h]["seg"]
            loaders[(h, "s")] = D.infinite_loader(TrainSet7(roots, rows, "seg", size, chan_mask), cfg["bs_seg"], np.ones(len(rows)), cfg["workers"], seed * 10 + i + 5, R * E)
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
                    loss = loss + seg_loss7(seg_lg[bg:], gl, al, w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                losses.append(float(loss.detach()))
            sds[h] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            local[h] = {k: sds[h][k] for k in bn_keys}
        shared = aggregate3(shared, sds, tr)
        del sds
        el = time.time() - t0
        done = r - start + 1
        log(f"[{arm} s{seed}] round {r}/{R} mean loss {np.mean(losses):.4f}, {el / done:.0f} s/round, eta {(R - r) * el / done / 60:.1f} min")
        if r % 2 == 0 or r == R:
            tmp = state_path.with_suffix(".tmp")
            torch.save(dict(shared=shared, local=local, round=r), tmp)
            tmp.replace(state_path)
    del loaders
    return dict(shared=shared, local=local, members=members)


def dice_batch(pb, g):
    inter = (pb & g).sum((2, 3)).float()
    s = pb.sum((2, 3)).float() + g.sum((2, 3)).float()
    return torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(s))


@torch.no_grad()
def eval_seg(model, roots, rows, device, cfg, channels, mask2=False):
    model.eval()
    ds = EvalSet7(roots, rows, cfg["size"], mask2)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["eval_seg_bs"], num_workers=cfg["eval_workers"], shuffle=False)
    n = len(ds)
    ch = tuple(sorted(channels))
    dice, dice2 = np.full((n, 7), np.nan), np.full((n, 7), np.nan)
    hist = {c: D.APHist(cfg["bins"], device) for c in ch}
    i0 = 0
    for x, gt, ann, gt2 in dl:
        b = len(x)
        with D._autocast(device, cfg["amp"]):
            seg, _ = model(x.to(device), seg_channels=ch, grade=False)
        p = torch.sigmoid(seg.float())
        pb = p > 0.5
        gt, gt2, ann = gt.to(device).bool(), gt2.to(device).bool(), ann.to(device)
        d1, d2 = dice_batch(pb, gt), dice_batch(pb, gt2)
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


def evaluate_f3(arm, st, roots, sets, device, cfg):
    spec = ARMS3[arm]
    model = DRNet3(sep_dec=spec["sep_dec"]).to(device)
    members, memo, out = st["members"], {}, {}
    def load(h):
        model.load_state_dict({**st["shared"], **bn_for3(st["local"], members, h)})
    if spec["grade"]:
        for name, h in EVAL_GRADE3:
            eff = h if h in members else "avg"
            if ("g", name, eff) not in memo:
                load(eff)
                memo[("g", name, eff)] = D.predict_grade(model, roots["dr"], sets[name], device, cfg)
            out[f"g|{name}|{h}"] = memo[("g", name, eff)]
    for name, h in EVAL_SEG3:
        chs = tuple(c for c in SET_CH[name] if c in spec["channels"])
        if not chs:
            continue
        eff = h if h in members else "avg"
        if ("s", name, eff) not in memo:
            load(eff)
            memo[("s", name, eff)] = eval_seg(model, roots, sets[name], device, cfg, chs, mask2=(name == "papila_test"))
        r = memo[("s", name, eff)]
        out[f"sd|{name}|{h}"], out[f"sd2|{name}|{h}"], out[f"sa|{name}|{h}"] = r["dice"], r["dice2"], r["ap"]
    return out


def run_f3(roots, device, work_dir, cfg=CFG3, arms=tuple(ARMS3), log=print):
    work = Path(work_dir)
    for sub in ("eval", "state"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    _, M = load_all(roots["dr"], roots["anat"])
    sets = split_sets3(M)
    for seed in cfg["seeds"]:
        for arm in arms:
            f = work / "eval" / f"{arm}_s{seed}.npz"
            if f.exists():
                log(f"[{arm} s{seed}] done already")
                continue
            st = fed_train3(arm, roots, sets, seed, device, cfg, work / "state" / f"{arm}_s{seed}.pt", log=log)
            res = evaluate_f3(arm, st, roots, sets, device, cfg)
            np.savez(f, **res)
            log(f"[{arm} s{seed}] evaluated {len(res)} result arrays")
            del st
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return work


def collect_f3(work_dir, arms, seeds):
    out = {}
    for arm in arms:
        for s in seeds:
            f = Path(work_dir) / "eval" / f"{arm}_s{s}.npz"
            if f.exists():
                out.setdefault(arm, {})[s] = dict(np.load(f))
    return out


def boot_mean_diff(a, b, groups, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b, g = a[keep], b[keep], np.asarray(groups)[keep]
    uniq = np.unique(g)
    idx = None if len(uniq) == len(a) else {u: np.nonzero(g == u)[0] for u in uniq}
    d = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, len(a), len(a)) if idx is None else np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq))])
        d[i] = a[j].mean() - b[j].mean()
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def summarize_f3(work_dir, M, cfg=CFG3, gate=GATE3, log=print):
    sets = split_sets3(M)
    R = collect_f3(work_dir, list(ARMS3), cfg["seeds"])
    need = [a for a in ARMS3 if a not in R]
    if need:
        raise RuntimeError(f"missing results for arms {need}")
    y = {n: sets[n]["dr"].to_numpy().astype(np.int64) for n in ("ddr_valid", "ddr_test", "idrid_test", "deepdrid")}
    grp = {n: sets[n]["group"].to_numpy() for n in list(y) + ["chaksu_test", "fives_test", "papila_test"]}
    def pred(a, name, h):
        return D.grade_from_probs(np.mean([R[a][s][f"g|{name}|{h}"] for s in R[a]], 0))
    def kap(a, name, h):
        return D.qwk(y[name], pred(a, name, h))
    def lap(a, name, h):
        return float(np.nanmean(np.mean([R[a][s][f"sa|{name}|{h}"][:4] for s in R[a]], 0)))
    def img_dice(a, name, h, chs, key="sd"):
        arr = np.mean([R[a][s][f"{key}|{name}|{h}"][:, list(chs)] for s in R[a]], 0)
        return np.nanmean(arr, 1)
    def papila(a, h="avg"):
        return 0.5 * (img_dice(a, "papila_test", h, (4, 5), "sd") + img_dice(a, "papila_test", h, (4, 5), "sd2"))
    out = {}
    dc_valid = {a: float(np.nanmean(img_dice(a, "chaksu_valid", "E", (4, 5)))) for a in ("K_DC", "LOC_E")}
    bdc = max(dc_valid, key=dc_valid.get)
    base = dict(grade="K_GR", lesion="K_LES", dc=bdc, vessel="LOC_D")
    out["baselines"] = base
    out["V"] = dict(grade_kappa=kap("K_GR", "ddr_test", "C"), lesion_ap=lap("K_LES", "lesion_ddr_test", "B"), dc_dice=float(np.nanmean(img_dice(bdc, "chaksu_test", "E", (4, 5)))),
                    vessel_dice=float(np.nanmean(img_dice("LOC_D", "fives_test", "D", (6,)))))
    out["V"]["passed"] = bool(out["V"]["grade_kappa"] >= gate["v_grade"] and out["V"]["lesion_ap"] >= gate["v_lesion"] and out["V"]["dc_dice"] >= gate["v_dc"] and out["V"]["vessel_dice"] >= gate["v_ves"])
    def val_score(a):
        return ((kap(a, "ddr_valid", "C") - kap("K_GR", "ddr_valid", "C")) + (lap(a, "lesion_valid", "B") - lap("K_LES", "lesion_valid", "B"))
                + float(np.nanmean(img_dice(a, "chaksu_valid", "E", (4, 5))) - np.nanmean(img_dice(bdc, "chaksu_valid", "E", (4, 5))))
                + float(np.nanmean(img_dice(a, "fives_valid", "D", (6,))) - np.nanmean(img_dice("LOC_D", "fives_valid", "D", (6,)))))
    chosen = max(("LSF0", "LSF0D"), key=val_score)
    out["chosen_arm"] = chosen
    out["val_scores"] = {a: val_score(a) for a in ("LSF0", "LSF0D")}
    g1 = {}
    d = D.paired_kappa_diff(y["ddr_test"], pred(chosen, "ddr_test", "C"), pred("K_GR", "ddr_test", "C"), grp["ddr_test"], cfg["boot"])
    g1["grade"] = dict(diff=d[0], lo=d[1], hi=d[2], passed=bool(d[0] >= gate["ni"] and d[1] >= gate["ni_lo"]))
    dl = lap(chosen, "lesion_ddr_test", "B") - lap("K_LES", "lesion_ddr_test", "B")
    g1["lesion"] = dict(diff=dl, passed=bool(dl >= gate["ni_ap"]))
    for task, name, h, chs, b in (("disc_cup", "chaksu_test", "E", (4, 5), bdc), ("vessel", "fives_test", "D", (6,), "LOC_D")):
        dd = boot_mean_diff(img_dice(chosen, name, h, chs), img_dice(b, name, h, chs), grp[name], cfg["boot"])
        g1[task] = dict(diff=dd[0], lo=dd[1], hi=dd[2], passed=bool(dd[0] >= gate["ni"] and dd[1] >= gate["ni_lo"]))
    out["G1"] = g1
    out["G1_n_passed"] = int(sum(v["passed"] for v in g1.values()))
    les_c, les_b = lap(chosen, "lesion_ddr_test", "C"), lap(chosen, "lesion_ddr_test", "B")
    gr_b, gr_c = kap(chosen, "ddr_test", "B"), kap(chosen, "ddr_test", "C")
    out["G2"] = dict(lesion_at_C=les_c, lesion_at_B=les_b, grade_at_B=gr_b, grade_at_C=gr_c, passed=bool(les_c >= gate["cap"] * les_b and gr_b >= gate["cap"] * gr_c))
    out["G3"] = dict(diff=g1["grade"]["diff"], lo=g1["grade"]["lo"], hi=g1["grade"]["hi"], passed=bool(g1["grade"]["diff"] >= gate["benefit"] and g1["grade"]["lo"] > 0))
    u = D.paired_kappa_diff(y["deepdrid"], pred(chosen, "deepdrid", "avg"), pred("K_GR", "deepdrid", "avg"), grp["deepdrid"], cfg["boot"])
    pp = boot_mean_diff(papila(chosen), papila(bdc), grp["papila_test"], cfg["boot"])
    out["U"] = dict(deepdrid=dict(diff=u[0], lo=u[1], hi=u[2], passed=bool(u[1] >= gate["u_grade"])), papila=dict(diff=pp[0], lo=pp[1], hi=pp[2], passed=bool(pp[1] >= gate["u_papila"])))
    out["U"]["passed"] = bool(out["U"]["deepdrid"]["passed"] and out["U"]["papila"]["passed"])
    other = "LSF0" if chosen == "LSF0D" else "LSF0D"
    out["I_separate_decoder_minus_shared"] = dict(
        grade=D.paired_kappa_diff(y["ddr_test"], pred("LSF0D", "ddr_test", "C"), pred("LSF0", "ddr_test", "C"), grp["ddr_test"], cfg["boot"]),
        lesion_ap=lap("LSF0D", "lesion_ddr_test", "B") - lap("LSF0", "lesion_ddr_test", "B"),
        disc_cup=boot_mean_diff(img_dice("LSF0D", "chaksu_test", "E", (4, 5)), img_dice("LSF0", "chaksu_test", "E", (4, 5)), grp["chaksu_test"], cfg["boot"]),
        vessel=boot_mean_diff(img_dice("LSF0D", "fives_test", "D", (6,)), img_dice("LSF0", "fives_test", "D", (6,)), grp["fives_test"], cfg["boot"]))
    out["I_table"] = {a: dict(grade_ddr=(kap(a, "ddr_test", "C") if "g|ddr_test|C" in R[a][cfg["seeds"][0]] else None),
                              lesion_ap=(lap(a, "lesion_ddr_test", "B") if "sa|lesion_ddr_test|B" in R[a][cfg["seeds"][0]] else None),
                              disc_cup=(float(np.nanmean(img_dice(a, "chaksu_test", "E", (4, 5)))) if "sd|chaksu_test|E" in R[a][cfg["seeds"][0]] else None),
                              vessel=(float(np.nanmean(img_dice(a, "fives_test", "D", (6,)))) if "sd|fives_test|D" in R[a][cfg["seeds"][0]] else None)) for a in ARMS3}
    names = {"grade": "grading", "lesion": "lesion maps", "disc_cup": "disc and cup maps", "vessel": "vessel maps"}
    lost = [names[k] for k, v in g1.items() if not v["passed"]]
    if not out["V"]["passed"]:
        v = "INVALID: a baseline does not learn well enough (V failed)"
    elif not out["G2"]["passed"]:
        v = "STOP: the model does not give the missing outputs at hospitals that lack those labels (G2 failed)"
    elif out["G1_n_passed"] == 4:
        v = "GO (full claim): non-inferior on all four tasks, capable, and better grading" if (out["G3"]["passed"] and out["U"]["passed"]) else "GO (weaker claim only): non-inferior on all four tasks and capable, but no clear grading benefit or unseen-hospital check failed"
    elif out["G1_n_passed"] == 3:
        v = "GO (with a cost): loses accuracy on " + ", ".join(lost)
    else:
        v = "STOP: loses accuracy on " + ", ".join(lost)
    out["verdict"] = v
    log(json.dumps(out, indent=1, default=float))
    log("VERDICT: " + v)
    return out


def synthetic_anat_cache(root, n=8, size=96, seed=1):
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    def add(uid, source, split, role, bits, two=False):
        cv2.imwrite(str(root / "images" / f"{uid}.jpg"), (rng.random((size, size, 3)) * 255).astype(np.uint8))
        m = np.zeros((size, size), np.uint8)
        m2 = np.zeros_like(m)
        for b in range(7):
            if (bits >> b) & 1:
                r0, c0 = rng.integers(0, size - 24, 2)
                m[r0:r0 + 16, c0:c0 + 16] |= 1 << b
                m2[r0 + 2:r0 + 18, c0 + 2:c0 + 18] |= 1 << b
        cv2.imwrite(str(root / "masks" / f"{uid}.png"), m)
        if two:
            cv2.imwrite(str(root / "masks" / f"{uid}_e2.png"), m2)
        rows.append(dict(uid=uid, source=source, split=split, role=role, name=uid, camera=source, group=f"{source}_{split}_{len(rows) // 2}", ann_bits=bits, path=f"images/{uid}.jpg",
                         mask=f"masks/{uid}.png", mask2=f"masks/{uid}_e2.png" if two else "", dr=-1, dme=-1, excluded=""))
    for i in range(n):
        for sp in ("train", "valid", "test"):
            add(f"fives__{sp}__{i}", "fives", sp, "anat", 1 << 6)
            add(f"chaksu__{sp}__{i}", "chaksu", sp, "anat", (1 << 4) | (1 << 5))
        add(f"papila__test__{i}", "papila", "test", "external", (1 << 4) | (1 << 5), two=True)
    pd.DataFrame(rows).to_csv(root / "meta.csv", index=False)
    return root


def smoke_f3(work_dir, device, log=print):
    work = Path(work_dir)
    dr = D.synthetic_cache(work / "fake_dr", n=8)
    an = synthetic_anat_cache(work / "fake_anat", n=8)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        cfg = dict(CFG3, size=64, rounds=2, local_steps=2, bs_grade=4, bs_seg=2, workers=0, eval_workers=0, eval_bs=4, eval_seg_bs=2, seeds=(0,), boot=30, amp=False, bins=256)
        roots = {"dr": dr, "anat": an}
        run_f3(roots, device, work / "smoke_run", cfg, log=log)
        _, M = load_all(dr, an)
        return summarize_f3(work / "smoke_run", M, cfg, GATE3, log=log)
    finally:
        P.R34_WEIGHTS = saved
