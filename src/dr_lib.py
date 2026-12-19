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

import pilot_lib as P

cv2.setNumThreads(1)
LES = ("MA", "HE", "EX", "SE", "OD")
ARMS = {
    "P0": dict(seg=False, grade=True, lgp=False, c3=False),
    "P1": dict(seg=True, grade=True, lgp=False, c3=False),
    "P2": dict(seg=True, grade=True, lgp=True, c3=False),
    "P3": dict(seg=True, grade=True, lgp=True, c3=True),
    "L": dict(seg=True, grade=False, lgp=False, c3=False),
}
CFG = dict(size=768, steps=5000, bs_grade=8, bs_lesion=4, lr=3e-4, wd=1e-4, warm=200, amp=True, workers=6, eval_workers=4, eval_bs=16,
           seeds=(42, 123, 2026), c3_w=0.1, boot=2000, bins=4096, log_every=100)
GATE = dict(p0_kappa=0.60, l_aupr=0.30, h=0.02, u=-0.02, n=-0.02)
GRADE_SETS = ("ddr_valid", "ddr_test", "idrid_test", "deepdrid")
LESION_SETS = ("ddr_test", "idrid_test")


def load_meta(root):
    m = pd.read_csv(Path(root) / "meta.csv")
    m["excluded"] = m["excluded"].fillna("")
    return m[m.excluded == ""].reset_index(drop=True)


def split_sets(m):
    g = m[m.role == "grade"]
    les = m[m.role == "lesion"]
    return dict(
        grade_train=g[g.split == "train"], ddr_valid=g[(g.source == "ddr") & (g.split == "valid")], ddr_test=g[(g.source == "ddr") & (g.split == "test")],
        idrid_test=g[(g.source == "idrid") & (g.split == "test")], deepdrid=m[m.role == "external"],
        lesion_train=les[les.split == "train"], lesion_valid=les[(les.source == "ddr") & (les.split == "valid")],
        lesion_ddr_test=les[(les.source == "ddr") & (les.split == "test")], lesion_idrid_test=les[(les.source == "idrid") & (les.split == "test")])


def load_rgb(path, size):
    im = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return im if im.shape[0] == size else cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def load_mask(path, size):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m.shape[0] == size:
        return m
    out = np.zeros((size, size), np.uint8)
    for b in range(5):
        r = cv2.resize(((m >> b) & 1).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        out |= ((r > 0) if b == 0 else (r >= 0.25)).astype(np.uint8) << b
    return out


def unpack(m):
    return np.stack([(m >> b) & 1 for b in range(5)]).astype(np.uint8)


def augment(img, mask, rng):
    s = img.shape[0]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        mask = None if mask is None else mask[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1]
        mask = None if mask is None else mask[::-1]
    M = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(-25, 25), rng.uniform(0.9, 1.1))
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
    if mask is not None:
        mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (s, s), flags=cv2.INTER_NEAREST, borderValue=0)
    x = np.clip(img.astype(np.float32) / 255.0, 0, 1) ** rng.uniform(0.8, 1.25)
    x = np.clip(x * rng.uniform(0.8, 1.2) + rng.uniform(-0.08, 0.08), 0, 1)
    return x, mask


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, root, rows, kind, size, aug=True):
        self.root, self.size, self.kind, self.aug = Path(root), size, kind, aug
        self.paths = rows["path"].tolist()
        self.masks = rows["mask"].fillna("").tolist()
        self.y = rows["dr"].to_numpy().astype(np.int64)
        self.ann = rows["ann_bits"].to_numpy().astype(np.int64)
        self.calls = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        self.calls += 1
        rng = np.random.default_rng([torch.initial_seed() % (2 ** 31), i, self.calls])
        img = load_rgb(self.root / self.paths[i], self.size)
        mask = load_mask(self.root / self.masks[i], self.size) if self.kind == "lesion" else None
        x, mask = augment(img, mask, rng) if self.aug else (img.astype(np.float32) / 255.0, mask)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        if self.kind == "grade":
            return x, int(self.y[i])
        ann = torch.tensor([(self.ann[i] >> b) & 1 for b in range(5)], dtype=torch.bool)
        return x, torch.from_numpy(unpack(np.ascontiguousarray(mask))), ann


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, root, rows, size):
        self.root, self.size, self.paths = Path(root), size, rows["path"].tolist()
        self.masks = rows["mask"].fillna("").tolist()
        self.ann = rows["ann_bits"].to_numpy().astype(np.int64)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(load_rgb(self.root / self.paths[i], self.size).astype(np.float32).transpose(2, 0, 1) / 255.0)
        if self.masks[i]:
            return x, torch.from_numpy(unpack(load_mask(self.root / self.masks[i], self.size))), torch.tensor([(self.ann[i] >> b) & 1 for b in range(5)], dtype=torch.bool)
        return x, torch.zeros(5, 1, 1, dtype=torch.uint8), torch.zeros(5, dtype=torch.bool)


def infinite_loader(ds, bs, weights, workers, seed, n_batches):
    gen = torch.Generator()
    gen.manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=bs * (n_batches + 2), replacement=True, generator=gen)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=workers, drop_last=True, pin_memory=torch.cuda.is_available(),
                                     persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)
    return iter(dl)


def grade_weights(y):
    cnt = np.bincount(y, minlength=5).astype(np.float64)
    return (1.0 / np.sqrt(np.maximum(cnt, 1.0)))[y]


class DRNet(P.R34UNet):
    def __init__(self, lgp=False):
        super().__init__()
        self.head = nn.Conv2d(32, 5, 1)
        self.lgp = lgp
        fdim = 512 + (4 * 512 + 12 if lgp else 0)
        self.head_grade = nn.Sequential(nn.Dropout(0.2), nn.Linear(fdim, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 4))

    def forward(self, x, seg=True, grade=True):
        H, W = x.shape[-2:]
        x = F.pad(x, (0, (32 - W % 32) % 32, 0, (32 - H % 32) % 32))
        x = (x - self.px_mean) / self.px_std
        s1 = F.relu(self.bn1(self.conv1(x)))
        l1 = self.layer1(self.maxpool(s1))
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        seg_logits = None
        if seg or self.lgp:
            d4 = self.d4(torch.cat([self.u4(l4), l3], 1))
            d3 = self.d3(torch.cat([self.u3(d4), l2], 1))
            d2 = self.d2(torch.cat([self.u2(d3), l1], 1))
            d1 = self.d1(torch.cat([self.u1(d2), s1], 1))
            seg_logits = self.head(self.df(self.uf(d1)))[..., :H, :W]
        grade_logits = None
        if grade:
            g = l4.mean((2, 3))
            if self.lgp:
                p = torch.sigmoid(seg_logits[:, :4].float()).detach()
                pm = F.adaptive_max_pool2d(p, l4.shape[-2:])
                w = pm / (pm.sum((2, 3), keepdim=True) + 1e-6)
                f4 = torch.einsum("bchw,bkhw->bck", w, l4.float()).flatten(1)
                stats = torch.log1p(100.0 * torch.cat([p.mean((2, 3)), p.amax((2, 3)), (p > 0.5).float().mean((2, 3))], 1))
                g = torch.cat([g.float(), f4, stats], 1)
            grade_logits = self.head_grade(g)
        return seg_logits, grade_logits


def make_model(arm, device):
    m = DRNet(lgp=ARMS[arm]["lgp"])
    P._load_r34_encoder(m)
    return m.to(device)


def ordinal_bce(logits, y):
    t = (y[:, None] > torch.arange(4, device=y.device)[None]).float()
    return F.binary_cross_entropy_with_logits(logits.float(), t)


def seg_loss(logits, gt, ann):
    lg, y, a = logits.float(), gt.float(), ann.float()
    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none").mean((2, 3))
    p = torch.sigmoid(lg)
    num = (a * (p * y).sum((2, 3))).sum(0)
    den = (a * (p.sum((2, 3)) + y.sum((2, 3)))).sum(0)
    n = a.sum(0)
    loss_c = (a * bce).sum(0) / n.clamp(min=1) + (1 - (2 * num + 1) / (den + 1))
    has = n > 0
    return loss_c[has].mean() if bool(has.any()) else lg.sum() * 0.0


def c3_loss(seg_logits, y):
    pm = torch.sigmoid(seg_logits[:, :4].float()).amax((2, 3)).clamp(1e-6, 1 - 1e-6)
    neg = -torch.log(1 - pm).mean(1)
    pos = -torch.log(1 - torch.prod(1 - pm, 1))
    return torch.where(y == 0, neg, pos).mean()


def grade_from_probs(probs):
    return (np.asarray(probs) > 0.5).sum(1).astype(np.int64)


def _autocast(device, amp):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(amp) and device.type == "cuda")


def train_arm(arm, root, sets, seed, device, cfg, log=print, ckpt=None):
    spec = ARMS[arm]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(arm, device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(cfg["warm"], 1)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    size = cfg["size"]
    gi = li = None
    if spec["grade"]:
        rows = sets["grade_train"]
        gi = infinite_loader(TrainSet(root, rows, "grade", size), cfg["bs_grade"], grade_weights(rows["dr"].to_numpy().astype(np.int64)), cfg["workers"], seed, steps)
    if spec["seg"]:
        rows = sets["lesion_train"]
        li = infinite_loader(TrainSet(root, rows, "lesion", size), cfg["bs_lesion"], np.ones(len(rows)), cfg["workers"], seed + 1, steps)
    t0 = time.time()
    for step in range(steps):
        xs, bg = [], 0
        if gi is not None:
            xg, yg = next(gi)
            xs.append(xg)
            bg = len(xg)
            yg = yg.to(device)
        if li is not None:
            xl, ml, al = next(li)
            xs.append(xl)
            ml, al = ml.to(device), al.to(device)
        x = torch.cat(xs).to(device, non_blocking=True)
        with _autocast(device, cfg["amp"]):
            seg_lg, gr_lg = model(x, seg=spec["seg"], grade=spec["grade"])
        loss = x.sum() * 0.0
        if spec["grade"]:
            loss = loss + ordinal_bce(gr_lg[:bg], yg)
        if spec["seg"]:
            loss = loss + seg_loss(seg_lg[bg:], ml, al)
        if spec["c3"]:
            loss = loss + cfg["c3_w"] * c3_loss(seg_lg[:bg], yg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if (step + 1) % cfg["log_every"] == 0 or step + 1 == steps:
            el = time.time() - t0
            log(f"[{arm} s{seed}] step {step + 1}/{steps} loss {float(loss):.4f} {(step + 1) / el:.2f} it/s, eta {(steps - step - 1) / ((step + 1) / el) / 60:.1f} min")
    del gi, li
    if ckpt:
        torch.save(model.state_dict(), ckpt)
    return model


class APHist:
    def __init__(self, bins, device):
        self.bins = bins
        self.pos = torch.zeros(bins, dtype=torch.float64, device=device)
        self.neg = torch.zeros(bins, dtype=torch.float64, device=device)

    def add(self, p, g):
        idx = (p.float().clamp(0, 1) * (self.bins - 1)).round().long().reshape(-1)
        g = g.reshape(-1).bool()
        self.pos += torch.bincount(idx[g], minlength=self.bins).double()
        self.neg += torch.bincount(idx[~g], minlength=self.bins).double()

    def ap(self):
        pos, neg = self.pos.flip(0).cumsum(0), self.neg.flip(0).cumsum(0)
        total = float(pos[-1])
        if total == 0:
            return float("nan")
        prec = pos / (pos + neg).clamp(min=1)
        rec = pos / total
        drec = rec - torch.cat([torch.zeros(1, dtype=rec.dtype, device=rec.device), rec[:-1]])
        return float((prec * drec).sum())


@torch.no_grad()
def predict_grade(model, root, rows, device, cfg):
    model.eval()
    dl = torch.utils.data.DataLoader(EvalSet(root, rows, cfg["size"]), batch_size=cfg["eval_bs"], num_workers=cfg["eval_workers"], shuffle=False)
    out = []
    for x, _, _ in dl:
        with _autocast(device, cfg["amp"]):
            _, lg = model(x.to(device), seg=False, grade=True)
        out.append(torch.sigmoid(lg.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4))


@torch.no_grad()
def lesion_ap(model, root, rows, device, cfg):
    model.eval()
    dl = torch.utils.data.DataLoader(EvalSet(root, rows, cfg["size"]), batch_size=max(cfg["eval_bs"] // 4, 1), num_workers=cfg["eval_workers"], shuffle=False)
    hist = [APHist(cfg["bins"], device) for _ in range(5)]
    for x, gt, ann in dl:
        with _autocast(device, cfg["amp"]):
            seg, _ = model(x.to(device), seg=True, grade=False)
        p = torch.sigmoid(seg.float())
        gt, ann = gt.to(device), ann.to(device)
        for c in range(5):
            sel = ann[:, c]
            if bool(sel.any()):
                hist[c].add(p[sel, c], gt[sel, c])
    return np.array([h.ap() for h in hist])


def evaluate_arm(model, arm, root, sets, device, cfg):
    spec, out = ARMS[arm], {}
    if spec["grade"]:
        for name in GRADE_SETS:
            out[f"probs_{name}"] = predict_grade(model, root, sets[name], device, cfg)
    if spec["seg"]:
        out["ap_ddr_test"] = lesion_ap(model, root, sets["lesion_ddr_test"], device, cfg)
        out["ap_idrid_test"] = lesion_ap(model, root, sets["lesion_idrid_test"], device, cfg)
    return out


def run_pilot(root, device, work_dir, cfg=CFG, arms=("P0", "P1", "P2", "P3", "L"), log=print):
    work = Path(work_dir)
    (work / "eval").mkdir(parents=True, exist_ok=True)
    (work / "ckpt").mkdir(parents=True, exist_ok=True)
    sets = split_sets(load_meta(root))
    for seed in cfg["seeds"]:
        for arm in arms:
            f = work / "eval" / f"{arm}_s{seed}.npz"
            if f.exists():
                log(f"[{arm} s{seed}] done already")
                continue
            ck = work / "ckpt" / f"{arm}_s{seed}.pt"
            if ck.exists():
                model = make_model(arm, device)
                model.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            else:
                model = train_arm(arm, root, sets, seed, device, cfg, log=log, ckpt=ck)
            res = evaluate_arm(model, arm, root, sets, device, cfg)
            np.savez(f, **res)
            log(f"[{arm} s{seed}] evaluated: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in res.items()))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return work


def qwk(y, p, k=5):
    y, p = np.asarray(y, np.int64), np.asarray(p, np.int64)
    O = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(np.float64)
    W = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2 / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def paired_kappa_diff(y, pa, pb, groups, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    g = np.asarray(groups)
    point = qwk(y, pa) - qwk(y, pb)
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.nonzero(inv == i)[0] for i in range(len(uniq))] if len(uniq) < len(g) else None
    d = np.empty(n_boot)
    for b in range(n_boot):
        if members is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        d[b] = qwk(y[idx], pa[idx]) - qwk(y[idx], pb[idx])
    return point, float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))


def collect(work_dir, arms, seeds):
    out = {}
    for arm in arms:
        for s in seeds:
            f = Path(work_dir) / "eval" / f"{arm}_s{s}.npz"
            if f.exists():
                out.setdefault(arm, {})[s] = dict(np.load(f))
    return out


def summarize_pilot(work_dir, meta, cfg=CFG, gate=GATE, log=print):
    sets = split_sets(meta)
    R = collect(work_dir, list(ARMS), cfg["seeds"])
    need = [a for a in ("P0", "P1", "P2", "P3", "L") if a not in R]
    if need:
        raise RuntimeError(f"missing results for arms {need}")
    y = {n: sets[n]["dr"].to_numpy().astype(np.int64) for n in GRADE_SETS}
    grp = {n: sets[n]["group"].to_numpy() for n in GRADE_SETS}
    def avg_pred(arm, name):
        return grade_from_probs(np.mean([R[arm][s][f"probs_{name}"] for s in R[arm]], 0))
    def kap(arm, name):
        return qwk(y[name], avg_pred(arm, name))
    out = dict(kappa={a: {n: kap(a, n) for n in GRADE_SETS} for a in ("P0", "P1", "P2", "P3")})
    out["kappa_per_seed"] = {a: {n: [qwk(y[n], grade_from_probs(R[a][s][f"probs_{n}"])) for s in R[a]] for n in GRADE_SETS} for a in ("P0", "P1", "P2", "P3")}
    ap = {a: {n: np.nanmean([R[a][s][f"ap_{n}"][:4] for s in R[a]], 0) for n in LESION_SETS} for a in ("P1", "P2", "P3", "L")}
    out["lesion_ap"] = {a: {n: [float(v) for v in ap[a][n]] for n in LESION_SETS} for a in ap}
    out["per_class_recall"] = {a: {n: [float(np.mean(avg_pred(a, n)[y[n] == k] == k)) if (y[n] == k).any() else float("nan") for k in range(5)] for n in ("ddr_test", "deepdrid")} for a in ("P0", "P1", "P2", "P3")}
    p0_k = out["kappa"]["P0"]["ddr_test"]
    l_ap = float(np.nanmean(ap["L"]["ddr_test"]))
    out["V"] = dict(p0_kappa_ddr_test=p0_k, l_mean_ap_ddr_test=l_ap, passed=bool(p0_k >= gate["p0_kappa"] and l_ap >= gate["l_aupr"]))
    chosen = max(("P1", "P2", "P3"), key=lambda a: out["kappa"][a]["ddr_valid"])
    out["chosen_arm"] = chosen
    h = paired_kappa_diff(y["ddr_test"], avg_pred(chosen, "ddr_test"), avg_pred("P0", "ddr_test"), grp["ddr_test"], cfg["boot"])
    u = paired_kappa_diff(y["deepdrid"], avg_pred(chosen, "deepdrid"), avg_pred("P0", "deepdrid"), grp["deepdrid"], cfg["boot"])
    out["H"] = dict(diff=h[0], lo=h[1], hi=h[2], passed=bool(h[0] >= gate["h"] and h[1] > 0))
    out["U"] = dict(diff=u[0], lo=u[1], hi=u[2], passed=bool(u[1] >= gate["u"]), bonus=bool(u[0] >= gate["h"] and u[1] > 0))
    n_diff = float(np.nanmean(ap[chosen]["ddr_test"]) - l_ap)
    out["N"] = dict(diff=n_diff, passed=bool(n_diff >= gate["n"]))
    idr = paired_kappa_diff(y["idrid_test"], avg_pred(chosen, "idrid_test"), avg_pred("P0", "idrid_test"), grp["idrid_test"], cfg["boot"])
    out["I_idrid_test_diff"] = dict(diff=idr[0], lo=idr[1], hi=idr[2])
    if not out["V"]["passed"]:
        v = "INVALID: the baselines do not learn well enough (V failed)"
    elif not out["H"]["passed"]:
        v = "STOP: lesion supervision does not help DR grading against the strong encoder (H failed)"
    elif not (out["U"]["passed"] and out["N"]["passed"]):
        v = "GO (with a cost): H passed but U or N failed"
    else:
        v = "GO: H, U and N passed"
    out["verdict"] = v
    log(json.dumps(out, indent=1, default=float))
    log("VERDICT: " + v)
    return out


def synthetic_cache(root, n=12, size=96, seed=0):
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    def add(uid, source, split, role, dr, ann, mask):
        img = (rng.random((size, size, 3)) * 255).astype(np.uint8)
        cv2.imwrite(str(root / "images" / f"{uid}.jpg"), img)
        mp = ""
        if mask:
            m = np.zeros((size, size), np.uint8)
            for b in range(5):
                if (ann >> b) & 1:
                    r0, c0 = rng.integers(0, size - 12, 2)
                    m[r0:r0 + 8, c0:c0 + 8] |= 1 << b
            cv2.imwrite(str(root / "masks" / f"{uid}.png"), m)
            mp = f"masks/{uid}.png"
        rows.append(dict(uid=uid, source=source, split=split, role=role, name=uid, dr=dr, dme=-1, ann_bits=ann, group=uid, quality=-1, path=f"images/{uid}.jpg", mask=mp, excluded=""))
    for i in range(n):
        for sp in ("train", "valid", "test"):
            add(f"ddr_grade__{sp}__{i}", "ddr", sp, "grade", i % 5, 0, False)
            add(f"ddr_lesion__{sp}__{i}", "ddr", sp, "lesion", -1, 0b01111, True)
        add(f"idrid_grade__train__{i}", "idrid", "train", "grade", (i + 1) % 5, 0, False)
        add(f"idrid_grade__test__{i}", "idrid", "test", "grade", (i + 2) % 5, 0, False)
        add(f"idrid_lesion__train__{i}", "idrid", "train", "lesion", -1, 0b11111, True)
        add(f"idrid_lesion__test__{i}", "idrid", "test", "lesion", -1, 0b11111, True)
        add(f"deepdrid__eval__{i}", "deepdrid", "eval", "external", i % 5, 0, False)
    pd.DataFrame(rows).to_csv(root / "meta.csv", index=False)
    return root


def smoke_dr(work_dir, device, log=print):
    work = Path(work_dir)
    root = synthetic_cache(work / "fake_cache", n=10)
    saved = P.R34_WEIGHTS
    P.R34_WEIGHTS = None
    try:
        cfg = dict(CFG, size=64, steps=2, bs_grade=4, bs_lesion=2, workers=0, eval_workers=0, eval_bs=4, seeds=(0,), boot=30, warm=1, amp=False, bins=256, log_every=1)
        run_pilot(root, device, work / "smoke_run", cfg, log=log)
        return summarize_pilot(work / "smoke_run", load_meta(root), cfg, GATE, log=log)
    finally:
        P.R34_WEIGHTS = saved
