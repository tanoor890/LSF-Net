import copy
import csv
import gc
import json
import math
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

cv2.setNumThreads(1)
CFG = dict(
    norm_d=1024, patch=512, batch=8, rounds=95, local_steps=6, lr=1e-3, wd=1e-4, amp=True,
    val_every=10, val_max=15, ckpt_every=5,
    head_steps=300, head_lr=1e-3, ft_steps=300, ft_lr=1e-4, fit_eval_every=50,
    test_frac=0.3, val_frac=0.12, min_test=5, min_val=3, max_test=120, limit_per_client=None,
    thin_r=2.0, thick_r=4.0, seeds=[42, 123, 2026],
    heldout=("hrf", "dr_hagis", "chase_db1"), ks=(1, 3, 5), draws=5, adapt_steps=100, adapt_lr=1e-4,
    adapt_batch=4, pool_frac=0.3, min_pool=6,
    v3_draws=3, scales=(1.0, 0.8, 1.25, 1.5), thin_weight=1.0, wise_alpha=0.5,
    arch="bn", scale_aug=None, code_lr=1e-2,
)
THR_GRID = [round(0.05 * i, 2) for i in range(1, 20)]
ARMS = ["A@0.5", "A+thr", "FT+thr", "H1+thr", "H2+thr"]


def replace_file(src, dst, tries=40):
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            gc.collect()
            time.sleep(min(0.25 * (i + 1), 2.0))


def save_ckpt(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
    replace_file(tmp, path)


def load_ckpt(path, device):
    with open(path, "rb") as f:
        return torch.load(f, map_location=device, weights_only=True)


def client_of(dataset, width):
    if dataset == "fundus_avseg":
        return "fundus_avseg_a" if int(float(width)) < 1500 else "fundus_avseg_b"
    return dataset


def load_samples(root, limit=None):
    ds_dir = Path(root) / "datasets"
    with open(ds_dir / "samples.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["usable"] == "True"]
    for r in rows:
        r["client"] = client_of(r["dataset"], r["width"])
    rows.sort(key=lambda r: r["id"])
    if limit:
        seen = defaultdict(int)
        keep = []
        for r in rows:
            if seen[r["client"]] < limit:
                keep.append(r)
                seen[r["client"]] += 1
        rows = keep
    return rows


def estimate_fov(rgb):
    h, w = rgb.shape[:2]
    s = 512 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small.max(axis=2), (5, 5), 0)
    k = max(4, int(0.04 * min(g.shape)))
    corners = (g[:k, :k], g[:k, -k:], g[-k:, :k], g[-k:, -k:])
    bg = float(np.median([np.percentile(c, 95) for c in corners]))
    t = float(np.clip(1.2 * bg + 4, 6, 40))
    m = (g > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    from scipy import ndimage as ndi
    m = ndi.binary_fill_holes(m)
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def fov_diameter(fov):
    cols = np.where(fov.any(axis=0))[0]
    return float(cols[-1] - cols[0] + 1)


def _read_gray(p):
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(f"cannot read {p}")
    return m[..., 0] if m.ndim == 3 else m


def _cache_one(job):
    ds_dir, row, norm_d, out = job
    out = Path(out)
    if out.exists():
        return 0
    rgb = cv2.imread(str(Path(ds_dir) / row["image"]), cv2.IMREAD_COLOR)
    if rgb is None:
        raise IOError(f"cannot read {row['image']}")
    rgb = np.ascontiguousarray(rgb[..., ::-1])
    mask = _read_gray(Path(ds_dir) / row["mask"]) > 127
    fov = None
    if row["fov"]:
        f = _read_gray(Path(ds_dir) / row["fov"]) > 127
        fov = f if f.any() else None
    if fov is None:
        fov = estimate_fov(rgb)
    s = norm_d / fov_diameter(fov)
    mask &= fov
    h, w = mask.shape
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    fv = cv2.resize(fov.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    mk = (cv2.resize(mask.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA) >= 0.5) & fv
    ys, xs = np.where(fv)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, img=np.ascontiguousarray(img[y0:y1, x0:x1]), mask=mk[y0:y1, x0:x1], fov=fv[y0:y1, x0:x1])
    replace_file(tmp, out)
    return 1


def cache_dir_for(root, norm_d):
    return Path(root) / "cache" / f"D{norm_d}"


def build_cache(root, samples, norm_d, workers=8, log=print):
    cdir = cache_dir_for(root, norm_d)
    cdir.mkdir(parents=True, exist_ok=True)
    ds_dir = Path(root) / "datasets"
    jobs = [(ds_dir, r, norm_d, cdir / f"{r['id']}.npz") for r in samples]
    todo = sum(1 for j in jobs if not Path(j[3]).exists())
    log(f"cache {cdir}: {len(jobs) - todo} present, {todo} to build")
    done = 0
    t0 = time.time()
    with Pool(workers) as pool:
        for n in pool.imap_unordered(_cache_one, jobs, chunksize=4):
            done += n
            if n and (done % 50 == 0 or done == todo):
                log(f"  built {done}/{todo}  ({time.time() - t0:.0f}s)")
    return cdir


def load_arrays(root, samples, norm_d, log=print):
    cdir = cache_dir_for(root, norm_d)
    data, nbytes = {}, 0
    for r in samples:
        z = np.load(cdir / f"{r['id']}.npz")
        data[r["id"]] = dict(img=z["img"], mask=z["mask"], fov=z["fov"], client=r["client"], id=r["id"])
        nbytes += z["img"].nbytes + z["mask"].nbytes + z["fov"].nbytes
    log(f"loaded {len(data)} images into RAM ({nbytes / 1e9:.2f} GB)")
    return data


def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _groups(samples, dup_csv=None):
    ids = [r["id"] for r in samples]
    parent = {i: i for i in ids}
    def union(a, b):
        ra, rb = _find(parent, a), _find(parent, b)
        if ra != rb:
            parent[rb] = ra
    by_num = defaultdict(list)
    for i in ids:
        if i.startswith("hrf_"):
            by_num[i.split("_")[1]].append(i)
    for v in by_num.values():
        for x in v[1:]:
            union(v[0], x)
    if dup_csv and Path(dup_csv).exists():
        with open(dup_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if float(r["corr"]) >= 0.85 and r["a"] in parent and r["b"] in parent:
                    union(r["a"], r["b"])
    g = defaultdict(list)
    for i in ids:
        g[_find(parent, i)].append(i)
    return list(g.values())


def make_splits(samples, seed, cfg, dup_csv=None):
    by_client = defaultdict(list)
    for r in samples:
        by_client[r["client"]].append(r)
    out = {}
    for ci, c in enumerate(sorted(by_client)):
        rows = by_client[c]
        n = len(rows)
        n_test = max(cfg["min_test"], round(cfg["test_frac"] * n))
        n_val = max(cfg["min_val"], round(cfg["val_frac"] * n))
        groups = _groups(rows, dup_csv)
        groups.sort(key=lambda g: g[0])
        rng = np.random.default_rng([seed, 12345, ci])
        order = rng.permutation(len(groups))
        tr, va, te = [], [], []
        for gi in order:
            g = groups[gi]
            if len(te) < n_test:
                te += g
            elif len(va) < n_val:
                va += g
            else:
                tr += g
        if not tr:
            tr, va = va + tr, []
        out[c] = dict(train=sorted(tr), val=sorted(va) if va else sorted(tr[:1]), test=sorted(te))
    return out


def sample_batch(rng, items, batch, patch, scale_aug=None, rot=True):
    xs, ys = [], []
    for _ in range(batch):
        it = items[int(rng.integers(len(items)))]
        img, mask, fov = it["img"], it["mask"], it["fov"]
        cs = patch
        if scale_aug:
            z = float(np.exp(rng.uniform(np.log(scale_aug[0]), np.log(scale_aug[1]))))
            cs = max(16, int(round(patch / z)))
        h, w = mask.shape
        if h < cs or w < cs:
            ph, pw = max(0, cs - h), max(0, cs - w)
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
            mask = np.pad(mask, ((0, ph), (0, pw)))
            fov = np.pad(fov, ((0, ph), (0, pw)))
            h, w = mask.shape
        for _ in range(10):
            y = int(rng.integers(0, h - cs + 1))
            x = int(rng.integers(0, w - cs + 1))
            if fov[y:y + cs, x:x + cs].mean() > 0.5:
                break
        im = img[y:y + cs, x:x + cs].astype(np.float32) / 255.0
        m = mask[y:y + cs, x:x + cs].astype(np.float32)
        fp = fov[y:y + cs, x:x + cs].astype(np.float32)
        if cs != patch:
            interp = cv2.INTER_AREA if cs > patch else cv2.INTER_LINEAR
            im = cv2.resize(im, (patch, patch), interpolation=interp)
            m = (cv2.resize(m, (patch, patch), interpolation=interp) >= 0.5).astype(np.float32)
            fp = (cv2.resize(fp, (patch, patch), interpolation=interp) >= 0.5).astype(np.float32)
        if rot:
            k = int(rng.integers(4))
            im, m, fp = np.rot90(im, k), np.rot90(m, k), np.rot90(fp, k)
        if rng.random() < 0.5:
            im, m, fp = im[:, ::-1], m[:, ::-1], fp[:, ::-1]
        gain = (rng.uniform(0.85, 1.15) * rng.uniform(0.95, 1.05, size=3)).astype(np.float32)
        bias = float(rng.uniform(-0.06, 0.06))
        im = np.clip(im * gain + bias, 0, 1) * fp[..., None]
        xs.append(np.ascontiguousarray(im.transpose(2, 0, 1)))
        ys.append(np.ascontiguousarray(m[None]))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


class WSConv2d(nn.Conv2d):
    def forward(self, x):
        w = self.weight
        m = w.mean(dim=(1, 2, 3), keepdim=True)
        s = w.var(dim=(1, 2, 3), keepdim=True, unbiased=False).add(1e-5).sqrt()
        return F.conv2d(x, (w - m) / s, self.bias, self.stride, self.padding, self.dilation, self.groups)


def _block(i, o, norm="bn"):
    if norm == "gn":
        return nn.Sequential(
            WSConv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True),
            WSConv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True))
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=32, norm="bn", film_dim=0, ms=False):
        super().__init__()
        b = base
        blk = lambda i, o: _block(i, o, norm)
        self.pool = nn.MaxPool2d(2)
        self.e1, self.e2, self.e3, self.e4 = blk(3, b), blk(b, 2 * b), blk(2 * b, 4 * b), blk(4 * b, 8 * b)
        self.bott = blk(8 * b, 16 * b)
        self.u4, self.d4 = nn.ConvTranspose2d(16 * b, 8 * b, 2, 2), blk(16 * b, 8 * b)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), blk(8 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), blk(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), blk(2 * b, b)
        self.head = nn.Conv2d(b, 1, 1)
        self.ms, self.ms_pair = ms, False
        self.ms_partners, self.ms_eval_scales = (0.7, 1.4), (0.7, 1.0, 1.4)
        if ms:
            self.att = nn.Conv2d(b, 1, 1)
        self.film_dim = film_dim
        if film_dim:
            self.code = nn.Parameter(torch.randn(film_dim) * 0.1)
            self.film = nn.ModuleList([nn.Linear(film_dim, 2 * c) for c in (8 * b, 4 * b, 2 * b, b)])
            for lin in self.film:
                nn.init.normal_(lin.weight, std=0.02)
                nn.init.zeros_(lin.bias)

    def _film(self, i, x):
        if not self.film_dim:
            return x
        g, s = self.film[i](self.code).chunk(2)
        return x * (1 + g.view(1, -1, 1, 1)) + s.view(1, -1, 1, 1)

    def features(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        z = self.bott(self.pool(e4))
        d4 = self._film(0, self.d4(torch.cat([self.u4(z), e4], 1)))
        d3 = self._film(1, self.d3(torch.cat([self.u3(d4), e3], 1)))
        d2 = self._film(2, self.d2(torch.cat([self.u2(d3), e2], 1)))
        return self._film(3, self.d1(torch.cat([self.u1(d2), e1], 1)))

    def _run_scale(self, x, s):
        H, W = x.shape[-2:]
        xs = x if s == 1.0 else F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        h, w = xs.shape[-2:]
        ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
        if ph or pw:
            xs = F.pad(xs, (0, pw, 0, ph))
        f = self.features(xs)
        lg, at = self.head(f)[..., :h, :w], self.att(f)[..., :h, :w]
        if (h, w) != (H, W):
            lg = F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)
            at = F.interpolate(at, size=(H, W), mode="bilinear", align_corners=False)
        return lg, at

    def forward(self, x):
        if not self.ms:
            return self.head(self.features(x))
        if self.ms_pair:
            scales = sorted((1.0, self.ms_partners[int(torch.randint(len(self.ms_partners), (1,)))]))
        else:
            scales = self.ms_eval_scales
        y = None
        for s in scales:
            lg, at = self._run_scale(x, s)
            a = torch.sigmoid(at)
            y = lg if y is None else a * lg + (1 - a) * y
        return y


class _Basic(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.downsample = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o)) if stride != 1 or i != o else None

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


def _layer(i, o, n, stride):
    return nn.Sequential(*[_Basic(i if j == 0 else o, o, stride if j == 0 else 1) for j in range(n)])


class R34UNet(nn.Module):
    ms = False

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1, self.layer2 = _layer(64, 64, 3, 1), _layer(64, 128, 4, 2)
        self.layer3, self.layer4 = _layer(128, 256, 6, 2), _layer(256, 512, 3, 2)
        self.u4, self.d4 = nn.ConvTranspose2d(512, 256, 2, 2), _block(512, 256)
        self.u3, self.d3 = nn.ConvTranspose2d(256, 128, 2, 2), _block(256, 128)
        self.u2, self.d2 = nn.ConvTranspose2d(128, 64, 2, 2), _block(128, 64)
        self.u1, self.d1 = nn.ConvTranspose2d(64, 64, 2, 2), _block(128, 64)
        self.uf, self.df = nn.ConvTranspose2d(64, 32, 2, 2), _block(32, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.register_buffer("px_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("px_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def features(self, x):
        H, W = x.shape[-2:]
        x = F.pad(x, (0, (32 - W % 32) % 32, 0, (32 - H % 32) % 32))
        x = (x - self.px_mean) / self.px_std
        s1 = F.relu(self.bn1(self.conv1(x)))
        l1 = self.layer1(self.maxpool(s1))
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        d4 = self.d4(torch.cat([self.u4(l4), l3], 1))
        d3 = self.d3(torch.cat([self.u3(d4), l2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), l1], 1))
        d1 = self.d1(torch.cat([self.u1(d2), s1], 1))
        return self.df(self.uf(d1))[..., :H, :W]

    def forward(self, x):
        return self.head(self.features(x))


R34_WEIGHTS = None
_R34_SD = {}


def _load_r34_encoder(model):
    if not R34_WEIGHTS:
        return
    if R34_WEIGHTS not in _R34_SD:
        sd = torch.load(R34_WEIGHTS, map_location="cpu", weights_only=True)
        _R34_SD[R34_WEIGHTS] = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    missing, unexpected = model.load_state_dict(_R34_SD[R34_WEIGHTS], strict=False)
    if unexpected or any(not k.startswith(("u", "d", "head")) for k in missing):
        raise RuntimeError(f"ResNet34 weights do not match: unexpected {unexpected[:3]}, missing {missing[:3]}")


def bn_key_set(model):
    keys = set()
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            keys.update(f"{name}.{s}" for s in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"))
    return keys


ARCHS = ("bn", "gnws", "gnws_la", "gnws_film", "bn_ms", "r34")


def build_arch(arch="bn"):
    if arch not in ARCHS:
        raise ValueError(arch)
    if arch == "r34":
        m = R34UNet()
        _load_r34_encoder(m)
        return m
    return UNet(norm="bn" if arch in ("bn", "bn_ms") else "gn", film_dim=16 if arch == "gnws_film" else 0, ms=(arch == "bn_ms"))


def local_key_set(model, arch="bn"):
    if arch in ("bn", "bn_ms", "r34"):
        return bn_key_set(model)
    if arch == "gnws":
        return set()
    if arch == "gnws_film":
        return {"code"}
    return {f"{n}.{s}" for n, m in model.named_modules() if isinstance(m, nn.GroupNorm) for s in ("weight", "bias")}


def seg_loss(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum()
    return bce + 1 - (2 * inter + 1) / (p.sum() + y.sum() + 1)


def _autocast(device, amp):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(amp and device.type == "cuda"))


PREDICT_SCALES = None


def _scaled_logits(model, x, s):
    H, W = x.shape[-2:]
    xs = x if s == 1.0 else F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
    h, w = xs.shape[-2:]
    xs = F.pad(xs, (0, (16 - w % 16) % 16, 0, (16 - h % 16) % 16))
    lg = model(xs)[..., :h, :w]
    return lg if (h, w) == (H, W) else F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_prob(model, img, device, amp=True):
    h, w = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    x = F.pad(x, (0, (16 - w % 16) % 16, 0, (16 - h % 16) % 16))
    with _autocast(device, amp):
        if PREDICT_SCALES:
            lg = sum(_scaled_logits(model, x, s) for s in PREDICT_SCALES) / len(PREDICT_SCALES)
        else:
            lg = model(x)
    return torch.sigmoid(lg.float())[0, 0, :h, :w].cpu().numpy()


def dice_in_fov(prob, mask, fov, thr):
    p, g = prob[fov] > thr, mask[fov]
    tp = int((p & g).sum())
    den = int(p.sum()) + int(g.sum())
    return 1.0 if den == 0 else 2 * tp / den


def _save(path, obj):
    save_ckpt(path, obj)


def _cpu(d):
    return {k: v.detach().cpu().clone() for k, v in d.items()}


def eval_val(model, shared, local, data, splits, cfg, device):
    per = {}
    for c in sorted(splits):
        ids = splits[c]["val"][:cfg["val_max"]]
        if not ids:
            continue
        model.load_state_dict({**shared, **local[c]})
        model.eval()
        per[c] = float(np.mean([dice_in_fov(predict_prob(model, data[i]["img"], device, cfg["amp"]),
                                            data[i]["mask"], data[i]["fov"], 0.5) for i in ids]))
    return float(np.mean(list(per.values()))), per


def train_fedbn(cfg, data, splits, seed, run_dir, device, log=print):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        log(f"seed {seed}: training already finished ({run_dir / 'done.json'})")
        return run_dir / "best.pt"
    clients = sorted(splits)
    torch.manual_seed(seed)
    arch = cfg.get("arch", "bn")
    model = build_arch(arch).to(device)
    bn_keys = local_key_set(model, arch)
    if cfg.get("freeze_encoder"):
        for n, p in model.named_parameters():
            if n.startswith(("conv1", "layer")) and n not in bn_keys:
                p.requires_grad_(False)
    n_comm = sum(p.numel() for n, p in model.named_parameters() if n not in bn_keys and p.requires_grad)
    log(f"seed {seed}: parameters communicated per client per round: {n_comm / 1e6:.2f}M")
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    shared = {k: v for k, v in init.items() if k not in bn_keys}
    local = {c: {k: init[k].clone() for k in bn_keys} for c in clients}
    start, best_score, best_round = 1, -1.0, 0
    if (run_dir / "last.pt").exists():
        ck = load_ckpt(run_dir / "last.pt", device)
        shared, local = ck["shared"], ck["local"]
        start, best_score, best_round = ck["round"] + 1, ck["best_score"], ck["best_round"]
        log(f"seed {seed}: RESUMING after round {ck['round']} (best so far {best_score:.4f} @ round {best_round})")
    R = cfg["rounds"]
    t0 = time.time()
    log_path = run_dir / "train_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as lf:
        lw = csv.writer(lf)
        if new_log:
            lw.writerow(["round", "loss", "val_macro_dice", "seconds"])
        for r in range(start, R + 1):
            lr = 0.5 * cfg["lr"] * (1 + math.cos(math.pi * (r - 1) / R))
            acc = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in shared.items()}
            losses = []
            for ci, c in enumerate(clients):
                model.load_state_dict({**shared, **local[c]})
                model.train()
                model.ms_pair = True
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["wd"])
                rng = np.random.default_rng([seed, r, ci])
                items = [data[i] for i in splits[c]["train"]]
                for _ in range(cfg["local_steps"]):
                    x, y = sample_batch(rng, items, cfg["batch"], cfg["patch"], cfg.get("scale_aug"), cfg.get("rot90", True))
                    x, y = x.to(device), y.to(device)
                    with _autocast(device, cfg["amp"]):
                        lg = model(x)
                    loss = seg_loss(lg.float(), y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                model.ms_pair = False
                sd = model.state_dict()
                for k in acc:
                    acc[k] += sd[k].detach().float()
                local[c] = {k: sd[k].detach().clone() for k in bn_keys}
            shared = {k: (acc[k] / len(clients)).to(init[k].dtype) for k in shared}
            val = float("nan")
            if r % cfg["val_every"] == 0 or r == R:
                val, per = eval_val(model, shared, local, data, splits, cfg, device)
                if val > best_score:
                    best_score, best_round = val, r
                    _save(run_dir / "best.pt", dict(shared=_cpu(shared), local={c: _cpu(local[c]) for c in clients},
                                                    round=r, score=float(val)))
                log(f"  [val] round {r}: macro Dice {val:.4f} (best {best_score:.4f} @ {best_round}) | "
                    + " ".join(f"{c.split('_')[0][:5]}{c[-1] if c.startswith('fundus') else ''}={v:.2f}" for c, v in per.items()))
            el = time.time() - t0
            done_rounds = r - start + 1
            eta = el / done_rounds * (R - r)
            lw.writerow([r, f"{np.mean(losses):.5f}", f"{val:.5f}", f"{el:.1f}"])
            lf.flush()
            log(f"seed {seed} round {r}/{R} | loss {np.mean(losses):.4f} | {el / done_rounds:.1f} s/round | ETA {eta / 60:.1f} min")
            if r % cfg["ckpt_every"] == 0 or r == R:
                _save(run_dir / "last.pt", dict(shared=_cpu(shared), local={c: _cpu(local[c]) for c in clients},
                                                round=r, best_score=float(best_score), best_round=best_round))
    with open(run_dir / "done.json", "w", encoding="utf-8") as f:
        json.dump(dict(best_round=best_round, best_score=best_score, seconds=time.time() - t0, rounds=R), f)
    log(f"seed {seed}: training finished. best macro val Dice {best_score:.4f} at round {best_round}")
    return run_dir / "best.pt"


class ResHead(nn.Module):
    def __init__(self, base_head, mid=16):
        super().__init__()
        self.base = copy.deepcopy(base_head)
        self.c1 = nn.Conv2d(base_head.in_channels, mid, 3, padding=1)
        self.c2 = nn.Conv2d(mid, 1, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, f):
        return self.base(f) + self.c2(F.relu(self.c1(f)))


class Personal(nn.Module):
    def __init__(self, backbone, head=None, freeze_backbone=True):
        super().__init__()
        self.backbone, self.head, self.freeze = backbone, head, freeze_backbone

    def forward(self, x):
        if getattr(self.backbone, "ms", False) and self.head is None:
            if self.freeze:
                with torch.no_grad():
                    return self.backbone(x)
            return self.backbone(x)
        if self.freeze:
            with torch.no_grad():
                f = self.backbone.features(x)
        else:
            f = self.backbone.features(x)
        head = self.head if self.head is not None else self.backbone.head
        with torch.autocast(device_type=f.device.type, enabled=False):
            return head(f.float())


def make_personal(kind, shared, local_c, device, arch="bn"):
    bb = build_arch(arch).to(device)
    bb.load_state_dict({**shared, **local_c})
    bb.eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    if kind == "base":
        return Personal(bb).to(device).eval()
    if kind == "H1":
        head = copy.deepcopy(bb.head)
        for p in head.parameters():
            p.requires_grad_(True)
        return Personal(bb, head).to(device).eval()
    if kind == "H2":
        head = ResHead(bb.head).to(device)
        for p in head.parameters():
            p.requires_grad_(True)
        return Personal(bb, head).to(device).eval()
    if kind == "FT":
        for n, p in bb.named_parameters():
            if n.startswith(("u", "d", "head")):
                p.requires_grad_(True)
        return Personal(bb, None, freeze_backbone=False).to(device).eval()
    if kind == "FTALL":
        bn = bn_key_set(bb)
        for n, p in bb.named_parameters():
            if n not in bn:
                p.requires_grad_(True)
        return Personal(bb, None, freeze_backbone=False).to(device).eval()
    if kind == "CODE":
        bb.code.requires_grad_(True)
        return Personal(bb, None, freeze_backbone=False).to(device).eval()
    if kind == "LB":
        for n, p in bb.named_parameters():
            if n.startswith(("u1", "d1", "head")):
                p.requires_grad_(True)
        return Personal(bb, None, freeze_backbone=False).to(device).eval()
    raise ValueError(kind)


def choose_threshold(model, items, device, amp=True):
    return threshold_from_probs([(predict_prob(model, it["img"], device, amp), it["mask"], it["fov"]) for it in items])


def threshold_from_probs(probs, return_dice=False):
    best, best_d = 0.5, -1.0
    for t in THR_GRID:
        tp = fp = fn = 0
        for p, m, f in probs:
            pp, gg = p[f] > t, m[f]
            a = int((pp & gg).sum())
            tp += a
            fp += int(pp.sum()) - a
            fn += int(gg.sum()) - a
        d = 2 * tp / max(1, 2 * tp + fp + fn)
        if d > best_d + 1e-12:
            best, best_d = t, d
    return (best, best_d) if return_dice else best


def fit_personal(model, train_items, val_items, steps, lr, rng, cfg, device, wd=0.0, log=None):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    model.eval()
    def score():
        return float(np.mean([dice_in_fov(predict_prob(model, it["img"], device, cfg["amp"]), it["mask"], it["fov"], 0.5)
                              for it in val_items]))
    best = score()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curve = [(0, best)]
    for s in range(1, steps + 1):
        x, y = sample_batch(rng, train_items, cfg["batch"], cfg["patch"])
        x, y = x.to(device), y.to(device)
        with _autocast(device, cfg["amp"]):
            lg = model(x)
        loss = seg_loss(lg.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % cfg["fit_eval_every"] == 0 or s == steps:
            sc = score()
            curve.append((s, sc))
            if sc > best:
                best, best_state = sc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return curve


def image_metrics(prob, mask, fov, thr, cfg):
    from skimage.morphology import skeletonize
    pred, gt = (prob > thr) & fov, mask & fov
    tp = int((pred & gt).sum())
    den = int(pred.sum()) + int(gt.sum())
    dice = 1.0 if den == 0 else 2 * tp / den
    ys, xs = np.where(fov)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    pc, gc = pred[sl], gt[sl]
    sp, sg = skeletonize(pc), skeletonize(gc)
    tprec = (sp & gc).sum() / max(1, sp.sum())
    tsens = (sg & pc).sum() / max(1, sg.sum())
    cl = 2 * tprec * tsens / max(1e-8, tprec + tsens)
    dt = cv2.distanceTransform(gc.astype(np.uint8), cv2.DIST_L2, 5)
    r, cov = dt[sg], pc[sg]
    out = dict(dice=dice, cldice=float(cl))
    for name, sel in (("thin", r < cfg["thin_r"]), ("med", (r >= cfg["thin_r"]) & (r < cfg["thick_r"])), ("thick", r >= cfg["thick_r"])):
        out[f"sens_{name}"] = float(cov[sel].mean()) if sel.any() else float("nan")
    return out


def evaluate_seed(cfg, data, splits, seed, run_dir, device, log=print):
    run_dir = Path(run_dir)
    (run_dir / "clients").mkdir(parents=True, exist_ok=True)
    ck = load_ckpt(run_dir / "best.pt", device)
    shared, local = ck["shared"], ck["local"]
    shared = {k: v.to(device) for k, v in shared.items()}
    clients = sorted(splits)
    t0 = time.time()
    for ci, c in enumerate(clients):
        out_csv = run_dir / "clients" / f"{c}.csv"
        if out_csv.exists():
            log(f"  [{ci + 1}/{len(clients)}] {c}: already done")
            continue
        loc = {k: v.to(device) for k, v in local[c].items()}
        train = [data[i] for i in splits[c]["train"]]
        val = [data[i] for i in splits[c]["val"][:cfg["val_max"]]]
        test_ids = splits[c]["test"]
        if len(test_ids) > cfg["max_test"]:
            test_ids = sorted(np.random.default_rng([seed, 99, ci]).choice(test_ids, cfg["max_test"], replace=False).tolist())
        models, thr, curves = {}, {}, {}
        base = make_personal("base", shared, loc, device)
        models["A"] = base
        thr["A+thr"] = choose_threshold(base, val, device, cfg["amp"])
        for k, (kind, steps, lr, wd) in enumerate((("FT", cfg["ft_steps"], cfg["ft_lr"], cfg["wd"]),
                                                   ("H1", cfg["head_steps"], cfg["head_lr"], 0.0),
                                                   ("H2", cfg["head_steps"], cfg["head_lr"], 0.0))):
            m = make_personal(kind, shared, loc, device)
            rng = np.random.default_rng([seed, 7, ci, k])
            curves[kind] = fit_personal(m, train, val, steps, lr, rng, cfg, device, wd=wd)
            thr[f"{kind}+thr"] = choose_threshold(m, val, device, cfg["amp"])
            models[kind] = m
        rows = []
        for iid in test_ids:
            it = data[iid]
            probs = {name: predict_prob(m, it["img"], device, cfg["amp"]) for name, m in models.items()}
            for arm, mk, t in (("A@0.5", "A", 0.5), ("A+thr", "A", thr["A+thr"]), ("FT+thr", "FT", thr["FT+thr"]),
                               ("H1+thr", "H1", thr["H1+thr"]), ("H2+thr", "H2", thr["H2+thr"])):
                met = image_metrics(probs[mk], it["mask"], it["fov"], t, cfg)
                rows.append(dict(seed=seed, client=c, id=iid, arm=arm, thr=t, **met))
        tmp = out_csv.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        replace_file(tmp, out_csv)
        with open(run_dir / "clients" / f"{c}.json", "w", encoding="utf-8") as f:
            json.dump(dict(thresholds=thr, curves=curves, n_train=len(train), n_val=len(val), n_test=len(test_ids)), f)
        d = {a: np.mean([r["dice"] for r in rows if r["arm"] == a]) for a in ARMS}
        log(f"  [{ci + 1}/{len(clients)}] {c}: train {len(train)} val {len(val)} test {len(test_ids)} | "
            + " ".join(f"{a}={d[a]:.4f}" for a in ARMS) + f" | {(time.time() - t0) / 60:.1f} min")
        del models, base
        if device.type == "cuda":
            torch.cuda.empty_cache()
    log(f"seed {seed}: personalisation + test evaluation finished")


def summarize(out_root, seeds, log=print, n_boot=10000):
    import pandas as pd
    frames = []
    for s in seeds:
        for f in sorted((Path(out_root) / f"seed{s}" / "clients").glob("*.csv")):
            frames.append(pd.read_csv(f))
    if not frames:
        log("no results yet")
        return None
    df = pd.concat(frames, ignore_index=True)
    cell = df.groupby(["seed", "client", "arm"])[["dice", "cldice", "sens_thin", "sens_med", "sens_thick"]].mean().reset_index()
    macro = cell.groupby(["seed", "arm"])[["dice", "cldice", "sens_thin", "sens_med", "sens_thick"]].mean().reset_index()
    log("\n=== macro average over clients (each client counts equally), per seed")
    for m in ("dice", "cldice", "sens_thin"):
        log(f"\n{m}:")
        log((macro.pivot(index="arm", columns="seed", values=m).reindex(ARMS) * 100).round(2).to_string())
    avg = macro.groupby("arm")[["dice", "cldice", "sens_thin", "sens_med", "sens_thick"]].agg(["mean", "std"]).reindex(ARMS)
    log("\n=== mean +- sd over seeds (percent)")
    log((avg * 100).round(2).to_string())
    base, prop = "A+thr", "H2+thr"
    piv = cell.pivot_table(index=["seed", "client"], columns="arm", values=["dice", "sens_thin"])
    res = {}
    for other in ("A@0.5", "FT+thr", "H1+thr", "H2+thr"):
        if other == base:
            continue
        d = (piv["dice"][other] - piv["dice"][base]).dropna().values * 100
        rng = np.random.default_rng(0)
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
        per_seed = macro[macro.arm == other].set_index("seed")["dice"] - macro[macro.arm == base].set_index("seed")["dice"]
        log(f"{other:7s} minus {base}: macro Dice {d.mean():+.2f} pp (95% CI over client-seed pairs {np.percentile(boots, 2.5):+.2f}..{np.percentile(boots, 97.5):+.2f}); "
            f"per seed {np.round(per_seed.values * 100, 2).tolist()}; clients better in {(d > 0).sum()}/{len(d)} client-seed pairs")
        res[other] = (float(d.mean()), per_seed)
    thin = (macro[macro.arm == prop].set_index("seed")["sens_thin"] - macro[macro.arm == base].set_index("seed")["sens_thin"]) * 100
    cl = (macro[macro.arm == prop].set_index("seed")["cldice"] - macro[macro.arm == base].set_index("seed")["cldice"]) * 100
    log(f"\n{prop} minus {base}: thin-vessel sensitivity {thin.mean():+.2f} pp (per seed {np.round(thin.values, 2).tolist()}), clDice {cl.mean():+.2f} pp")
    if prop in res:
        mean_d, per_seed = res[prop]
        ok_mean, ok_seeds, ok_thin = mean_d >= 0.5, int((per_seed > 0).sum()) >= max(2, math.ceil(2 * len(per_seed) / 3)), thin.mean() >= -1.0
        log("\n=== PRE-DECLARED DECISION RULE (H2 vs calibrated FedBN)")
        log(f"  mean macro-Dice gain >= +0.5 pp : {mean_d:+.2f}  -> {'yes' if ok_mean else 'NO'}")
        log(f"  positive in >= 2 of 3 seeds     : {int((per_seed > 0).sum())}/{len(per_seed)} -> {'yes' if ok_seeds else 'NO'}")
        log(f"  thin-vessel sensitivity not lower by > 1 pp: {thin.mean():+.2f} -> {'yes' if ok_thin else 'NO'}")
        log("  VERDICT: " + ("GO (worth building the joint-training version)" if ok_mean and ok_seeds and ok_thin
                              else "NO-GO as specified" if mean_d < 0.2 else "INCONCLUSIVE (gain present but below the bar)"))
    return dict(cell=cell, macro=macro, per_image=df)


def smoke(root, work_dir, device, log=print, workers=4):
    cfg = dict(CFG, norm_d=256, patch=128, batch=2, rounds=2, local_steps=2, val_every=1, val_max=2, ckpt_every=1,
               head_steps=4, ft_steps=4, fit_eval_every=2, min_test=1, min_val=1, test_frac=0.2, val_frac=0.15,
               max_test=2, limit_per_client=7, amp=(device.type == "cuda"))
    samples = load_samples(root, cfg["limit_per_client"])
    build_cache(root, samples, cfg["norm_d"], workers=workers, log=log)
    data = load_arrays(root, samples, cfg["norm_d"], log=log)
    splits = make_splits(samples, 1, cfg)
    run_dir = Path(work_dir) / "seed1"
    train_fedbn(cfg, data, splits, 1, run_dir, device, log=log)
    evaluate_seed(cfg, data, splits, 1, run_dir, device, log=log)
    return summarize(work_dir, [1], log=log, n_boot=200)
