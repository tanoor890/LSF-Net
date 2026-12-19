import argparse
import hashlib
import json
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "dr_sets"
OUT = ROOT / "data" / "dr_cache"
SIZE = 1024
LES = ("MA", "HE", "EX", "SE", "OD")
NEAR = 6
ZLOCK = threading.Lock()


def fundus_box(img):
    g = img.max(axis=2)
    h, w = g.shape
    small = cv2.resize(g, (max(w // 8, 1), max(h // 8, 1)), interpolation=cv2.INTER_AREA)
    thr = max(10, int(0.15 * np.percentile(small, 99)))
    m = cv2.morphologyEx((small > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.where(m)
    if len(xs) < 50:
        return 0, 0, w, h
    return (max(int(xs.min()) * 8, 0), max(int(ys.min()) * 8, 0), min((int(xs.max()) + 1) * 8, w), min((int(ys.max()) + 1) * 8, h))


def to_square(arr, box, interp):
    x0, y0, x1, y1 = box
    crop = arr[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s) + crop.shape[2:], arr.dtype)
    t, l = (s - h) // 2, (s - w) // 2
    canvas[t:t + h, l:l + w] = crop
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=interp)


def dhash(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).astype(np.uint8).reshape(-1)
    return np.packbits(bits).tobytes().hex()


def pack_masks(masks, box):
    out = np.zeros((SIZE, SIZE), np.uint8)
    for b, name in enumerate(LES):
        m = masks.get(name)
        if m is None:
            continue
        r = to_square(m.astype(np.float32), box, cv2.INTER_AREA)
        out |= ((r > 0) if name == "MA" else (r >= 0.25)).astype(np.uint8) << b
    return out


def process(job):
    img = cv2.imdecode(np.frombuffer(job["data"], np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot decode {job['uid']}")
    h, w = img.shape[:2]
    box = fundus_box(img)
    sq = to_square(img, box, cv2.INTER_AREA)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "images" / f"{job['uid']}.jpg"), sq, [cv2.IMWRITE_JPEG_QUALITY, 95])
    mask_path = ""
    if job.get("masks") is not None:
        ms = {}
        for name, blob in job["masks"].items():
            if blob is None:
                continue
            m = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
            if m.ndim == 3:
                m = m.max(axis=2)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            ms[name] = m > 0
        (OUT / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / "masks" / f"{job['uid']}.png"), pack_masks(ms, box))
        mask_path = f"masks/{job['uid']}.png"
    row = {k: job[k] for k in ("uid", "source", "split", "role", "dr", "dme", "ann_bits", "group", "quality", "name")}
    row.update(path=f"images/{job['uid']}.jpg", mask=mask_path, orig_w=w, orig_h=h,
               sha1=hashlib.sha1(job["data"]).hexdigest(), dh=dhash(sq), excluded="")
    return row


def base(uid, source, split, role, name, **kw):
    d = dict(uid=uid, source=source, split=split, role=role, name=name, dr=-1, dme=-1, ann_bits=0, group=uid, quality=-1)
    d.update(kw)
    return d


def jobs_ddr(limit):
    d = SRC / "ddr"
    grade = {}
    for sp in ("train", "valid", "test"):
        for line in (d / "DR_grading" / f"{sp}.txt").read_text().splitlines():
            if line.strip():
                n, g = line.split()
                grade[(sp, n)] = int(g)
    seg_names = {}
    for sp_dir, sp in (("train", "train"), ("val", "valid"), ("test", "test")):
        for p in sorted((d / "lesion_segmentation" / "images" / sp_dir).glob("*.jpg")):
            seg_names[p.name] = sp
    jobs = []
    for (sp, n), g in grade.items():
        uid = f"ddr_grade__{sp}__{Path(n).stem}"
        jobs.append(dict(base(uid, "ddr", sp, "grade", n, dr=g), file=d / "DR_grading" / sp / n, masks=None))
    ann = {"MA": "MA", "HE": "HE", "EX": "EX", "SE": "SE"}
    allg = {n: g for (_, n), g in grade.items()}
    for n, sp in seg_names.items():
        stem = Path(n).stem
        mdir = {"train": "train", "valid": "val", "test": "tet"}[sp]
        msk = {k: d / "lesion_segmentation" / "annotations" / mdir / k / f"{stem}.tif" for k in ann}
        uid = f"ddr_lesion__{sp}__{stem}"
        jobs.append(dict(base(uid, "ddr", sp, "lesion", n, dr=allg.get(n, -1), ann_bits=0b01111),
                         file=d / "lesion_segmentation" / "images" / {"train": "train", "valid": "val", "test": "test"}[sp] / n, masks=msk))
    if limit:
        keep = {}
        for j in jobs:
            keep.setdefault((j["role"], j["split"]), []).append(j)
        jobs = [j for v in keep.values() for j in v[:limit]]
    return jobs


def jobs_idrid(limit):
    za = zipfile.ZipFile(SRC / "idrid" / "A.Segmentation.zip")
    zb = zipfile.ZipFile(SRC / "idrid" / "B.Disease_Grading.zip")
    jobs = []
    sets = {"train": ("a. Training Set", "a. IDRiD_Disease Grading_Training Labels.csv"), "test": ("b. Testing Set", "b. IDRiD_Disease Grading_Testing Labels.csv")}
    names_a = za.namelist()
    grp = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates", "SE": "4. Soft Exudates", "OD": "5. Optic Disc"}
    for sp, (folder, csvname) in sets.items():
        imgs = sorted(n for n in names_a if f"1. Original Images/{folder}/" in n and n.endswith(".jpg"))
        for n in imgs:
            stem = Path(n).stem
            masks = {}
            for k, g in grp.items():
                cand = f"A. Segmentation/2. All Segmentation Groundtruths/{folder}/{g}/{stem}_{k}.tif"
                masks[k] = ("A", cand) if cand in names_a else None
            jobs.append(dict(base(f"idrid_lesion__{sp}__{stem}", "idrid", sp, "lesion", stem + ".jpg", ann_bits=0b11111), file=("A", n), masks=masks))
        lab = pd.read_csv(zb.open(f"B. Disease Grading/2. Groundtruths/{csvname}"), encoding="utf-8-sig")
        lab = lab.iloc[:, :3]
        lab.columns = ["name", "dr", "dme"]
        lab = lab.dropna(subset=["dr"])
        for _, r in lab.iterrows():
            n = f"B. Disease Grading/1. Original Images/{folder}/{r['name']}.jpg"
            jobs.append(dict(base(f"idrid_grade__{sp}__{r['name']}", "idrid", sp, "grade", r["name"] + ".jpg", dr=int(r["dr"]), dme=int(r["dme"])), file=("B", n), masks=None))
    if limit:
        keep = {}
        for j in jobs:
            keep.setdefault((j["role"], j["split"]), []).append(j)
        jobs = [j for v in keep.values() for j in v[:limit]]
    return jobs


def jobs_deepdrid(limit):
    d = SRC / "deepdrid" / "regular_fundus_images"
    jobs = []
    for sp, folder, csvf in (("train", "regular-fundus-training", "regular-fundus-training.csv"), ("valid", "regular-fundus-validation", "regular-fundus-validation.csv")):
        t = pd.read_csv(d / folder / csvf)
        for _, r in t.iterrows():
            iid = r["image_id"]
            lv = r["left_eye_DR_Level"] if "_l" in iid else r["right_eye_DR_Level"]
            if pd.isna(lv):
                continue
            jobs.append(dict(base(f"deepdrid__{sp}__{iid}", "deepdrid", sp, "external", iid + ".jpg", dr=int(lv), group=f"deepdrid_p{r['patient_id']}", quality=int(r["Overall quality"])),
                             file=d / folder / "Images" / str(r["patient_id"]) / f"{iid}.jpg", masks=None))
    e = d / "Online-Challenge1&2-Evaluation"
    l1 = pd.read_excel(e / "Challenge1_labels.xlsx")
    l2 = pd.read_excel(e / "Challenge2_labels.xlsx").set_index("image_id")
    for _, r in l1.iterrows():
        iid = r["image_id"]
        pid = iid.split("_")[0]
        jobs.append(dict(base(f"deepdrid__eval__{iid}", "deepdrid", "eval", "external", iid + ".jpg", dr=int(r["DR_Levels"]), group=f"deepdrid_p{pid}", quality=int(l2.loc[iid, "Overall quality"])),
                         file=e / "Images" / pid / f"{iid}.jpg", masks=None))
    if limit:
        jobs = jobs[:limit * 3]
    return jobs


def load_job(job, zips):
    f = job["file"]
    if isinstance(f, tuple):
        with ZLOCK:
            data = zips[f[0]].read(f[1])
    else:
        data = Path(f).read_bytes()
    masks = None
    if job["masks"] is not None:
        masks = {}
        for k, v in job["masks"].items():
            if v is None:
                masks[k] = None
            elif isinstance(v, tuple):
                with ZLOCK:
                    masks[k] = zips[v[0]].read(v[1])
            else:
                masks[k] = Path(v).read_bytes() if Path(v).exists() else None
    out = dict(job)
    out["data"], out["masks"] = data, masks
    return out


def hamming_pairs(a_hex, b_hex, thr):
    A = np.frombuffer(b"".join(bytes.fromhex(h) for h in a_hex), np.uint64).reshape(len(a_hex), 4)
    B = np.frombuffer(b"".join(bytes.fromhex(h) for h in b_hex), np.uint64).reshape(len(b_hex), 4)
    pairs = []
    for i in range(0, len(A), 256):
        d = np.bitwise_count(A[i:i + 256, None, :] ^ B[None, :, :]).sum(-1)
        ii, jj = np.nonzero(d <= thr)
        pairs += [(i + int(x), int(y), int(d[x, y])) for x, y in zip(ii, jj)]
    return pairs


def apply_rules(df, summary):
    ex = df["excluded"].copy()
    seg = set(df[(df.source == "ddr") & (df.role == "lesion")]["name"])
    m = (df.source == "ddr") & (df.role == "grade")
    ex[m & df["name"].isin(seg)] = "in_ddr_seg"
    ex[m & (df.dr == 5) & (ex == "")] = "ungradable"
    segi = df[(df.source == "idrid") & (df.role == "lesion")]
    gri = df[(df.source == "idrid") & (df.role == "grade")]
    pairs = hamming_pairs(segi.dh.tolist(), gri.dh.tolist(), NEAR)
    hit = {gri.index[j] for _, j, _ in pairs}
    for j in hit:
        ex[j] = "matches_idrid_seg"
    summary["idrid_seg_vs_grade_matches"] = len(hit)
    pref = {"test": 0, "eval": 0, "valid": 1, "train": 2}
    for src in ("ddr", "idrid"):
        g = df[(df.source == src) & (df.role == "grade") & (ex == "")]
        for _, grp in g.groupby("sha1"):
            if len(grp) < 2:
                continue
            if grp.dr.nunique() > 1:
                ex[grp.index] = "dup_conflict"
            else:
                order = sorted(grp.index, key=lambda i: (pref[df.at[i, "split"]], df.at[i, "uid"]))
                for i in order[1:]:
                    ex[i] = "dup_copy"
    srcs = ["ddr", "idrid", "deepdrid"]
    cross = 0
    for ia in range(len(srcs)):
        for ib in range(ia + 1, len(srcs)):
            A = df[df.source == srcs[ia]]
            B = df[df.source == srcs[ib]]
            for i, j, _ in hamming_pairs(A.dh.tolist(), B.dh.tolist(), NEAR):
                a, b = A.index[i], B.index[j]
                for x in (a, b):
                    if df.at[x, "split"] in ("test", "eval") or df.at[x, "role"] == "external":
                        if ex[x] == "":
                            ex[x] = "cross_dup"
                            cross += 1
    summary["cross_dataset_dup_dropped"] = cross
    df["excluded"] = ex
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="per (role, split) image cap, for a quick test")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    zips = {"A": zipfile.ZipFile(SRC / "idrid" / "A.Segmentation.zip"), "B": zipfile.ZipFile(SRC / "idrid" / "B.Disease_Grading.zip")}
    jobs = jobs_idrid(a.limit) + jobs_deepdrid(a.limit) + jobs_ddr(a.limit)
    print(f"{len(jobs)} images to process", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    def run(j):
        return process(load_job(j, zips))
    with ThreadPoolExecutor(a.threads) as ex:
        for i, r in enumerate(ex.map(run, jobs), 1):
            rows.append(r)
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    summary = {}
    df = apply_rules(df, summary)
    df.to_csv(OUT / "meta.csv", index=False)
    kept = df[df.excluded == ""]
    summary["rows"] = len(df)
    summary["kept_by_source_role_split"] = {f"{k[0]}|{k[1]}|{k[2]}": int(v) for k, v in kept.groupby(["source", "role", "split"]).size().items()}
    summary["excluded_by_reason"] = {k: int(v) for k, v in df[df.excluded != ""].groupby("excluded").size().items()}
    summary["dr_counts_kept_grade"] = {f"{k[0]}|{k[1]}": {int(g): int(c) for g, c in v.value_counts().sort_index().items()} for k, v in kept[kept.role != "lesion"].groupby(["source", "split"]).dr}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"ALL DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
