import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dr_cache as B

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "anat_cache"
SIZE = B.SIZE
BIT = dict(OD=4, OC=5, VESSEL=6)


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


def pack(masks, box, h, w):
    out = np.zeros((SIZE, SIZE), np.uint8)
    for bit, (m, thr) in masks.items():
        r = B.to_square(m.astype(np.float32), box, cv2.INTER_AREA)
        out |= (r >= thr).astype(np.uint8) << bit
    return out


def save(uid, img_rgb, masks, masks2=None):
    h, w = img_rgb.shape[:2]
    box = fundus_box(img_rgb)
    sq = B.to_square(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), box, cv2.INTER_AREA)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "images" / f"{uid}.jpg"), sq, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(OUT / "masks" / f"{uid}.png"), pack(masks, box, h, w))
    m2 = ""
    if masks2 is not None:
        cv2.imwrite(str(OUT / "masks" / f"{uid}_e2.png"), pack(masks2, box, h, w))
        m2 = f"masks/{uid}_e2.png"
    return dict(path=f"images/{uid}.jpg", mask=f"masks/{uid}.png", mask2=m2, orig_w=w, orig_h=h, dh=B.dhash(sq), sha1="")


def fives_rows():
    s = pd.read_csv(ROOT / "data" / "fives_samples.csv")
    s = s[s.dataset == "fives"]
    rows = []
    rng = np.random.default_rng(0)
    tr = s[(s.split == "train") & (s.usable == True)]
    val_ids = set()
    for cls in "adgn":
        ids = sorted(tr[tr.id.str.endswith("_" + cls)].id)
        val_ids |= set(rng.choice(ids, size=min(25, len(ids)), replace=False))
    for _, r in s.iterrows():
        if not bool(r.usable):
            rows.append(dict(uid=f"fives__{r.id}", source="fives", split="unusable", role="anat", name=r.id, camera="fives", group=r.id, ann_bits=1 << BIT["VESSEL"], excluded=str(r.note)))
            continue
        img = cv2.cvtColor(cv2.imread(str(ROOT / "data" / r.image)), cv2.COLOR_BGR2RGB)
        ves = cv2.imread(str(ROOT / "data" / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127
        sp = "test" if r.split == "test" else ("valid" if r.id in val_ids else "train")
        uid = f"fives__{sp}__{r.id}"
        meta = save(uid, img, {BIT["VESSEL"]: (ves, 0.15)})
        rows.append(dict(uid=uid, source="fives", split=sp, role="anat", name=r.id, camera="fives", group=r.id, ann_bits=1 << BIT["VESSEL"], excluded="", **meta))
    return rows


def chaksu_rows():
    base = ROOT / "data" / "chaksu_cache"
    cm = pd.read_csv(base / "meta.csv")
    rng = np.random.default_rng(0)
    blocks = sorted(set(cm[(cm.split == "Train") & (cm.valid == 1)].group))
    val_blocks = set(rng.choice(blocks, size=max(int(round(0.15 * len(blocks))), 1), replace=False))
    rows = []
    for cam in ("Remidio", "Forus", "Bosch"):
        img = np.load(base / f"{cam}_img.npy", mmap_mode="r")
        dsc = np.load(base / f"{cam}_disc.npy", mmap_mode="r")
        cup = np.load(base / f"{cam}_cup.npy", mmap_mode="r")
        for _, r in cm[cm.camera == cam].iterrows():
            sp = "test" if r.split == "Test" else ("valid" if r.group in val_blocks else "train")
            uid = f"chaksu__{sp}__{cam}_{r.stem}"
            if int(r.valid) != 1:
                rows.append(dict(uid=uid, source="chaksu", split=sp, role="anat", name=r.stem, camera=cam, group=r.group, ann_bits=(1 << 4) | (1 << 5), excluded="invalid_in_chaksu_cache"))
                continue
            i = int(r["index"])
            meta = save(uid, np.array(img[i]), {BIT["OD"]: (np.array(dsc[i]), 0.5), BIT["OC"]: (np.array(cup[i]), 0.5)})
            rows.append(dict(uid=uid, source="chaksu", split=sp, role="anat", name=r.stem, camera=cam, group=r.group, ann_bits=(1 << 4) | (1 << 5), excluded="", **meta))
    return rows


def papila_rows():
    base = ROOT / "data" / "papila_cache"
    pm = pd.read_csv(base / "meta.csv")
    img = np.load(base / "PAPILA_img.npy", mmap_mode="r")
    arr = {k: np.load(base / f"PAPILA_{k}.npy", mmap_mode="r") for k in ("disc1", "cup1", "disc2", "cup2")}
    rows = []
    for _, r in pm.iterrows():
        i = int(r["index"])
        uid = f"papila__test__{r.stem}"
        meta = save(uid, np.array(img[i]), {BIT["OD"]: (np.array(arr["disc1"][i]), 0.5), BIT["OC"]: (np.array(arr["cup1"][i]), 0.5)},
                    {BIT["OD"]: (np.array(arr["disc2"][i]), 0.5), BIT["OC"]: (np.array(arr["cup2"][i]), 0.5)})
        rows.append(dict(uid=uid, source="papila", split="test", role="external", name=r.stem, camera="papila", group=r.patient, ann_bits=(1 << 4) | (1 << 5), excluded="", **meta))
    return rows


def main():
    t0 = time.time()
    rows = []
    for name, fn in (("FIVES", fives_rows), ("Chaksu", chaksu_rows), ("PAPILA", papila_rows)):
        rows += fn()
        print(f"{name}: {len(rows)} rows so far, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    for c in ("path", "mask", "mask2", "dh", "sha1"):
        df[c] = df[c].fillna("")
    df["excluded"] = df["excluded"].fillna("")
    dr = pd.read_csv(ROOT / "data" / "dr_cache" / "meta.csv").fillna({"excluded": ""})
    dr = dr[dr.excluded == ""]
    keep = df[(df.excluded == "") & (df.dh != "")]
    pairs = B.hamming_pairs(keep.dh.tolist(), dr.dh.tolist(), B.NEAR)
    cross = 0
    for i, j, _ in pairs:
        x = keep.index[i]
        if df.at[x, "split"] in ("test",) or df.at[x, "role"] == "external":
            df.at[x, "excluded"] = "cross_dup"
            cross += 1
    df.to_csv(OUT / "meta.csv", index=False)
    kept = df[df.excluded == ""]
    summary = dict(rows=len(df), cross_dup_pairs=len(pairs), cross_dup_dropped=cross,
                   kept={f"{k[0]}|{k[1]}|{k[2]}": int(v) for k, v in kept.groupby(["source", "role", "split"]).size().items()},
                   excluded={k: int(v) for k, v in df[df.excluded != ""].groupby("excluded").size().items()})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"ALL DONE {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
