import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PARENT = ROOT / "data" / "papila" / "raw"
OUT = ROOT / "data" / "papila_cache"
CANVAS = (768, 1024)
PARTS = ("disc1", "cup1", "disc2", "cup2")


def raw_root():
    c = sorted(p for p in RAW_PARENT.iterdir() if p.is_dir() and p.name.startswith("PapilaDB"))
    if len(c) != 1:
        raise SystemExit(f"expected exactly one PapilaDB-* folder in {RAW_PARENT}, found {len(c)}")
    return c[0]


def polygon_mask(path, H, W):
    if not path.exists():
        return None
    pts = np.loadtxt(path, ndmin=2)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return None
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m > 0


def largest_component_height(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0
    return int(st[1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), cv2.CC_STAT_HEIGHT])


def clinical(root):
    rows = {}
    for eye, f in (("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")):
        d = pd.read_excel(root / "ClinicalData" / f, header=None, skiprows=3)
        for _, r in d.iterrows():
            pid = re.sub(r"\D", "", str(r[0]))
            if pid:
                rows[f"RET{int(pid):03d}{eye}"] = dict(age=r[1], gender=r[2], diagnosis=r[3])
    return rows


def main():
    t0 = time.time()
    root = raw_root()
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in (root / "FundusImages").iterdir() if p.suffix.lower() == ".jpg")
    clin = clinical(root)
    n = len(imgs)
    print(n, "images;", len(clin), "clinical rows", flush=True)
    ch, cw = CANVAS
    arrs = {"img": np.lib.format.open_memmap(OUT / "PAPILA_img.npy", mode="w+", dtype=np.uint8, shape=(n, ch, cw, 3))}
    for p in PARTS:
        arrs[p] = np.lib.format.open_memmap(OUT / f"PAPILA_{p}.npy", mode="w+", dtype=bool, shape=(n, ch, cw))
    rows = []
    for i, f in enumerate(imgs):
        stem = f.stem
        im = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if im is None:
            raise SystemExit("cannot read " + str(f))
        H, W = im.shape[:2]
        s = min(ch / H, cw / W)
        h2, w2 = int(round(H * s)), int(round(W * s))
        canvas = np.zeros((ch, cw, 3), np.uint8)
        canvas[:h2, :w2] = cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA)[..., ::-1]
        arrs["img"][i] = canvas
        m = re.match(r"^(RET\d+)(OD|OS)$", stem)
        row = dict(id=f"PAPILA/{stem}", stem=stem, index=i, patient=m.group(1) if m else stem, eye=m.group(2) if m else "", H=H, W=W)
        row["group"] = row["patient"]
        heights, okc = {}, True
        for p in PARTS:
            part, e = p[:-1], p[-1]
            mk = polygon_mask(root / "ExpertsSegmentations" / "Contours" / f"{stem}_{part}_exp{e}.txt", H, W)
            if mk is None:
                heights[p] = 0
                okc = False
                continue
            heights[p] = largest_component_height(mk)
            small = np.zeros((ch, cw), bool)
            small[:h2, :w2] = cv2.resize(mk.astype(np.uint8) * 255, (w2, h2), interpolation=cv2.INTER_AREA) > 127
            arrs[p][i] = small
        for e in (1, 2):
            dh, cu = heights[f"disc{e}"], heights[f"cup{e}"]
            row[f"disc_h{e}"], row[f"cup_h{e}"] = dh, cu
            row[f"vcdr{e}"] = cu / dh if (dh > 0 and cu > 0 and cu <= dh) else np.nan
        row["valid"] = int(okc and not np.isnan(row["vcdr1"]) and not np.isnan(row["vcdr2"]))
        c = clin.get(stem, {})
        row["age"], row["gender"], row["diagnosis"] = c.get("age", np.nan), c.get("gender", np.nan), c.get("diagnosis", np.nan)
        rows.append(row)
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n} | {(time.time() - t0) / 60:.1f} min", flush=True)
    for a in arrs.values():
        a.flush()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "meta.csv", index=False)
    v = df[df.valid == 1]
    inside = []
    for p_cup, p_disc in (("cup1", "disc1"), ("cup2", "disc2")):
        inside.append(float(np.mean([(arrs[p_cup][i] & arrs[p_disc][i]).sum() / max(arrs[p_cup][i].sum(), 1) for i in v["index"]])))
    summ = dict(images=int(n), valid=int(len(v)), excluded=int(n - len(v)), patients=int(df.patient.nunique()),
                mean_abs_vcdr_diff_between_experts=float((v.vcdr1 - v.vcdr2).abs().mean()), mean_vcdr=[float(v.vcdr1.mean()), float(v.vcdr2.mean())],
                cup_inside_disc_share=inside, diagnosis_counts={str(k): int(c) for k, c in df.diagnosis.value_counts().items()},
                image_sizes={f"{a}x{b}": int(c) for (a, b), c in df.groupby(["W", "H"]).size().items()})
    json.dump(summ, open(OUT / "meta_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
