import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "chaksu"
OUT = ROOT / "data" / "chaksu_cache"
CAMERAS = ("Remidio", "Forus", "Bosch")
SPLITS = ("Train", "Test")
LONG = 1024
CANVAS = {"Remidio": (1024, 768), "Forus": (768, 1024), "Bosch": (768, 1024)}
EXPERTS = (1, 2, 3, 4, 5)


def stem_number(stem):
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else -1


def list_images():
    rows = []
    for cam in CAMERAS:
        for sp in SPLITS:
            d = RAW / "images" / sp / cam
            for f in sorted(d.iterdir()):
                rows.append(dict(camera=cam, split=sp, stem=f.stem, file=f.name, key=stem_number(f.stem)))
    return rows


def largest_component_stats(mask):
    if not mask.any():
        return 0, 0, 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0, 0, 0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return int(st[k, cv2.CC_STAT_HEIGHT]), int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_AREA])


def work(job):
    cam, sp, stem, file = job
    img = cv2.imread(str(RAW / "images" / sp / cam / file), cv2.IMREAD_COLOR)
    if img is None:
        return dict(error="cannot read image " + file)
    H, W = img.shape[:2]
    ch, cw = CANVAS[cam]
    s = min(ch / H, cw / W)
    h2, w2 = int(round(H * s)), int(round(W * s))
    small = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)[..., ::-1]
    canvas = np.zeros((ch, cw, 3), np.uint8)
    canvas[:h2, :w2] = small
    res = dict(img=canvas, H=H, W=W, h2=ch, w2=cw, heights={}, fitted=int((h2, w2) != (ch, cw)))
    votes = {"Disc": np.zeros((ch, cw), np.uint8), "Cup": np.zeros((ch, cw), np.uint8)}
    for e in EXPERTS:
        for part in ("Disc", "Cup"):
            p = RAW / "masks" / sp / f"Expert {e}" / cam / part / (stem + ".png")
            if not p.exists():
                res["heights"][(e, part)] = None
                continue
            m = np.array(Image.open(p)) > 0
            if m.shape != (H, W):
                res["heights"][(e, part)] = None
                continue
            res["heights"][(e, part)] = largest_component_stats(m)
            votes[part][:h2, :w2] += (cv2.resize(m.astype(np.uint8) * 255, (w2, h2), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    res["disc"] = votes["Disc"] >= 3
    res["cup"] = (votes["Cup"] >= 3) & res["disc"]
    return res


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    items = list_images()
    print(len(items), "images listed", flush=True)
    meta = []
    if True:
        for cam in CAMERAS:
            its = [r for r in items if r["camera"] == cam]
            its.sort(key=lambda r: (r["split"], r["key"], r["stem"]))
            first = None
            n = len(its)
            arrs = {}
            for i, res in enumerate(map(work, [(r["camera"], r["split"], r["stem"], r["file"]) for r in its])):
                if "error" in res:
                    raise SystemExit(res["error"])
                if first is None:
                    shape = (n, res["h2"], res["w2"])
                    arrs["img"] = np.lib.format.open_memmap(OUT / f"{cam}_img.npy", mode="w+", dtype=np.uint8, shape=shape + (3,))
                    arrs["disc"] = np.lib.format.open_memmap(OUT / f"{cam}_disc.npy", mode="w+", dtype=bool, shape=shape)
                    arrs["cup"] = np.lib.format.open_memmap(OUT / f"{cam}_cup.npy", mode="w+", dtype=bool, shape=shape)
                    first = res
                assert res["img"].shape[:2] == arrs["disc"].shape[1:], "mixed image sizes inside one camera"
                arrs["img"][i], arrs["disc"][i], arrs["cup"][i] = res["img"], res["disc"], res["cup"]
                r = its[i]
                row = dict(id=f"{cam}/{r['split']}/{r['stem']}", camera=cam, split=r["split"], stem=r["stem"], file=r["file"], key=r["key"], index=i, H=res["H"], W=res["W"], fitted=res["fitted"])
                m = re.match(r"^(P\d+)_", r["stem"])
                row["patient_label"] = m.group(1) if m else ""
                for e in EXPERTS:
                    dh = res["heights"].get((e, "Disc"))
                    ch = res["heights"].get((e, "Cup"))
                    row[f"disc_h{e}"], row[f"disc_w{e}"], row[f"disc_a{e}"] = dh if dh else (0, 0, 0)
                    row[f"cup_h{e}"], row[f"cup_w{e}"], row[f"cup_a{e}"] = ch if ch else (0, 0, 0)
                    row[f"has{e}"] = int(bool(dh) and bool(ch))
                meta.append(row)
                if (i + 1) % 100 == 0 or i + 1 == n:
                    print(f"  {cam}: {i + 1}/{n} | {(time.time() - t0) / 60:.1f} min", flush=True)
            for a in arrs.values():
                a.flush()
            del arrs
    df = pd.DataFrame(meta)
    ok = np.ones(len(df), bool)
    for e in EXPERTS:
        dh, ch = df[f"disc_h{e}"].values.astype(float), df[f"cup_h{e}"].values.astype(float)
        valid = (df[f"has{e}"].values == 1) & (dh > 0) & (ch > 0) & (ch <= dh)
        df[f"vcdr{e}"] = np.where(valid, ch / np.maximum(dh, 1), np.nan)
        ok &= valid
    df["valid"] = ok.astype(int)
    df["consensus"] = df[[f"vcdr{e}" for e in EXPERTS]].median(axis=1).where(df["valid"] == 1)
    group = []
    for (cam, sp), g in df.groupby(["camera", "split"]):
        g = g.sort_values(["key", "stem"])
        for k, idx in enumerate(g.index):
            lab = df.loc[idx, "patient_label"]
            group.append((idx, f"{cam}_{sp}_{lab}" if lab else f"{cam}_{sp}_b{k // 8}"))
    df["group"] = pd.Series(dict(group))
    df.to_csv(OUT / "meta.csv", index=False)
    pairs, close = 0, 0
    miss = 0
    for cam in CAMERAS:
        for sp in SPLITS:
            sub = df[(df.camera == cam) & (df.split == sp)].set_index("stem")
            for e in EXPERTS:
                p = RAW / "decision" / sp / f"Expert {e}" / f"{cam}.csv"
                if not p.exists():
                    miss += 1
                    continue
                d = pd.read_csv(p)
                d["stem"] = d["Images"].str.split("-").str[0].str.replace(r"\.(tif|jpg|jpeg|png)$", "", regex=True, case=False)
                d = d.drop_duplicates("stem").set_index("stem")
                common = sub.index.intersection(d.index)
                v = sub.loc[common, f"vcdr{e}"]
                ref = d.loc[common, "VCDR"]
                m = v.notna()
                pairs += int(m.sum())
                close += int(((v - ref).abs() <= 0.02)[m].sum())
    summ = dict(images=len(df), per_camera=df.groupby(["camera", "split"]).size().rename(lambda x: str(x)).to_dict() if False else {f"{c}/{s}": int(len(g)) for (c, s), g in df.groupby(["camera", "split"])},
                excluded={c: int((g.valid == 0).sum()) for c, g in df.groupby("camera")}, excluded_share={c: float((g.valid == 0).mean()) for c, g in df.groupby("camera")},
                v1_pairs=pairs, v1_within_0p02=close, v1_share=(close / pairs if pairs else None), missing_csv_files=miss)
    dev = {}
    for cam in CAMERAS:
        g = df[(df.camera == cam) & (df.split == "Train") & (df.valid == 1)]
        V = g[[f"vcdr{e}" for e in EXPERTS]].values
        d = []
        for k in range(5):
            d.append(np.abs(V[:, k] - np.median(np.delete(V, k, axis=1), axis=1)))
        dev[cam] = float(np.mean(d))
    summ["human_mean_abs_deviation_train"] = dev
    json.dump(summ, open(OUT / "meta_summary.json", "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float), flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
