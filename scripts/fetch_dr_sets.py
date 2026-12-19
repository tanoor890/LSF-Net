import argparse
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "dr_sets"
UA = {"User-Agent": "python-urllib/3.12"}
LOCK = threading.Lock()


def http_json(url, timeout=60):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout))


def download(url, dest: Path, size=None, tries=6):
    if dest.exists() and size is not None and dest.stat().st_size == size:
        return "skip", dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    n += len(b)
            if size is not None and n != size:
                raise IOError(f"size {n} != expected {size}")
            tmp.replace(dest)
            return "ok", n
        except Exception as e:
            err = e
            time.sleep(2 + 3 * k)
    raise RuntimeError(f"failed {url}: {err}")


def run_pool(jobs, workers, label):
    done = got = 0
    total = sum(j[2] or 0 for j in jobs)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(download, *j) for j in jobs]
        for f in as_completed(futs):
            st, n = f.result()
            done += 1
            got += n if st == "ok" else 0
            if done % 200 == 0 or done == len(jobs):
                with LOCK:
                    print(f"[{label}] {done}/{len(jobs)} files, {got / 1e9:.2f} GB new, {time.time() - t0:.0f}s", flush=True)


def hf_jobs(repo, dest_dir, keep=lambda p: True):
    info = http_json(f"https://huggingface.co/api/datasets/{repo}?blobs=true")
    jobs = []
    for s in info["siblings"]:
        p = s["rfilename"]
        if p.startswith(".git") or not keep(p):
            continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
        jobs.append((url, dest_dir / p, s.get("size")))
    return jobs


def github_jobs(owner, repo, dest_dir, branch="master", keep=lambda p: True):
    tree = http_json(f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1")
    jobs = []
    for t in tree["tree"]:
        if t["type"] != "blob" or not keep(t["path"]):
            continue
        url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{urllib.parse.quote(t['path'])}"
        jobs.append((url, dest_dir / t["path"], t.get("size")))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["ddr", "idrid", "deepdrid"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for w in a.which:
        if w == "ddr":
            jobs = hf_jobs("ctmedtech/DDR-dataset", OUT / "ddr", keep=lambda p: not p.startswith(("rm_images",)))
        elif w == "idrid":
            jobs = hf_jobs("MahsaTorki/IDRiD_Dataset", OUT / "idrid", keep=lambda p: p.endswith(".zip"))
        elif w == "deepdrid":
            jobs = github_jobs("deepdrdoc", "DeepDRiD", OUT / "deepdrid", keep=lambda p: not p.startswith("ultra-widefield_images"))
        else:
            sys.exit(f"unknown set {w}")
        print(f"[{w}] {len(jobs)} files, {sum(j[2] or 0 for j in jobs) / 1e9:.2f} GB", flush=True)
        run_pool(jobs, a.workers, w)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
