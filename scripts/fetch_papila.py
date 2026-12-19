import json
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "data" / "papila"
UA = {"User-Agent": "Mozilla/5.0"}


def api(url, data=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None, headers={**UA, **({"Content-Type": "application/json"} if data else {})})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = api("https://api.figshare.com/v2/articles/14798004")
    print("record:", rec["title"], "| licence:", rec.get("license"), "| files:", [(f["name"], f["size"]) for f in rec["files"]])
    json.dump(dict(id=rec["id"], title=rec["title"], doi=rec["doi"], license=rec.get("license"), files=[(f["name"], f["size"], f.get("computed_md5")) for f in rec["files"]]), open(OUT / "record.json", "w"), indent=1)
    for f in rec["files"]:
        dst = OUT / f["name"]
        part = dst.with_name(dst.name + ".part")
        if dst.exists() and dst.stat().st_size == f["size"]:
            print("have", f["name"])
            continue
        done = part.stat().st_size if part.exists() else 0
        t0 = time.time()
        while done < f["size"]:
            try:
                req = urllib.request.Request(f["download_url"], headers={**UA, "Range": f"bytes={done}-"})
                r = urllib.request.urlopen(req, timeout=120)
                with open(part, "ab") as fh:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        fh.write(b)
                        done += len(b)
                        if (done // (1 << 20)) % 20 == 0:
                            print(f"  {f['name']}: {done / 1e6:.0f}/{f['size'] / 1e6:.0f} MB | {done / 1e6 / max(time.time() - t0, 1):.2f} MB/s", flush=True)
            except Exception as e:
                print("  retry after error:", str(e)[:80], flush=True)
                time.sleep(10)
                done = part.stat().st_size if part.exists() else 0
        part.replace(dst)
        print("done", f["name"], flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
