import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "chaksu"
FILES = {"Train": 37875672, "Test": 37875687}
UA = "Mozilla/5.0"


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.resolve()

    def resolve(self):
        for k in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": UA})
                r = urllib.request.urlopen(req, timeout=60)
                self.final = r.geturl()
                self.size = int(r.headers["Content-Range"].split("/")[1])
                return
            except Exception:
                time.sleep(5 * (k + 1))
        raise RuntimeError("cannot resolve " + self.url)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    BLOCK = 8 << 20

    def _block(self, k):
        cache = self.__dict__.setdefault("_cache", {})
        if k in cache:
            return cache[k]
        a = k * self.BLOCK
        b = min(a + self.BLOCK, self.size) - 1
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.final, headers={"Range": f"bytes={a}-{b}", "User-Agent": UA})
                d = urllib.request.urlopen(req, timeout=240).read()
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(3 * (attempt + 1))
                self.resolve()
        else:
            raise RuntimeError("range read failed")
        if len(cache) >= 6:
            cache.pop(next(iter(cache)))
        cache[k] = d
        return d

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        out, pos, end = [], self.pos, self.pos + n
        while pos < end:
            k = pos // self.BLOCK
            blk = self._block(k)
            off = pos - k * self.BLOCK
            take = min(end - pos, len(blk) - off)
            out.append(blk[off:off + take])
            pos += take
        self.pos = end
        return b"".join(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def want(name):
    if "__MACOSX" in name or ".DS_Store" in name or name.endswith("/"):
        return None
    p = name.split("/")
    if len(p) < 3:
        return None
    if p[1].startswith("1.0"):
        return "images/" + "/".join([p[0]] + p[2:])
    if p[1].startswith("3.0") and name.lower().endswith((".tif", ".tiff", ".png")):
        stem = name.rsplit(".", 1)[0]
        return "masks/" + "/".join([p[0]] + stem.split("/")[2:]) + ".png"
    if p[1].startswith("6.0") and name.lower().endswith((".csv", ".xls", ".xlsx")):
        return "decision/" + "/".join([p[0]] + p[2:])
    return None


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "chaksu_fetch.log", "a", encoding="utf-8")
    def say(m):
        line = time.strftime("%H:%M:%S ") + m
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    for split, fid in FILES.items():
        say(f"== {split}: reading the zip directory")
        z = zipfile.ZipFile(io.BufferedReader(RemoteFile(f"https://ndownloader.figshare.com/files/{fid}"), buffer_size=1 << 20))
        items = [(i, want(i.filename)) for i in z.infolist()]
        items = [(i, t) for i, t in items if t]
        items.sort(key=lambda x: x[0].header_offset)
        if limit:
            seen, keep = {}, []
            for i, t in items:
                k = t.split("/")[0]
                seen[k] = seen.get(k, 0) + 1
                if seen[k] <= limit:
                    keep.append((i, t))
            items = keep
        todo = [(i, t) for i, t in items if not (OUT / t).exists()]
        say(f"{split}: {len(items)} wanted members, {len(todo)} still to fetch")
        t0, done, nbytes = time.time(), 0, 0
        for i, t in todo:
            dst = OUT / t
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(i)
            nbytes += i.compress_size
            tmp = dst.with_name(dst.name + ".part")
            if t.startswith("masks/"):
                a = np.array(Image.open(io.BytesIO(data)))
                if a.ndim == 3:
                    a = a[..., 0]
                Image.fromarray(a > 127).save(tmp, format="PNG", optimize=True)
            else:
                tmp.write_bytes(data)
            tmp.replace(dst)
            done += 1
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                say(f"{split}: {done}/{len(todo)} | {nbytes / 1e6:.0f} MB compressed read | {nbytes / 1e6 / max(el, 1):.2f} MB/s | ETA {(len(todo) - done) * el / done / 60:.0f} min")
        say(f"== {split} finished")
    say("ALL DONE")


if __name__ == "__main__":
    main()
