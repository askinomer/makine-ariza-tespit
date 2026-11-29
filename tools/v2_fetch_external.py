"""Dış test veri setlerini Mendeley Data'dan indirir (yalnızca .mat ham dosyalar ve belgeler).

    python tools/v2_fetch_external.py --out data/v2/external/raw            # ikisi de
    python tools/v2_fetch_external.py --only ottawa --limit 2               # deneme

* ottawa — University of Ottawa Rolling-element Dataset (UORED-VAFCLS), y2px5tg92h sürüm 2, CC BY 4.0.
* fstf   — Sound Datasets of a Rolling Element Bearing under Various Operating Conditions, n9y9c7xrz3 sürüm 1, CC BY 4.0.

Her dosya için boyut ve sha256 doğrulanır; liste <out>/<ad>/files.json'a yazılır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

H = {"User-Agent": "Mozilla/5.0 (compatible; v2-fetch/1.0)"}
API = "https://data.mendeley.com/public-api/datasets"
SOURCES = {
    "ottawa": {"id": "y2px5tg92h", "version": 2, "keep": r"^3_MatLab_Raw_Data_Files .*\.mat$"},
    "fstf": {"id": "n9y9c7xrz3", "version": 1, "keep": r"(\.mat$|Appendix A\.pdf$)"},
}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=120) as r:
        return json.load(r)


def listing(ds: str, ver: int) -> list[dict]:
    folders = get(f"{API}/{ds}/folders/{ver}")
    name = {f["id"]: f["name"] for f in folders}
    parent = {f["id"]: f.get("parent_id") for f in folders}

    def path(i):
        p = []
        while i and i in name:
            p.append(name[i])
            i = parent[i]
        return "/".join(reversed(p))

    out = []
    for fid in ["root", *name]:
        for f in get(f"{API}/{ds}/files?folder_id={fid}&version={ver}"):
            out.append({"path": (path(fid) + "/" if fid != "root" else "") + f["filename"], "size": f["size"],
                        "sha256": f["content_details"]["sha256_hash"], "url": f["content_details"]["download_url"]})
    return out


def fetch(entry: dict, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size == entry["size"]:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(entry["url"], headers=H), timeout=300) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
    if dest.stat().st_size != entry["size"] or h.hexdigest() != entry["sha256"]:
        dest.unlink()
        raise IOError(f"{entry['path']}: boyut/sha256 uyuşmadı")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/v2/external/raw")
    ap.add_argument("--only", choices=list(SOURCES))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for name, src in SOURCES.items():
        if a.only and name != a.only:
            continue
        files = [f for f in listing(src["id"], src["version"]) if re.search(src["keep"], f["path"])]
        files = files[:a.limit] if a.limit else files
        root = Path(a.out) / name
        root.mkdir(parents=True, exist_ok=True)
        (root / "files.json").write_text(json.dumps({"dataset": src["id"], "version": src["version"],
                                                     "license": "CC BY 4.0", "files": files}, indent=1))
        for i, f in enumerate(files, 1):
            fetch(f, root / f["path"])
            print(f"[{name} {i}/{len(files)}] {f['path']}", flush=True)


if __name__ == "__main__":
    main()
