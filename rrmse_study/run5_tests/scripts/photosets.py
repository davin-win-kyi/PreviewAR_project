"""Match a scraper output folder to run 3's 50 products and list each product's listing photos.

usage: python photosets.py <scraper_folder> <out.json> [sheets_dir]
Writes {name: {"url", "dims", "photos": [abs paths], "scraped_name", "scraped_dims"}} and, if asked,
one contact sheet per category (numbered thumbnails) for checking by eye.
"""
import json, re, sys
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image, ImageDraw

ROOT = Path("/home/davin123/PreviewAR_project")


def key(url: str) -> str:
    u = urlparse(url)
    host = u.netloc.lower().replace("www.", "")
    m = re.search(r"/dp/([A-Z0-9]{10})", u.path) or re.search(r"/itm/(\d+)", u.path)
    if m:
        return f"{host}:{m.group(1)}"
    m = re.search(r"-(\d{8})/?$", u.path)  # IKEA article number
    if m and "ikea" in host:
        return f"ikea:{m.group(1)}"
    return host + u.path.rstrip("/")


def load_products(folder: Path):
    out = []
    for f in sorted(folder.rglob("all_products*.json")):
        d = json.loads(f.read_text())
        prods = d["products"] if isinstance(d, dict) else d
        for p in prods:
            out.append((f.parent, p))
    return out


def resolve(base: Path, folder: Path, lp: str):
    for c in (Path(lp), base / lp, base.parent / lp, folder / lp, folder / Path(lp).relative_to(Path(lp).parts[0]) if len(Path(lp).parts) > 1 else folder / lp):
        try:
            if c.exists():
                return c.resolve()
        except Exception:
            pass
    # fall back to a search by the last three path parts
    tail = Path(*Path(lp).parts[-3:])
    hits = list(folder.rglob(tail.name))
    hits = [h for h in hits if h.as_posix().endswith(tail.as_posix())]
    return hits[0].resolve() if hits else None


def main():
    folder = Path(sys.argv[1]).resolve()
    run3 = json.loads((ROOT / "cache/outputs_preprocessing/impainted_images.json").read_text())["impainted_images"]
    by_key = {key(r["url"]): r for r in run3}
    res = {}
    for base, p in load_products(folder):
        r = by_key.get(key(p.get("url", "")))
        if not r:
            continue
        photos = []
        for im in p.get("images", []):
            q = resolve(base, folder, im.get("local_path", ""))
            if q and q not in photos:
                photos.append(q)
        prev = res.get(r["name"])
        if prev and len(prev["photos"]) >= len(photos):
            continue
        res[r["name"]] = {"url": r["url"], "dims": r["standardized_dimensions"], "photos": [str(x) for x in photos],
                          "scraped_name": p.get("name"), "scraped_dims": p.get("standardized_dimensions")}
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    missing = [r["name"] for r in run3 if r["name"] not in res]
    print(f"matched {len(res)}/50; photos {sum(len(v['photos']) for v in res.values())}; missing {missing}")
    if len(sys.argv) > 3:
        sheets = Path(sys.argv[3]); sheets.mkdir(parents=True, exist_ok=True)
        cats = sorted({n.split('#')[0] for n in res})
        for c in cats:
            rows = [(n, v) for n, v in sorted(res.items()) if n.startswith(c + "#")]
            T = 150; ncol = max(len(v["photos"]) for _, v in rows)
            sheet = Image.new("RGB", (90 + ncol * (T + 4), len(rows) * (T + 4)), "white")
            dr = ImageDraw.Draw(sheet)
            for i, (n, v) in enumerate(rows):
                dr.text((4, i * (T + 4) + T // 2), n, fill="black")
                for j, ph in enumerate(v["photos"]):
                    try:
                        im = Image.open(ph).convert("RGB"); im.thumbnail((T, T))
                    except Exception:
                        continue
                    x, y = 90 + j * (T + 4), i * (T + 4)
                    sheet.paste(im, (x, y)); dr.text((x + 2, y + 2), str(j), fill="red")
            sheet.save(sheets / f"{c}.jpg", quality=85)


if __name__ == "__main__":
    main()
