"""Download each run 3 product's listing photos with the PreviewAR-Scraping scraper's own
page-loading and image-collection functions. Photos only: the scraper's dimension step (which
calls Gemini) is never run, and GEMINI_API_KEY is set to a placeholder before import.

usage: scrape_photos.py OUT_DIR NAME [NAME ...]
"""
import json, os, sys, time, traceback
os.environ["GEMINI_API_KEY"] = "unused-placeholder"
sys.path.insert(0, os.path.expanduser("~/PreviewAR-Scraping"))
import scraper as S
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

RUN3 = json.load(open("/home/davin123/PreviewAR_project/cache/outputs_preprocessing/impainted_images.json"))["impainted_images"]
BY_NAME = {r["name"]: r for r in RUN3}
SCROLL = """
var done = arguments[0]; var total = document.body.scrollHeight;
var step = Math.max(300, Math.floor(total / 20)); var pos = 0;
function tick(){ window.scrollTo(0,pos); pos += step;
  if (pos < total) { requestAnimationFrame(tick); } else { window.scrollTo(0,0); setTimeout(done, 800); } }
requestAnimationFrame(tick);"""


def one(out_dir, name):
    rec = BY_NAME[name]
    url = S._canonicalize_amazon_url(rec["url"]) if rec["site"] == "amazon" else rec["url"]
    site = S._detect_site(url)
    pdir = os.path.join(out_dir, name)
    t0 = time.time()
    drv = S._build_driver(True)
    try:
        try:
            drv.get(url)
        except S.TimeoutException:
            pass
        wait = WebDriverWait(drv, 20)
        wait.until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        if site == "amazon":
            S._ensure_amazon_product_page(drv, wait, os.path.join(out_dir, "_diagnostics"))
        try:
            drv.execute_async_script(SCROLL)
        except Exception:
            pass
        schema = S._find_product_schema(S._extract_json_ld(drv))
        urls = S._collect_image_urls(drv, site, schema)
        title = drv.title
    finally:
        drv.quit()
    images = S._download_all_images(urls, os.path.join(pdir, "images"))
    out = {"name": name, "url": rec["url"], "object_type": rec["object_type"], "site": rec["site"],
           "page_title": title, "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "runtime_seconds": round(time.time() - t0, 2), "images": images}
    json.dump(out, open(os.path.join(pdir, "product.json"), "w"), indent=2)
    return out


if __name__ == "__main__":
    out_dir = sys.argv[1]
    for n in sys.argv[2:]:
        if os.path.exists(os.path.join(out_dir, n, "product.json")):
            print(n, "already done", flush=True); continue
        try:
            o = one(out_dir, n)
            print(n, "ok", sum("local_path" in i for i in o["images"]), "/", len(o["images"]), "images |", o["page_title"][:70], flush=True)
        except Exception as e:
            print(n, "FAIL", type(e).__name__, str(e)[:200], flush=True)
        time.sleep(3)
