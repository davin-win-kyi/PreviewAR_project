"""Viewport screenshots starting at given element ids.  usage: shot_at.py URL OUT_PREFIX WIDTH id [id ...]"""
import sys, time, base64
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
url, out, width, ids = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
o = Options()
for a in ("--headless=new", f"--window-size={width},1700", "--no-sandbox", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--hide-scrollbars"): o.add_argument(a)
d = webdriver.Chrome(options=o)
try:
    d.get(url); time.sleep(5)
    for i, el in enumerate(ids):
        d.execute_script(f"document.getElementById('{el}').scrollIntoView()"); time.sleep(1.5)
        png = d.execute_cdp_cmd("Page.captureScreenshot", {"format": "png"})
        open(f"{out}_{i}.png", "wb").write(base64.b64decode(png["data"]))
finally:
    d.quit()
