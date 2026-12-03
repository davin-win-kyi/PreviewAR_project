"""One render pass of the final page: desktop shots at section ids plus a phone-width shot; prints console errors and overflow."""
import sys, time, base64, json
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
url, out = sys.argv[1], sys.argv[2]
def run(width, ids, tag):
    o = Options()
    for a in ("--headless=new", f"--window-size={width},1500", "--no-sandbox", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--hide-scrollbars"): o.add_argument(a)
    o.set_capability("goog:loggingPrefs", {"browser": "ALL"})
    d = webdriver.Chrome(options=o)
    try:
        d.get(url); time.sleep(6)
        sw = d.execute_script("return [document.documentElement.scrollWidth, document.documentElement.clientWidth, document.body.scrollHeight]")
        print(tag, "scrollWidth/clientWidth/height", sw)
        for e in d.get_log("browser"):
            if e["level"] in ("SEVERE", "WARNING"): print(tag, "console", e["level"], e["message"][:200])
        for i, el in enumerate(ids):
            d.execute_script(f"document.getElementById('{el}').scrollIntoView()"); time.sleep(2)
            png = d.execute_cdp_cmd("Page.captureScreenshot", {"format": "png"})
            open(f"{out}_{tag}_{i}.png", "wb").write(base64.b64decode(png["data"]))
    finally:
        d.quit()
run(1280, ["title", "h-cats", "h-tests", "h-3d", "h-setup"], "desk")
run(400, ["title", "h-runs", "h-tests"], "phone")
