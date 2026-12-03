"""Full-page screenshots of the built report (desktop + phone), plus console errors."""
import sys, time, base64, json
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
url, out, width = sys.argv[1], sys.argv[2], int(sys.argv[3])
dark = len(sys.argv) > 4 and sys.argv[4] == "dark"
o = Options()
for a in ("--headless=new", f"--window-size={width},1200", "--no-sandbox", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--hide-scrollbars"):
    o.add_argument(a)
o.set_capability("goog:loggingPrefs", {"browser": "ALL"})
d = webdriver.Chrome(options=o)
try:
    if dark:
        d.execute_cdp_cmd("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "dark"}]})
    d.get(url); time.sleep(6)
    h = d.execute_script("return document.documentElement.scrollHeight")
    sw = d.execute_script("return document.documentElement.scrollWidth")
    print("page height", h, "scrollWidth", sw, "viewport", width)
    d.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": width, "height": h, "deviceScaleFactor": 1, "mobile": width < 600})
    time.sleep(2)
    png = d.execute_cdp_cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
    open(out, "wb").write(base64.b64decode(png["data"]))
    for e in d.get_log("browser"):
        if e["level"] in ("SEVERE", "WARNING"): print(e["level"], e["message"][:300])
finally:
    d.quit()
