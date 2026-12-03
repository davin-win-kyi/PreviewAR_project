"""List elements wider than the viewport at phone width (headless Chrome)."""
import sys, time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
o = Options()
for a in ("--headless=new", "--window-size=400,900", "--no-sandbox", "--hide-scrollbars"): o.add_argument(a)
d = webdriver.Chrome(options=o)
try:
    d.get(sys.argv[1]); time.sleep(4)
    d.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": 400, "height": 900, "deviceScaleFactor": 1, "mobile": True})
    time.sleep(2)
    res = d.execute_script("""
      const W = document.documentElement.clientWidth, out = [];
      for (const e of document.querySelectorAll('body *')) {
        const r = e.getBoundingClientRect();
        if (r.right > W + 1 && r.width > 0) {
          let p = e.parentElement, clipped = false;
          while (p) { const s = getComputedStyle(p); if (/(auto|scroll|hidden)/.test(s.overflowX)) { clipped = true; break; } p = p.parentElement; }
          if (!clipped) out.push(e.tagName + (e.id ? '#' + e.id : '') + '.' + (e.className && e.className.baseVal === undefined ? e.className : '') + ' right=' + Math.round(r.right));
        }
      }
      return [W, document.documentElement.scrollWidth, out.slice(0, 15)];
    """)
    print(res)
finally:
    d.quit()
