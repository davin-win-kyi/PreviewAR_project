"""Denoise run 5's 50 Hunyuan inputs two ways, keeping each image's alpha:
  scunet  - SCUNet (real-noise PSNR model, blind; also removes JPEG artifacts)
  nlm     - OpenCV non-local means (h=5)
The RGB is composited on white first, as Hunyuan's image processor does."""
import sys, json
from pathlib import Path
sys.path.insert(0, "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5/pylib")
import numpy as np, torch, cv2
from PIL import Image
from common import NAMES, RUN5_IMG
OUT = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/inputs")
from spandrel import ModelLoader
net = ModelLoader(device="cuda").load_from_file(str(Path.home() / ".cache/scunet/scunet_color_real_psnr.pth")).eval()
print("loaded", net.architecture.name, net.purpose)

def psnr(a, b, m):
    d = (a.astype(np.float64) - b.astype(np.float64))[m]; return 10 * np.log10(255 ** 2 / max((d ** 2).mean(), 1e-12))

stats = {}
for n in NAMES:
    a = np.asarray(Image.open(RUN5_IMG[n]).convert("RGBA")); al = a[..., 3:4].astype(np.float32) / 255
    rgb = (a[..., :3].astype(np.float32) * al + 255 * (1 - al)).round().astype(np.uint8)
    with torch.no_grad():
        t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().cuda() / 255
        sc = (net(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    nl = cv2.cvtColor(cv2.fastNlMeansDenoisingColored(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, 5, 5, 7, 21), cv2.COLOR_BGR2RGB)
    m = a[..., 3] > 250
    stats[n] = {}
    for k, im in (("scunet", sc), ("nlm", nl)):
        (OUT / k).mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.dstack([im, a[..., 3]])).save(OUT / k / f"{n}.png")
        stats[n][k] = round(psnr(rgb, im, m), 2)
    print(n, stats[n], flush=True)
json.dump(stats, open("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/results/denoise_psnr.json", "w"), indent=1)
for k in ("scunet", "nlm"):
    v = [s[k] for s in stats.values()]; print(k, "PSNR vs original on object pixels: median %.1f dB, min %.1f" % (np.median(v), min(v)))
