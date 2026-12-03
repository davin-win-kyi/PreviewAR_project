"""Gemini draws each product straight from the front and straight from its left side, from run 7's input image,
for Hunyuan3D-2mv. No listing dimensions are sent: only the image and the product category.

usage: gemini_views.py OUT_DIR name [name ...]      (names like bed#4; "all" for all 50)
Writes OUT_DIR/<slug>_front.png and <slug>_left.png, and appends one JSON line per call to OUT_DIR/calls.jsonl
(tokens, seconds, any text the model returned). Skips views already on disk. The key is read from
WebScrape_Processing/.env (GOOGLE_API_KEY) and never printed."""
import io, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dotenv import dotenv_values
from google import genai
from google.genai import types
from PIL import Image

ROOT = Path("/home/davin123/PreviewAR_project")
MODEL = "gemini-3-pro-image-preview"  # the pipeline's image model (Impaint_Processing/inpaint_with_gemini.py)
MAX_CALLS = int(__import__("os").environ.get("MAX_CALLS", 120))
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
idx = {r["name"]: r for r in json.load(open(ROOT / "rrmse_study/run7/impainted_images.json"))["impainted_images"]}
names = list(idx) if sys.argv[2:] == ["all"] else sys.argv[2:]
key = dotenv_values(ROOT / "WebScrape_Processing/.env").get("GOOGLE_API_KEY")
assert key, "no GOOGLE_API_KEY in WebScrape_Processing/.env"
client = genai.Client(api_key=key)
CFG = types.GenerateContentConfig(response_modalities=["IMAGE"], candidate_count=1,
                                  image_config=types.ImageConfig(aspect_ratio="1:1", image_size="1K"))
FRONT = {
    "bed": "the foot end of the bed, the end opposite the headboard, so the headboard stands behind the bed",
    "couch": "the side people sit facing out from, so the seat faces the camera and the backrest is behind it",
    "chair": "the side a seated person faces out from, so the seat faces the camera and the backrest is behind it",
    "stool": "one of its sides, square to the camera",
    "table": "one of its long sides, square to the camera",
    "desk": "the long side a person sits at",
    "shelf": "the open front of the shelves",
    "cabinet": "the side with the doors or drawers",
    "wardrobe": "the side with the doors",
    "lamp": "the side that faces the camera in the image",
}
KEEP = ("Keep every part of the {c} identical to the image: the same design, parts, materials, colors and proportions; "
        "do not add, remove, stretch or resize anything. Show the whole {c}, centered, on a plain pure white background, "
        "with no shadow, no floor, no text and no other objects.")


def front_prompt(c):
    return (f"The image shows a {c}. Make a new image of this exact {c} seen straight from the front: the camera faces "
            f"{FRONT[c]}, squarely, at the height of the middle of the {c}, looking level, so its top surface is not visible. "
            f"Draw it as an orthographic product view, with no perspective. " + KEEP.format(c=c))


def left_prompt(c):
    return (f"The first image shows a {c}; the second image shows the same {c} straight from the front. Make a new image of "
            f"this exact {c} seen straight from its side, turned 90 degrees from the front view, so that the front of the {c} "
            f"points to the LEFT edge of the image and its back points to the RIGHT edge. The camera is level, at the height of "
            f"the middle of the {c}, so its top surface is not visible. Draw it as an orthographic product view, with no "
            f"perspective. Its height must match the front view, and its depth from front to back must match the first image. "
            + KEEP.format(c=c))


def on_white(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    return bg.convert("RGB")


LOCK = threading.Lock()
n_calls = len((out / "calls.jsonl").read_text().splitlines()) if (out / "calls.jsonl").exists() else 0


def call(name, view, prompt, images, dst):
    global n_calls
    for attempt in range(3):
        with LOCK:
            if n_calls >= MAX_CALLS:
                raise RuntimeError(f"call cap {MAX_CALLS} reached")
            n_calls += 1
        t0 = time.time(); rec = {"name": name, "view": view, "attempt": attempt}
        try:
            r = client.models.generate_content(model=MODEL, contents=[*images, prompt], config=CFG)
            u = r.usage_metadata
            rec.update(sec=round(time.time() - t0, 1), prompt_tokens=u.prompt_token_count, out_tokens=u.candidates_token_count,
                       thoughts=u.thoughts_token_count,
                       out_detail=[(d.modality.name if d.modality else None, d.token_count) for d in (u.candidates_tokens_details or [])])
            img = None
            for part in (r.candidates[0].content.parts if r.candidates and r.candidates[0].content else []) or []:
                if getattr(part, "inline_data", None) is not None:
                    img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                elif getattr(part, "text", None):
                    rec["text"] = part.text[:300]
            if img is None:
                rec["error"] = "no image" + (f" (finish {r.candidates[0].finish_reason})" if r.candidates else "")
            else:
                img.save(dst); rec["saved"] = str(dst); rec["size"] = img.size
        except Exception as e:
            rec.update(sec=round(time.time() - t0, 1), error=f"{type(e).__name__}: {str(e)[:200]}")
        with LOCK, open(out / "calls.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if "saved" in rec:
            return True
        time.sleep(10 * (attempt + 1))
    return False


def product(name):
    c = name.split("#")[0]; slug = name.replace("#", "-")
    src = on_white(idx[name]["hunyuan_ready_image_path"])
    f, l = out / f"{slug}_front.png", out / f"{slug}_left.png"
    if not f.exists() and not call(name, "front", front_prompt(c), [src], f):
        return name, "front failed"
    if not l.exists() and not call(name, "left", left_prompt(c), [src, Image.open(f).convert("RGB")], l):
        return name, "left failed"
    return name, "ok"


with ThreadPoolExecutor(int(__import__("os").environ.get("WORKERS", 4))) as ex:
    for name, status in ex.map(product, names):
        print(f"[done] {name}: {status}", flush=True)
