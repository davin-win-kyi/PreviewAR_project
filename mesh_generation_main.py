#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
    TimeoutException,
)


# ============================================================
# File validity / stability helpers
# ============================================================

def wait_for_file_stable(
    path: Path,
    timeout_sec: float = 180.0,
    poll_interval_sec: float = 0.25,
    stable_for_sec: float = 2.0,
) -> None:
    t0 = time.time()
    last_size = -1
    stable_start: Optional[float] = None

    while (time.time() - t0) < timeout_sec:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            size = -1

        if size > 0 and size == last_size:
            if stable_start is None:
                stable_start = time.time()
            if (time.time() - stable_start) >= stable_for_sec:
                return
        else:
            stable_start = None
            last_size = size

        time.sleep(poll_interval_sec)

    raise RuntimeError(f"File never became stable within {timeout_sec:.1f}s: {path}")


def assert_is_glb(path: Path) -> None:
    with path.open("rb") as f:
        magic = f.read(4)
    if magic != b"glTF":
        raise RuntimeError(f"Not a valid GLB (magic={magic}) at: {path}")


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists():
        try:
            tmp.unlink()
        except Exception:
            pass
    shutil.copy2(src, tmp)
    tmp.replace(dst)


# ============================================================
# Cache helpers
# ============================================================

def _list_subdirs(cache_dir: Path) -> Dict[Path, float]:
    out: Dict[Path, float] = {}
    if not cache_dir.exists():
        return out
    for p in cache_dir.iterdir():
        if p.is_dir():
            try:
                out[p] = p.stat().st_mtime
            except FileNotFoundError:
                pass
    return out


def _find_textured_mesh_glb(folder: Path) -> Optional[Path]:
    target = "textured_mesh.glb"
    try:
        for p in folder.rglob(target):
            if p.is_file() and p.name == target:
                return p
    except FileNotFoundError:
        return None
    return None


def wait_for_fresh_textured_mesh_after_click(
    cache_dir: Path,
    click_time: float,
    timeout_sec: float = 300.0,
    poll_interval_sec: float = 0.25,
) -> Tuple[Path, Path]:
    cache_dir = cache_dir.resolve()
    t0 = time.time()

    while (time.time() - t0) < timeout_sec:
        folders = _list_subdirs(cache_dir)
        if folders:
            newest_folders = sorted(folders.keys(), key=lambda p: folders[p], reverse=True)
            for folder in newest_folders[:30]:
                mesh = _find_textured_mesh_glb(folder)
                if mesh is None:
                    continue
                try:
                    mtime = mesh.stat().st_mtime
                except FileNotFoundError:
                    continue
                if mtime >= click_time:
                    return folder, mesh

        time.sleep(poll_interval_sec)

    raise RuntimeError(
        f"Timed out after {timeout_sec:.1f}s waiting for fresh textured_mesh.glb after click."
    )


# ============================================================
# Selenium helpers
# ============================================================

def build_driver(headless: bool = False) -> webdriver.Chrome:
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--window-size=1400,900")
    return webdriver.Chrome(options=opts)


def _js_click(driver: webdriver.Chrome, el) -> None:
    driver.execute_script("arguments[0].scrollIntoView({block:'center', inline:'center'});", el)
    driver.execute_script("arguments[0].click();", el)


def click_gen_textured_shape(driver: webdriver.Chrome) -> None:
    wait = WebDriverWait(driver, 30)
    btn = wait.until(
        EC.presence_of_element_located((By.XPATH, "//button[normalize-space(.)='Gen Textured Shape']"))
    )
    for _ in range(10):
        try:
            if btn.is_displayed() and btn.is_enabled():
                try:
                    btn.click()
                    return
                except ElementClickInterceptedException:
                    _js_click(driver, btn)
                    return
        except StaleElementReferenceException:
            btn = wait.until(
                EC.presence_of_element_located((By.XPATH, "//button[normalize-space(.)='Gen Textured Shape']"))
            )
        time.sleep(0.2)
    raise RuntimeError("Failed to click 'Gen Textured Shape' button.")


def set_target_face_number(driver: webdriver.Chrome, faces: int) -> None:
    export_tab = None
    for xp in [
        "//button[normalize-space(.)='Export']",
        "//div[@role='tab' and normalize-space(.)='Export']",
        "//*[self::div or self::span][normalize-space(.)='Export']",
    ]:
        els = driver.find_elements(By.XPATH, xp)
        export_tab = next((e for e in els if e.is_displayed()), None)
        if export_tab:
            break

    if export_tab:
        try:
            export_tab.click()
        except Exception:
            _js_click(driver, export_tab)
        time.sleep(0.2)

    label = None
    for xp in [
        "//*[contains(normalize-space(.), 'Target Face Number')]",
        "//*[contains(translate(normalize-space(.), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'), 'target face number')]",
    ]:
        els = driver.find_elements(By.XPATH, xp)
        label = next((e for e in els if e.is_displayed()), None)
        if label:
            break

    face_input = None
    if label:
        for container_xp in [
            "./ancestor::*[self::div or self::fieldset][1]",
            "./ancestor::*[self::div or self::fieldset][2]",
            "./ancestor::*[self::div or self::fieldset][3]",
        ]:
            try:
                container = label.find_element(By.XPATH, container_xp)
                nums = [
                    i for i in container.find_elements(By.CSS_SELECTOR, "input[type='number']")
                    if i.is_displayed() and i.is_enabled()
                ]
                if nums:
                    face_input = nums[0]
                    break
            except Exception:
                continue

    if face_input is None:
        nums = [
            e for e in driver.find_elements(By.CSS_SELECTOR, "input[type='number']")
            if e.is_displayed() and e.is_enabled()
        ]
        if nums:
            face_input = nums[-1]

    if face_input is None:
        raise RuntimeError("Could not find Target Face Number input.")

    driver.execute_script(
        """
        const el = arguments[0];
        const v = arguments[1];
        el.focus();
        el.value = v;
        el.dispatchEvent(new Event('input', {bubbles:true}));
        el.dispatchEvent(new Event('change', {bubbles:true}));
        """,
        face_input,
        str(int(faces)),
    )
    time.sleep(0.2)


def select_tab(driver: webdriver.Chrome, name: str, timeout_sec: float = 10.0) -> None:
    """
    Click a Gradio tab and wait until it is selected. Gradio 6 also renders a
    hidden copy of each tab button for layout; only the real one has role="tab".
    """
    xp = f"//button[@role='tab' and normalize-space(.)='{name}']"
    try:
        tab = WebDriverWait(driver, timeout_sec).until(EC.presence_of_element_located((By.XPATH, xp)))
        if tab.get_attribute("aria-selected") != "true":
            try:
                tab.click()
            except Exception:
                _js_click(driver, tab)
        WebDriverWait(driver, timeout_sec).until(
            lambda d: d.find_element(By.XPATH, xp).get_attribute("aria-selected") == "true"
        )
    except TimeoutException:
        raise RuntimeError(f"Could not open the '{name}' tab.")


def set_remove_background(driver: webdriver.Chrome, enabled: bool) -> None:
    """
    Set the app's "Remove Background" checkbox (Advanced Options tab), then go
    back to the Export tab, where set_target_face_number looks for its field.
    """
    select_tab(driver, "Advanced Options")
    xp = "//label[contains(normalize-space(.), 'Remove Background')]//input[@type='checkbox']"
    try:
        checkbox = WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.XPATH, xp)))
        if checkbox.is_selected() != enabled:
            try:
                checkbox.click()
            except Exception:
                _js_click(driver, checkbox)
            WebDriverWait(driver, 5).until(lambda d: d.find_element(By.XPATH, xp).is_selected() == enabled)
    except TimeoutException:
        raise RuntimeError(f"Could not set the 'Remove Background' checkbox to {enabled}.")
    select_tab(driver, "Export")


def selenium_upload_set_faces_generate_get_mesh(
    driver: webdriver.Chrome,
    image_path: Path,
    cache_dir: Path,
    timeout_sec: float,
    target_faces: int,
    remove_background: bool = True,
) -> Path:
    wait = WebDriverWait(driver, 60)
    image_path = image_path.resolve()
    cache_dir = cache_dir.resolve()

    file_input = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "input[type='file']")))
    file_input.send_keys(str(image_path))
    time.sleep(1.0)

    set_remove_background(driver, enabled=remove_background)
    set_target_face_number(driver, faces=target_faces)

    click_gen_textured_shape(driver)
    click_time = time.time()

    _, mesh_path = wait_for_fresh_textured_mesh_after_click(
        cache_dir=cache_dir,
        click_time=click_time,
        timeout_sec=timeout_sec,
    )
    return mesh_path


# ============================================================
# Metadata helpers
# ============================================================

def infer_object_type_from_filename(p: Path) -> str:
    stem = p.stem
    if "__" in stem:
        left = stem.split("__", 1)[0].strip()
        if left:
            return left
    return "item"


def load_impainted_index(index_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    records = data.get("impainted_images")
    if not isinstance(records, list) or not records:
        raise RuntimeError("Expected key 'impainted_images' containing a non-empty list.")
    return records


def normalize_dimensions(d: Any) -> Dict[str, Any]:
    if isinstance(d, dict):
        return d
    return {}


def resolve_input_path(raw_path: str, project_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (project_root / p).resolve()


# ============================================================
# Existing output helpers
# ============================================================

def load_existing_json_list(json_path: Path, key: str) -> List[Dict[str, Any]]:
    if not json_path.exists():
        return []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        items = data.get(key, [])
        if isinstance(items, list):
            return items
    except Exception:
        pass
    return []


# ============================================================
# Main
# ============================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impainted_index", default="outputs_preprocessing/impainted_images.json")
    ap.add_argument("--out_dir", default="mesh_outputs", help="Where to write glbs + meshes.json + runtimes.json")

    ap.add_argument("--gradio_url", default="http://127.0.0.1:8080/")
    ap.add_argument("--gradio_cache_dir", default="hunyuan/gradio_cache")
    ap.add_argument("--cache_timeout_sec", type=float, default=300.0)

    ap.add_argument("--target_faces", type=int, default=1_000_000, help="Target Face Number to set in UI")
    ap.add_argument("--headless", type=int, default=0, help="1=headless, 0=show browser window")
    ap.add_argument(
        "--use_raw_inpainted",
        type=int,
        default=0,
        help="1=upload the inpainted images and let Hunyuan3D-2 remove the background "
             "(the paper runs), 0=upload the prepared images from stage 1 when present",
    )

    ap.add_argument(
        "--backend",
        choices=["gradio", "direct"],
        default="gradio",
        help="gradio = drive Hunyuan3D-2's Gradio app with Selenium (the paper runs); "
             "direct = run Hunyuan3D-2 in this process (Mesh_Processing/direct_generation.py)",
    )
    ap.add_argument("--seed", type=int, default=1234, help="direct backend: seed for every product")
    ap.add_argument("--octree", type=int, default=256, help="direct backend: marching-cubes resolution")
    ap.add_argument("--max_faces", type=int, default=40000, help="direct backend: face count after reduction")
    ap.add_argument("--remove_floaters", type=int, default=0, help="direct backend: 1 = drop small disconnected pieces")
    ap.add_argument("--view_upscale", type=int, default=0, help="direct backend: 1 = 4x Real-ESRGAN on the generated views")
    ap.add_argument("--photo_projection", type=int, default=0,
                    help="direct backend: 1 = also bake the product photo onto the surfaces it shows")
    ap.add_argument("--texture_size", type=int, default=2048, help="direct backend: texture map size")
    ap.add_argument("--paint_model", choices=["turbo", "full"], default="turbo",
                    help="direct backend: Hunyuan3D-2's paint model. full = hunyuan3d-paint-v2-0, which scored better "
                         "than the app's turbo model in testing; it runs without CPU offloading (it fails with it), "
                         "so it needs the GPU to itself")
    ap.add_argument("--shape_model", choices=["2.0", "2.1"], default="2.0",
                    help="direct backend: shape model. 2.1 = Hunyuan3D-2.1's DiT (texturing stays with Hunyuan3D-2); "
                         "it needs a checkout of github.com/Tencent-Hunyuan/Hunyuan3D-2.1 (see --hy21_path) and the timm package")
    ap.add_argument("--hy21_path", type=str, default=None,
                    help="direct backend: Hunyuan3D-2.1 checkout (default: Hunyuan3D-2.1/ in this repository)")
    ap.add_argument("--remove_floor", type=int, default=0,
                    help="direct backend: 1 = cut off a floor slab the shape model built under the product "
                         "(Hunyuan3D-2.1 sometimes does; use it with --shape_model 2.1)")

    args = ap.parse_args()

    project_root = Path(__file__).resolve().parent

    index_path = resolve_input_path(args.impainted_index, project_root)
    if not index_path.exists():
        print(f"[ERROR] Missing index: {index_path}")
        return 1

    try:
        records = load_impainted_index(index_path)
    except Exception as e:
        print(f"[ERROR] Could not parse index: {e}")
        return 1

    out_dir = resolve_input_path(args.out_dir, project_root)
    glb_dir = (out_dir / "glbs").resolve()
    glb_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = resolve_input_path(args.gradio_cache_dir, project_root)

    meshes_json_path = out_dir / "meshes.json"
    runtimes_json_path = out_dir / "runtimes.json"

    # Preserve existing JSON exactly as-is.
    existing_meshes = load_existing_json_list(meshes_json_path, "meshes")
    existing_runtimes = load_existing_json_list(runtimes_json_path, "runtimes")

    meshes_out: List[Dict[str, Any]] = list(existing_meshes)
    runtimes_out: List[Dict[str, Any]] = list(existing_runtimes)

    driver: Optional[webdriver.Chrome] = None
    did_open_driver = False
    generator = None  # direct backend, created on first use

    try:
        total = len(records)

        for i, rec in enumerate(records, start=1):
            img_raw = rec.get("impainted_image_path")
            if not isinstance(img_raw, str) or not img_raw.strip():
                print(f"[{i}/{total}] [SKIP] missing impainted_image_path")
                continue

            img_path = resolve_input_path(img_raw, project_root)
            if not img_path.exists():
                print(f"[{i}/{total}] [SKIP] image missing: {img_path}")
                continue

            object_type = rec.get("object_type")
            if not isinstance(object_type, str) or not object_type.strip():
                object_type = infer_object_type_from_filename(img_path)
            object_type = object_type.strip()

            standardized_dimensions = normalize_dimensions(rec.get("standardized_dimensions"))
            product_name = str(rec.get("name", "")).strip()

            out_glb = glb_dir / f"{object_type}__{img_path.stem}.glb"

            # Only check whether the output path already exists.
            # If it exists, skip generation and do not modify JSON.
            if out_glb.exists():
                print(f"[{i}/{total}] [SKIP] already generated: {out_glb.name}")
                continue

            # Prefer the image stage 1 cut out and centered for Hunyuan3D-2. Its
            # transparent background replaces Hunyuan3D-2's own background removal.
            upload_path = img_path
            prepared_raw = rec.get("hunyuan_ready_image_path")
            if not args.use_raw_inpainted and isinstance(prepared_raw, str) and prepared_raw.strip():
                prepared_path = resolve_input_path(prepared_raw, project_root)
                if prepared_path.exists():
                    upload_path = prepared_path
                else:
                    print(f"[{i}/{total}] [WARN] prepared image missing, using inpainted image: {prepared_path}")
            remove_background = upload_path == img_path

            # Optional separate image to texture from (direct backend only): stage 1
            # sets it when the shape image is a product drawing.
            paint_path = None
            paint_raw = rec.get("paint_image_path")
            if args.backend == "direct" and isinstance(paint_raw, str) and paint_raw.strip():
                paint_path = resolve_input_path(paint_raw, project_root)
                if not paint_path.exists():
                    print(f"[{i}/{total}] [WARN] paint image missing, texturing from the shape image: {paint_path}")
                    paint_path = None

            if args.backend == "direct" and generator is None:
                from Mesh_Processing.direct_generation import DirectGenerator, DirectSettings
                settings = DirectSettings(
                    octree=args.octree, max_faces=args.max_faces, remove_floaters=bool(args.remove_floaters),
                    view_upscale=bool(args.view_upscale), photo_projection=bool(args.photo_projection),
                    texture_size=args.texture_size,
                    paint_subfolder="hunyuan3d-paint-v2-0" if args.paint_model == "full" else "hunyuan3d-paint-v2-0-turbo",
                    low_vram=args.paint_model != "full",
                    shape_version=args.shape_model, remove_floor=bool(args.remove_floor),
                    **({"hy21_path": args.hy21_path} if args.hy21_path else {}),
                )
                generator = DirectGenerator(settings)
                print(f"[direct] Hunyuan3D loaded in-process: {settings}")

            # Lazily open Selenium only if we actually need to generate something new.
            if args.backend == "gradio" and driver is None:
                driver = build_driver(headless=bool(args.headless))
                driver.get(args.gradio_url)
                wait = WebDriverWait(driver, 60)
                wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div.gradio-container")))
                wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "input[type='file']")))
                did_open_driver = True
                print("[selenium] Gradio loaded and ready.")
                print(f"[paths] project_root={project_root}")
                print(f"[paths] cache_dir={cache_dir}")
                print(f"[paths] glb_dir={glb_dir}")

            source_note = "inpainted, Hunyuan removes background" if remove_background else "prepared"
            engine = "direct" if args.backend == "direct" else "Gradio(Selenium)"
            print(f"[{i}/{total}] {engine} generating: {object_type} :: {upload_path.name} ({source_note})")

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()

            try:
                if args.backend == "direct":
                    stats = generator.generate(upload_path, out_glb, seed=args.seed, paint_image_path=paint_path)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    total_sec = time.time() - t0
                    meshes_out.append({
                        "object_type": object_type,
                        "name": product_name,
                        "standardized_dimensions": standardized_dimensions,
                        "path": str(out_glb),
                        "input_image_path": str(upload_path),
                        **({"paint_image_path": str(paint_path)} if paint_path else {}),
                        "hunyuan_remove_background": remove_background,
                        "seed": stats["seed"],
                        "shape_model": args.shape_model,
                        **({"floor_removed": stats["floor_removed"]} if "floor_removed" in stats else {}),
                        "status": "ok",
                    })
                    runtimes_out.append({
                        "description": object_type,
                        "runtime_sec": float(total_sec),
                        "shape_sec": round(stats["time"]["shape"], 2),
                        "texture_sec": round(stats["time"]["texture"], 2),
                        "status": "ok",
                    })
                    print(f"  [OK] total={total_sec:.2f}s  saved={out_glb}")
                    continue

                mesh_path = Path(
                    selenium_upload_set_faces_generate_get_mesh(
                        driver=driver,
                        image_path=upload_path,
                        cache_dir=cache_dir,
                        timeout_sec=float(args.cache_timeout_sec),
                        target_faces=int(args.target_faces),
                        remove_background=remove_background,
                    )
                ).resolve()

                wait_for_file_stable(mesh_path, timeout_sec=240.0, stable_for_sec=2.0)
                assert_is_glb(mesh_path)
                atomic_copy(mesh_path, out_glb)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_sec = time.time() - t0

                meshes_out.append({
                    "object_type": object_type,
                    "name": product_name,
                    "standardized_dimensions": standardized_dimensions,
                    "path": str(out_glb),
                    "input_image_path": str(upload_path),
                    "hunyuan_remove_background": remove_background,
                    "status": "ok",
                })

                runtimes_out.append({
                    "description": object_type,
                    "runtime_sec": float(total_sec),
                    "status": "ok",
                })

                print(f"  [OK] total={total_sec:.2f}s")
                print(f"       source={mesh_path} ({mesh_path.stat().st_size} bytes)")
                print(f"       saved ={out_glb} ({out_glb.stat().st_size} bytes)")

            except Exception as e:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_sec = time.time() - t0
                print(f"  [FAIL] {e}")

                meshes_out.append({
                    "object_type": object_type,
                    "name": product_name,
                    "standardized_dimensions": standardized_dimensions,
                    "path": str(out_glb),
                    "input_image_path": str(upload_path),
                    "hunyuan_remove_background": remove_background,
                    "status": "fail",
                })

                runtimes_out.append({
                    "description": object_type,
                    "runtime_sec": float(total_sec),
                    "status": "fail",
                    "error": str(e),
                })

    finally:
        if driver is not None:
            driver.quit()

    out_dir.mkdir(parents=True, exist_ok=True)
    meshes_json_path.write_text(
        json.dumps({"meshes": meshes_out}, indent=2),
        encoding="utf-8",
    )
    runtimes_json_path.write_text(
        json.dumps({"runtimes": runtimes_out}, indent=2),
        encoding="utf-8",
    )

    print(f"\nWrote: {meshes_json_path.resolve()}")
    print(f"Wrote: {runtimes_json_path.resolve()}")
    print(f"GLBs:  {glb_dir}")
    if not did_open_driver and generator is None:
        print("No new meshes needed; Selenium was not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())