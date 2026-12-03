"""Score run 7 arms with stage 3's metric (the largest mesh's axis-aligned box, as Blender's script measures
it; trimesh extents give the same numbers) and compare each arm with run 6's Hunyuan3D-2.1 arm (v21f) at the
same seed: paired over products, bootstrap 95% interval.
usage: score7.py ARM [ARM ...]      ARM = <variant>  (meshes in rrmse_study/run7_tests/meshes/<variant>/)"""
import json, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, TRUTH, MISMATCH, rrmse, load_mesh
T7 = Path("/home/davin123/PreviewAR_project/rrmse_study/run7_tests/meshes")
T6 = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/meshes")
SEEDS = (6007071, 22)
CACHE = Path(__file__).resolve().parents[1] / "results/ext_cache.json"
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}


def ext(p):
    k = f"{p}|{p.stat().st_mtime}"
    if k not in cache:
        cache[k] = [float(x) for x in load_mesh(str(p)).extents]
    return cache[k]


def arm(variant, seed, base=T7):
    out = {}
    for n in NAMES:
        p = base / variant / f"{n.replace('#', '-')}_{seed}.glb"
        if p.exists(): out[n] = ext(p)
    return out


def boot_ci(d, n=20000, seed=0):
    rnd = random.Random(seed); m = len(d)
    means = sorted(st.mean(rnd.choices(d, k=m)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def compare(a, b, names=None):
    names = [n for n in (names or NAMES) if n in a and n in b]
    ra = [rrmse(a[n], TRUTH[n]) for n in names]; rb = [rrmse(b[n], TRUTH[n]) for n in names]
    d = [x - y for x, y in zip(ra, rb)]
    lo, hi = boot_ci(d)
    return dict(n=len(names), a=st.mean(ra), b=st.mean(rb), diff=st.mean(d), lo=lo, hi=hi,
                better=sum(x < -0.25 for x in d), worse=sum(x > 0.25 for x in d))


if __name__ == "__main__":
    base = {s: arm("v21f", s, T6) for s in SEEDS}
    for v in sys.argv[1:]:
        for s in SEEDS:
            a = arm(v, s)
            if len(a) < 50: print(v, s, "only", len(a), "meshes"); continue
            c = compare(a, base[s]); c2 = compare(a, base[s], [n for n in NAMES if n not in MISMATCH])
            print(f"{v:8s} seed {s:>7}: {c['a']:.3f}% vs run 6 {c['b']:.3f}%  diff {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
                  f"  better {c['better']} worse {c['worse']} | w/o mismatches {c2['a']:.3f}% vs {c2['b']:.3f}%")
    CACHE.write_text(json.dumps(cache))
