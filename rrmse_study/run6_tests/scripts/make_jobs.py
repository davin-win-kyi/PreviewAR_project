"""jobs/<variant>_s<seed>.jsonl for each test arm."""
import json, sys
from pathlib import Path
from common import NAMES, RUN5_IMG
T = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests")
SRC = {"orig": lambda n: RUN5_IMG[n], "scunet": lambda n: str(T / "inputs/scunet" / f"{n}.png"),
       "nlm": lambda n: str(T / "inputs/nlm" / f"{n}.png")}
def write(variant, src, seed, names=NAMES):
    Path("jobs").mkdir(exist_ok=True); p = Path(f"jobs/{variant}_s{seed}.jsonl")
    with open(p, "w") as f:
        for n in names:
            f.write(json.dumps({"id": f"{n}|{variant}|{seed}", "image": SRC[src](n), "seed": seed,
                                "save": str(T / "meshes" / variant / f"{n.replace('#', '-')}_{seed}.glb")}) + "\n")
    return p
if __name__ == "__main__":
    variant, src, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    names = sys.argv[4].split(",") if len(sys.argv) > 4 else NAMES
    print(write(variant, src, seed, names))
