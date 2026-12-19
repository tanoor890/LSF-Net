from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
IMAGENET_R34 = WEIGHTS / "resnet34-b627a593.pth"
FINAL_MODEL = OUTPUTS / "final_model" / "lsf_final_v1.pt"
