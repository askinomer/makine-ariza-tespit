"""V2 klasörleri. Ortam değişkenleriyle değiştirilebilir (uçtan uca sentetik deneme için):
V2_DATA, V2_RESULTS, V2_CKPT, V2_EXAMPLES."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("V2_DATA", ROOT / "data" / "v2"))
RESULTS = Path(os.environ.get("V2_RESULTS", ROOT / "results_v2"))
CKPT = Path(os.environ.get("V2_CKPT", ROOT / "checkpoints_v2"))
EXAMPLES = Path(os.environ.get("V2_EXAMPLES", ROOT / "app" / "examples" / "v2"))
