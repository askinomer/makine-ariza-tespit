"""Sunum arayüzü (web/server.py): sonuç dosyalarının okunması ve demo modelleriyle analiz."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("web_server", ROOT / "web" / "server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def test_num_parses_turkish_decimals():
    assert server.num("1,000 ± 0,000") == (1.0, 0.0)
    assert server.num("**0,881**") == (0.881, None)
    assert server.num("0.532 [0.467–0.596]") == (0.532, None)
    assert server.num("—") == (None, None)


def test_results_match_report_numbers():
    R = server.build_results()
    assert R["bootstrap"]["auc_ae"] == 1.0
    tc = {(r["method"], r["cond"]): r for r in R["target"]}
    assert tc[("cnn_ae", "temiz")]["far"] == pytest.approx(0.246)
    assert tc[("cnn_ae", "temiz")]["recall"] == 1.0
    assert min(m["min"] for m in R["margin"] if m["method"] == "cnn_ae") == pytest.approx(1.07)
    assert {r["method"]: r["auc"] for r in R["fan"]} == {"cnn_ae": 0.638, "iforest": 0.58}
    json.dumps(R, allow_nan=False)  # tarayıcıya gönderilebilir


CKPT = ROOT / "checkpoints_guilin"


@pytest.mark.skipif(not CKPT.exists(), reason="demo modelleri yok (checkpoints_guilin/)")
def test_engine_analyze_examples():
    eng = server.Engine(ROOT / "configs" / "guilin.yaml")
    assert eng.examples, "app/examples/guilin örnekleri bulunamadı"
    for ex in eng.examples:
        r = eng.analyze(ex["id"], None)
        assert set(r["models"]) == {"cnn_ae", "iforest"}
        ae = r["ae"]
        # açıklama amaçlı pencere hataları, modelin resmi skoruyla aynı olmalı
        mean_err = sum(w["err"] for w in ae["windows"]) / len(ae["windows"])
        assert mean_err == pytest.approx(r["models"]["cnn_ae"]["score"], rel=1e-4)
        assert r["models"]["cnn_ae"]["anomalous"] == ex["fault"]
        json.dumps(r, allow_nan=False)
    noisy = eng.analyze(eng.examples[0]["id"], 10.0, light=True)
    assert noisy["snr"] == 10.0
