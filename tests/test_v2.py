"""V2 testleri: sızıntı, özellik eşdeğerliği, pencereler, modeller, karar, arayüz (sahte skor yok)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.v2 import data as D
from src.v2 import features as F
from src.v2.decision import Policy, decide
from src.v2.metrics import aggregate, bootstrap_groups, fit_temperature, multiclass, softmax
from src.v2.models import SpecCNN, grad_cam

ROOT = Path(__file__).resolve().parents[1]


def synth_manifest(clips_per_part=2):
    rows = []
    for lab in D.CLASSES:
        for r, l in D.CONDS:
            for part in range(1, 6):
                for c in range(clips_per_part):
                    rows.append({"clip_id": f"g_{lab}_{r}_{l}_{part}_{c}", "label": lab, "rpm": r, "load": l, "part": part,
                                 "source_recording_id": D.recording_id(lab, r, l),
                                 "source_file": f"{lab}{r}-{l}.{part}.bkc", "sha1": f"{lab}{r}{l}{part}{c}"})
    return pd.DataFrame(rows)


def test_splits_have_no_recording_file_or_content_leakage():
    man = synth_manifest()
    sp = D.make_splits(man)
    assert D.check_no_leakage(man, sp) == []
    # her katta her sınıfın: 6 eğitim, 1 doğrulama, 1 kalibrasyon, 1 test kaydı
    for (p, k), s in sp.groupby(["protocol", "fold"]):
        t = man.merge(s, on="clip_id")
        n = t.groupby(["split", "label"])["source_recording_id"].nunique()
        assert set(n.loc["test"]) == {1} and set(n.loc["val"]) == {1} and set(n.loc["cal"]) == {1} and set(n.loc["train"]) == {6}


def test_p1_test_recordings_come_from_different_conditions():
    man = synth_manifest(1)
    sp = D.make_splits(man)
    for k in range(D.P1_FOLDS):
        t = man.merge(sp[(sp.protocol == "p1") & (sp.fold == k) & (sp.split == "test")], on="clip_id")
        assert t.groupby(["rpm", "load"]).label.nunique().max() == 1      # bir koşulda tek sınıfın test kaydı


def test_loco_test_is_one_condition_and_unseen():
    man = synth_manifest(1)
    sp = D.make_splits(man)
    for k in range(9):
        t = man.merge(sp[(sp.protocol == "loco") & (sp.fold == k)], on="clip_id")
        te = set(zip(t[t.split == "test"].rpm, t[t.split == "test"].load))
        assert te == {D.CONDS[k]}
        assert te.isdisjoint(set(zip(t[t.split != "test"].rpm, t[t.split != "test"].load)))


def test_leakage_detector_catches_shared_recording_and_duplicate_content():
    man = synth_manifest(1)
    sp = D.make_splits(man)
    bad = sp.copy()
    one = man[man.source_recording_id == man.source_recording_id.iloc[0]].clip_id.iloc[0]
    m = (bad.clip_id == one) & (bad.protocol == "p1") & (bad.fold == 0)
    bad.loc[m, "split"] = "val" if bad.loc[m, "split"].iloc[0] != "val" else "train"
    assert any("source_recording_id" in e for e in D.check_no_leakage(man, bad))
    dup = man.copy()
    dup.loc[dup.index[0], "sha1"] = dup.loc[dup.index[-1], "sha1"]          # aynı içerik iki farklı kayıtta
    assert any("sha1" in e for e in D.check_no_leakage(dup, sp))


@pytest.mark.skipif(not (ROOT / "data" / "v2" / "splits_guilin.csv").exists(), reason="gerçek V2 verisi yok")
def test_real_guilin_splits_no_leakage():
    man = pd.read_csv(ROOT / "data" / "v2" / "manifest_guilin.csv")
    sp = pd.read_csv(ROOT / "data" / "v2" / "splits_guilin.csv")
    assert len(man) == 13500 and man.source_recording_id.nunique() == 45
    assert D.check_no_leakage(man, sp) == []


def test_torch_logmel_matches_librosa_reference():
    from src.features import logmel_from_waveform
    rng = np.random.default_rng(0)
    t = np.arange(5 * D.SR) / D.SR
    y = (0.05 * np.sin(2 * np.pi * 1234 * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    for fc in (F.CLF_FEATURES, F.AE_FEATURES):
        ref = logmel_from_waveform(y, fc)
        out = F.LogMel(fc)(torch.from_numpy(y)[None])[0].numpy()
        assert out.shape == ref.shape
        assert np.abs(out - ref).max() < 1e-3


def test_window_rule_last_window_not_padded():
    assert F.window_starts(321, 128, 64) == [0, 64, 128, 192, 193]
    assert F.window_starts(128, 128, 64) == [0]
    with pytest.raises(ValueError):
        F.window_starts(100, 128, 64)


def test_scaler_fit_only_uses_given_data():
    x = torch.randn(4, 8, 50) * 3 + 5
    s = F.BandScaler.fit(x)
    z = s.apply(x)
    assert torch.allclose(z.mean(dim=(0, 2)), torch.zeros(8), atol=1e-4)


def test_cnn_shapes_and_gradcam():
    m = SpecCNN().eval()
    x = torch.randn(3, 1, 128, 128)
    lg, e = m(x, return_embedding=True)
    assert lg.shape == (3, 5) and e.shape == (3, 64)
    cam = grad_cam(m, x)
    assert cam.shape == (3, 128, 128) and float(cam.max()) <= 1.0 + 1e-6


def test_temperature_and_aggregation():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 400)
    z = np.eye(5)[y] * 8 + rng.normal(0, 1, (400, 5))
    y_noisy = np.where(rng.random(400) < 0.2, rng.integers(0, 5, 400), y)   # %20 etiket hatası
    assert fit_temperature(z, y_noisy) > 1.0                # aşırı güvenli logitler → T > 1
    w = np.stack([z, z], 1)
    assert np.allclose(aggregate(w, "logit"), z)
    assert multiclass(y, z.argmax(1))["accuracy"] > 0.9


def test_bootstrap_is_group_level():
    groups = np.repeat(np.arange(6), 50)
    strata = np.repeat([0, 0, 0, 1, 1, 1], 50)
    lo, hi = bootstrap_groups(groups, strata, lambda i: float(np.mean(groups[i] % 2)), n_boot=200)
    assert lo <= hi


def test_decision_rules_reject_ood_lowconf_and_ae_disagreement():
    pol = Policy(ood_threshold=1.0, min_confidence=0.6, min_window_agreement=0.6, ae_rule="normal_only", ae_threshold=0.5)
    prob = softmax(np.array([[5, 0, 0, 0, 0], [0, 5, 0, 0, 0], [1, 1, 0.9, 0, 0], [5, 0, 0, 0, 0], [0, 0, 5, 0, 0]], float))
    wp = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 2], [0, 0, 0], [2, 2, 2]])
    ood = np.array([0.1, 0.1, 0.1, 0.1, 5.0])
    ae = np.array([0.1, 0.9, 0.1, 0.9, 0.1])
    dec, cls, reason = decide(pol, prob, wp, ood, ae)
    assert list(dec) == ["normal", "fault", "uncertain", "uncertain", "uncertain"]
    assert list(reason) == ["ok", "ok", "low_confidence", "ae_disagrees_normal", "ood"]
    assert cls[1] == 1                                      # AE yüksek diye arıza türü değişmez


def test_gui_without_bundle_returns_no_scores(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("v2srv", ROOT / "web_v2" / "server.py")
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    monkeypatch.setattr(srv, "BUNDLE", tmp_path / "yok")
    eng = srv.Engine()
    assert eng.info() == {"ready": False}
    with pytest.raises(RuntimeError):
        eng.analyze("ex:x", None)


@pytest.mark.skipif(not (ROOT / "checkpoints_v2" / "bundle" / "bundle.json").exists(), reason="V2 model paketi yok")
def test_gui_real_bundle_inference_and_errors(tmp_path):
    import io
    import soundfile as sf
    spec = importlib.util.spec_from_file_location("v2srv2", ROOT / "web_v2" / "server.py")
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    eng = srv.Engine()
    assert eng.ready and len(eng.examples) == 5
    for ex in eng.examples:
        r = eng.analyze(ex["id"], None)["result"]
        assert r["decision"] in ("normal", "fault", "uncertain")
        assert abs(sum(r["probs"].values()) - 1) < 1e-4
    noisy = eng.analyze(eng.examples[0]["id"], 10.0)
    assert noisy["clean_result"] is not None
    buf = io.BytesIO()
    sf.write(buf, np.zeros(D.SR, np.float32), D.SR, format="WAV")
    src = eng.add_upload("sessiz.wav", buf.getvalue())
    with pytest.raises(ValueError):                          # 1 sn, sessiz → anlaşılır hata
        eng.analyze(src, None)
    with pytest.raises(Exception):
        eng.add_upload("bozuk.wav", b"not audio")
    b = json.loads((ROOT / "checkpoints_v2" / "bundle" / "bundle.json").read_text())
    train = set(b["classifier"]["train_recordings"])
    assert all(e["source_recording_id"] not in train for e in b["examples"])   # demo örnekleri eğitimde yok


def test_config_matches_code():
    import yaml
    from src.v2 import engine as E
    cfg = yaml.safe_load((ROOT / "configs" / "v2.yaml").read_text())
    assert cfg["data"]["guilin"]["classes"] == D.CLASSES
    assert cfg["protocols"]["p1"]["class_shift"] == D.P1_SHIFT
    for k in ("n_mels", "frames", "window_hop", "hop_length", "n_fft"):
        assert cfg["features"]["classifier"][k] == F.CLF_FEATURES[k]
        assert cfg["features"]["autoencoder"][k] == F.AE_FEATURES[k]
    c = E.ClfConfig()
    t = cfg["training"]["classifier"]
    assert (c.lr, c.weight_decay, c.batch_size, c.max_epochs, c.patience) == (t["lr"], t["weight_decay"], t["batch_size"], t["max_epochs"], t["patience"])
    assert [v.name for v in E.TEST_VARIANTS] == cfg["evaluation"]["test_variants"]
