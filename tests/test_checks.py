import numpy as np, pytest
from graphleak import run_all
from synth import make

SEEDS = (0, 1)


def status(a, check):
    return next(r for r in a["results"] if r["check"] == check)["status"]


@pytest.fixture(scope="module")
def clean():
    return run_all(make("clean"), seeds=SEEDS, log=lambda s: None)


def test_clean_raises_no_flags(clean):
    for r in clean["results"]:
        assert r["status"] in ("OK", "SKIPPED", "INFO"), (r["check"], r["headline"])


def test_label_proxy_flags_planted_feature():
    a = run_all(make("label_proxy"), seeds=SEEDS, log=lambda s: None, only=["label_proxy"])
    r = a["results"][0]
    assert r["status"] == "FLAG" and r["metrics"]["flagged_features"] == [3]
    assert r["metrics"]["auprc_drop_without_flagged"] > 0.3


def test_duplicates_flags_copied_rows():
    a = run_all(make("duplicates"), seeds=SEEDS, log=lambda s: None, only=["duplicates"])
    assert status(a, "duplicates") == "FLAG"


def test_temporal_flags_regime_change():
    a = run_all(make("temporal"), seeds=SEEDS, log=lambda s: None, only=["temporal"])
    assert status(a, "temporal") == "FLAG"


def test_entity_flags_shared_entities():
    a = run_all(make("entity"), seeds=SEEDS, log=lambda s: None, only=["entity_overlap"])
    assert status(a, "entity_overlap") == "FLAG"


def test_missing_inputs_are_skipped(clean):
    assert status(clean, "temporal") == "SKIPPED" and status(clean, "entity_overlap") == "SKIPPED"


def test_cli_fix_roundtrip(tmp_path):
    from graphleak.cli import main
    from graphleak import load
    d = make("label_proxy")
    p = tmp_path / "g.npz"
    np.savez(p, X=d.X, y=d.y, src=d.src, dst=d.dst)
    out = tmp_path / "fixed.npz"
    assert main(["fix", str(p), "--drop", "3", "--out", str(out)]) == 0
    f = load(str(out))
    assert f.X.shape[1] == d.X.shape[1] - 1 and "f3" not in f.feature_names


def test_graph_value_skips_removal_when_no_unique_feature():
    # two copies of the same label-proxy feature: each is replaceable, so neither is unique
    d = make("label_proxy")
    d.X[:, 5] = d.X[:, 3] + np.random.default_rng(1).normal(scale=0.05, size=len(d.y))
    a = run_all(d, seeds=SEEDS, log=lambda s: None, only=["label_proxy", "graph_value"])
    lp, gv = a["results"]
    assert lp["status"] == "FLAG" and lp["metrics"]["unique_features"] == []
    assert "flagged unique features removed" not in gv["metrics"]["random"]


def test_graph_value_reports_random_and_temporal():
    a = run_all(make("temporal"), seeds=SEEDS, log=lambda s: None, only=["graph_value"])
    assert set(a["results"][0]["metrics"]) == {"random", "temporal"}


def test_gnn_option_runs_and_reports():
    pytest.importorskip("torch")
    a = run_all(make("clean", n=1500), seeds=(0,), log=lambda s: None, only=["graph_value"], gnn=True)
    r = a["results"][0]["metrics"]["random"]["as released"]
    assert {"gnn_auprc", "mlp_auprc", "gnn_advantage"} <= set(r)
