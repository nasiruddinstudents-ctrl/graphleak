"""Regression tests on the public releases. Skipped when the files are not present.
Set GRAPHLEAK_DATA to a folder holding Amazon.mat and YelpChi.mat (CARE-GNN release)."""
import os, pytest
from graphleak import load, run_all

D = os.environ.get("GRAPHLEAK_DATA", "/home/claude/fraud_data")


@pytest.mark.skipif(not os.path.exists(os.path.join(D, "Amazon.mat")), reason="Amazon.mat not found")
def test_amazon_flags_column_19_only_as_unique():
    a = run_all(load(os.path.join(D, "Amazon.mat")), seeds=(0, 1), log=lambda s: None, only=["label_proxy"])
    m = a["results"][0]["metrics"]
    assert a["results"][0]["status"] == "FLAG"
    assert m["unique_features"] == [19]
    assert m["auprc_drop_removing_each_alone"]["f19"] > 0.4


@pytest.mark.skipif(not os.path.exists(os.path.join(D, "YelpChi.mat")), reason="YelpChi.mat not found")
def test_yelpchi_has_no_label_proxy():
    a = run_all(load(os.path.join(D, "YelpChi.mat")), seeds=(0,), log=lambda s: None, only=["label_proxy"])
    assert a["results"][0]["status"] == "OK"
