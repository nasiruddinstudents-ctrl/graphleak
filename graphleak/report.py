"""Write the audit as JSON and as a short Markdown report."""
import json, os

NAMES = {"label_proxy": "1. Label-proxy feature", "duplicates": "2. Duplicate nodes",
         "temporal": "3. Temporal split", "entity_overlap": "4. Entity overlap",
         "test_selection": "5. Selection on the test set", "graph_value": "6. Graph value (diagnostic)"}


def to_markdown(a):
    L = [f"# Leakage audit: {a['dataset']}", "",
         f"{a['nodes']:,} nodes, {a['edges']:,} edges, {a['features']} features, {a['labelled']:,} labelled "
         f"(prevalence {a['prevalence']:.2%}); audited {a['audited_nodes']:,} labelled nodes over seeds {a['seeds']}.", "",
         "| Check | Status | Result |", "|---|---|---|"]
    for r in a["results"]:
        L.append(f"| {NAMES.get(r['check'], r['check'])} | **{r['status']}** | {r['headline']} |")
    L += ["", "## Details", ""]
    for r in a["results"]:
        L.append(f"### {NAMES.get(r['check'], r['check'])}: {r['status']}")
        L.append(r["headline"] + ".")
        if r.get("note"):
            L.append(""); L.append("*" + r["note"] + "*")
        L.append(""); L.append("```json"); L.append(json.dumps(r["metrics"], indent=1)); L.append("```"); L.append("")
    L += ["## Thresholds (fixed before the audit)", "", "| Name | Value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in a["thresholds"].items()]
    L += ["", "Model checks use a random forest (100 trees) with a stratified 40/20/40 split; the scaler is "
          "fitted on training nodes only. AUPRC is reported because fraud labels are rare."]
    return "\n".join(L)


def save(a, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jp, mp = os.path.join(out_dir, "audit.json"), os.path.join(out_dir, "audit.md")
    json.dump(a, open(jp, "w"), indent=1, default=str)
    open(mp, "w").write(to_markdown(a))
    return jp, mp
