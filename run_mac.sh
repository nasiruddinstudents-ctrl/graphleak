#!/bin/bash
# Run graphleak on the datasets kept on your Mac. Edit the three paths, then:  bash run_mac.sh
set -e
ELLIPTICPP="$HOME/Desktop/My Recent Submission 2026/Elliptic SCAFDS/EllipticPP/Elliptic++ Dataset"
TFINANCE_NPZ=""   # the tfinance_plain.npz saved by tgraph_audit.py (leave empty to skip)
TSOCIAL_NPZ=""    # the tsocial_plain.npz saved by tgraph_audit.py (leave empty to skip)

cd "$(dirname "$0")"
python3 -m pip install -q -e .
python3 -m graphleak audit "$ELLIPTICPP" --out runs/ellipticpp_165
python3 -m graphleak audit "$ELLIPTICPP" --extra --out runs/ellipticpp_all
[ -n "$TFINANCE_NPZ" ] && python3 -m graphleak audit "$TFINANCE_NPZ" --out runs/tfinance
[ -n "$TSOCIAL_NPZ" ]  && python3 -m graphleak audit "$TSOCIAL_NPZ" --max-nodes 200000 --out runs/tsocial
echo "Done. Send me the runs/ folder (zip it)."
