"""J5 again with another random seed (rule F51). Everything else is the code of wnet.py.
   python seeds.py train --stage u1|u2|u3 --hide RUNMC --seed 1        python seeds.py test --hide RUNMC --seed 1"""
import argparse, json
from pathlib import Path
import wnet
from wnet import CFG, OUT, SITES

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("do"); a.add_argument("--stage"); a.add_argument("--hide", choices=SITES, required=True); a.add_argument("--seed", type=int, required=True); a = a.parse_args()
    if a.do == "train":
        chains = json.loads(Path(CFG["chains"]).read_text())[a.hide]
        number = 1000 * a.seed + 10 + SITES.index(a.hide)                     # seed 0 would be exactly J5
        wnet.train(a.stage, OUT / f"{a.stage}_{a.hide}.pt", [s for s in SITES if s != a.hide], [number, ["u1", "u2", "u3"].index(a.stage)], chains=chains)
    else: wnet.test([a.hide], wnet.load_nets({u: OUT / f"{u}_{a.hide}.pt" for u in ("u1", "u2", "u3")}), OUT / f"scores_{a.hide}.csv", f"{a.hide}_s{a.seed}")
