"""From the raw file of DA1 to checked labels, then a random split against a split by element pair.

    uv run python examples/labels_and_benchmark.py --target N --seeds 10

Needs `data/raw/DA1-mamun2019-catbench/MamunHighT2019_adsorption.json` (see "Datasets" in the README). Writes the label
table to `data/processed/DA1/labels/lowest_sites_flags.csv`, the file that the docstrings name.
"""

import argparse

import pandas as pd

from hydrogen_ml import da1, da1_bench as B, da1_labels as L

args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
args.add_argument("--target", choices=("H", "N", "NH"), default="N")
args.add_argument("--seeds", type=int, default=10)
args = args.parse_args()

# labels: the lowest site of every surface, without the adsorbates that moved to another site during relaxation
raw = da1.load_raw()
sites = da1.site_table(raw)
labels = L.lowest_with_flags(sites, L.geometry_checks(raw, sites))
del raw
out = da1.DA1_PROCESSED / "labels" / "lowest_sites_flags.csv"
out.parent.mkdir(parents=True, exist_ok=True)
labels.to_csv(out, index=False)
table = B.target_table(labels, args.target)
print(f"{len(labels):,} label rows written to {out}; {len(table):,} surfaces for E_{args.target}")

# benchmark: 5 folds, the same training size for both splits
n_train = B.common_alloy_size(table)
models = {"gradient boosting": B.model_ladder()["gradient boosting"]}
predictions = []
for seed in range(args.seeds):
    for folds in (B.random_folds(table, 5, seed), B.pair_folds(table, 5, seed)):
        predictions.append(B.run_folds(table, folds, models, n_train, seed, keep_pred=True)[1].assign(target=args.target))
errors = B.pooled_errors(pd.concat(predictions, ignore_index=True))
wide = errors.pivot(index=["surface", "pair"], columns="split", values="ae").dropna().reset_index()
r = B.ratio_bootstrap(wide["grouped (pair)"], wide["random"], wide["pair"])
print(f"MAE over {args.seeds} seeds: random {wide['random'].mean():.3f} eV, by element pair "
      f"{wide['grouped (pair)'].mean():.3f} eV")
print(f"ratio {r['ratio']:.3f}, 95 % interval over element pairs {r['lo']:.3f} to {r['hi']:.3f} (seeds held fixed)")
