# hydrogen-ml

Machine learning on open hydrogen data, in two parts:

- **Catalysts**: adsorption energies of H, N and NH on metal and alloy surfaces (DFT databases), label checks,
  a benchmark of random against grouped splits, retrospective active learning, and a leakage and reporting
  checklist that runs on any dataset (`hydrogen_ml.checklist`).
- **Monitoring**: cleaning and health indicators for PEM and alkaline water electrolysers and PEM fuel cells,
  fault and anomaly detection, degradation forecasts and remaining useful life, and transfer of trained models
  to cells they have never seen.

Every analysis is written so that the evaluation can be checked: grouped and forward-in-time splits, baselines on
the same folds, and, for the catalyst data, the label-noise floor next to the model errors.

## Install and test

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```
uv sync
uv run pytest
```

The tests use small synthetic data only; no dataset is needed to run them.

## Use

```python
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from hydrogen_ml import checklist as C, db3

# leakage checks on any table, no download needed
rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
y = 2 * X["a"] + rng.normal(0, 0.1, 200)
groups, idx = np.repeat(np.arange(50), 4), np.arange(200)
folds = [(idx[groups % 5 != k], idx[groups % 5 == k]) for k in range(5)]
print(C.checklist_table([C.test_set_disjoint(folds), C.groups_across_split(groups, folds),
                         C.duplicate_labels(X, y, folds), C.y_randomisation(Ridge, X, y, folds)]))

# polarisation curves of DB3 (a 3.7 MB download, see Datasets)
print(db3.pc_table().head())
```

Each module opens with a docstring that says what it reads, what it computes and which paper it follows. A good order:
`da1`, `da1_labels`, `da1_bench` (catalysts) and `db1`, `db1_health`, `db1_detect`, `db1_rul`, `transfer` (monitoring).

Two scripts go from a raw file to printed results:

- `examples/detection.py`: cleaning of DB1, detector on residuals and data gaps, events found and false alarms.
- `examples/labels_and_benchmark.py`: checked adsorption labels from DA1, then a random split against a split by
  element pair.

```
uv run python examples/detection.py
uv run python examples/labels_and_benchmark.py --target N --seeds 10
```

Figures use Times New Roman; pass `strict=False` to a figure function to draw with another serif font.

## Datasets

The data are not included. Download the files below from their source and place them under `data/raw/` with exactly
these paths. Leave the `.gz`, `.tar` and `.zip` files packed, except where the list says to unpack.

- DA1: `DA1-mamun2019-catbench/MamunHighT2019_adsorption.json`
- DA2: `DA2-oc22/oc22_metadata.pkl` and `DA2-oc22/is2res_total_train_val_test_lmdbs.tar.gz`
- DA3: `DA3-oc20/1.tar`, `74.tar`, `77.tar`, `oc20_data_mapping.pkl` and `mapping_adslab_slab.pkl`
- DB1: `DB1-pemwe-hannover/Electrochemical_data.csv.gz`
- DB2: `DB2-ripple-mendeley/PEM_ripple_degradation_data/`: unpack `PEM_ripple_degradation_data.zip` inside this folder
- DB3: `DB3-ast-pemfc-zenodo/DataSet/`: unpack `DataSet.zip` inside this folder
- DB4: `DB4-realhyfc-stack/Loadcycle_data.zip` (one of the files of the record)
- DB5: `DB5-ucl-fault-responses/AC Voltage Responses.zip`
- DB6: `DB6-juelich-dynamic-wind/`: `AWE_dyn_wind_no_interruption.csv`, `AWE_dyn_wind_interruption.csv`,
  `PEM_dyn_wind_data.csv`, `PEM_recorded_data.csv` and `AWE_recorded_curves.csv`
- DB7: `DB7-luh-ast-1402h/PEMWE_single_cell_AST_1402h.csv`

The functions return tables. Only `db1.load_db1` and `db7.load_db7` write to `data/processed/`: they keep a faster copy of
their file there. Other tables that a docstring names in that folder are results that you save yourself; the script
`examples/labels_and_benchmark.py` writes the label table of DA1. `style.save` writes figures to `figures/`. If you do not
work in a clone of this repository, set the environment variable `HYDROGEN_ML_ROOT` to the folder that holds `data/`.

Three of the files have a published checksum: DA1 MD5 `8a208683009546b4d0f9821113ab1cc6`, DB4 MD5
`4e61ce711970548e3452be691915f11d`, DB5 SHA-256 `1411849e6e7dc7841e6b537eb0f80faaea694f6ff9510212dee304ef8d77ed18`. To
check a download, compare with `da1.md5(path)`, `db4.md5(path)` or `db5.sha256(path)`.

| Id  | Content | Source (DOI) | Licence | Folder under `data/raw/` |
|-----|---------|--------------|---------|--------------------------|
| DA1 | Mamun et al. 2019 bimetallic alloy adsorption energies, CatBench copy | 10.5281/zenodo.17157086 | CC BY 4.0 | `DA1-mamun2019-catbench` |
| DA2 | Open Catalyst 2022 (OC22), metadata only | [fairchem documentation](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc22.md) | CC BY 4.0 | `DA2-oc22` |
| DA3 | Open Catalyst 2020 (OC20), *H, *N and *NH trajectories | [fairchem documentation](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md) | CC BY 4.0 | `DA3-oc20` |
| DB1 | PEM water electrolysis single cell, more than 20,000 h | 10.5281/zenodo.23990114 | CC BY 4.0 | `DB1-pemwe-hannover` |
| DB2 | PEM electrolysis cells under current ripple, 1,000 h | 10.17632/93jz2rgy4d.2 | CC BY 4.0 | `DB2-ripple-mendeley` |
| DB3 | Two 24-cell PEM fuel-cell stacks, WLTC-based stress test | 10.5281/zenodo.13166135 | CC BY 4.0 | `DB3-ast-pemfc-zenodo` |
| DB4 | 10-cell PEM fuel-cell stack under a heavy-duty load cycle, 200 cycles, 1 s | 10.5281/zenodo.20715542 | CC BY 4.0 | `DB4-realhyfc-stack` |
| DB5 | Voltage responses of two PEM fuel cells: normal, air starvation, drying | 10.17632/pn95bsbhv9.1 | CC BY 4.0 | `DB5-ucl-fault-responses` |
| DB6 | PEM and alkaline electrolysis on a dynamic wind profile | 10.26165/JUELICH-DATA/PYGQTO | CC BY | `DB6-juelich-dynamic-wind` |
| DB7 | PEM water electrolysis single cell under an accelerated stress test, 1,402 h | 10.25835/yun7znp0 | CC BY 4.0 | `DB7-luh-ast-1402h` |

Pickle files from outside sources (OC20 and OC22 metadata) are read only with `hydrogen_ml.safe_pickle`, which
refuses any pickle that would run code while loading.

Citation keys in the docstrings (for example `kapoor_2023_leakage`) read as first author, year and first word
of the title.

## Licence

MIT, see [LICENSE](LICENSE). The datasets keep their own licences. `trigger_points` in `src/hydrogen_ml/db6.py` is adapted
from `DynEx.py` by Martin Florian Seidler, Forschungszentrum Jülich, which is part of the DB6 deposit (CC BY,
10.26165/JUELICH-DATA/PYGQTO); the changes are named in its docstring.
