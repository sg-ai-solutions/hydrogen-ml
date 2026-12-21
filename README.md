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

## Datasets

The data are not included. Download each one from its DOI and unpack it under `data/raw/<folder>`; the
readers (`hydrogen_ml.da1`, `hydrogen_ml.db1`, ...) document the files they expect. Processed tables are
written to `data/processed/` and figures to `figures/`.

| Id  | Content | Source (DOI) | Licence | Folder under `data/raw/` |
|-----|---------|--------------|---------|--------------------------|
| DA1 | Mamun et al. 2019 bimetallic alloy adsorption energies, CatBench copy | 10.5281/zenodo.17157086 | CC BY 4.0 | `DA1-mamun2019-catbench` |
| DA2 | Open Catalyst 2022 (OC22), metadata only | fairchem documentation | CC BY 4.0 | `DA2-oc22` |
| DA3 | Open Catalyst 2020 (OC20), *H, *N and *NH trajectories | fairchem documentation | CC BY 4.0 | `DA3-oc20` |
| DB1 | PEM water electrolysis single cell, more than 20,000 h | 10.5281/zenodo.23990114 | CC BY 4.0 | `DB1-pemwe-hannover` |
| DB2 | PEM electrolysis cells under current ripple, 1,000 h | 10.17632/93jz2rgy4d.2 | CC BY 4.0 | `DB2-ripple-mendeley` |
| DB3 | Two 24-cell PEM fuel-cell stacks, WLTC-based stress test | 10.5281/zenodo.13166135 | CC BY 4.0 | `DB3-ast-pemfc-zenodo` |
| DB4 | IEEE PHM Data Challenge 2014, two PEM fuel-cell stacks | 10.25666/DATAUBFC-2021-07-19 | CC BY-NC-SA | `DB4-phm2014-fclab` |
| DB5 | PEM fuel-cell system fault windows | 10.17028/rd.lboro.4009959.v1 | CC BY-NC 4.0 | `DB5-fault-loughborough` |
| DB6 | PEM and alkaline electrolysis on a dynamic wind profile | 10.26165/JUELICH-DATA/PYGQTO | CC BY | `DB6-juelich-dynamic-wind` |
| DB7 | PEM water electrolysis single cell under an accelerated stress test, 1,402 h | 10.25835/yun7znp0 | CC BY 4.0 | `DB7-luh-ast-1402h` |

DB4 and DB5 are under non-commercial licences: respect their terms when you publish results from them.

Pickle files from outside sources (OC20 and OC22 metadata) are read only with `hydrogen_ml.safe_pickle`, which
refuses any pickle that would run code while loading.

Citation keys in the docstrings (for example `kapoor_2023_leakage`) read as first author, year and first word
of the title.

## Licence

MIT, see [LICENSE](LICENSE). The datasets keep their own licences.
