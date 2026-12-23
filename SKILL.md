---
name: t3-fet
description: Text-Twin-Translation (T3) workflow for field-effect-transistor (FET) sensor design. Text - LLM extraction of device records from papers with TextGrad prompt optimisation. Twin - a heterogeneous device graph (channel, dielectric, gate, electrodes, probe, target, medium, conditions) with material descriptors, physics-aware augmentation and the DTE-GNN classifier of detection limits and sensitivity, with tabular baselines and BALLET tuning. Translation - virtual screening of probe molecules and DFT host-guest configurations. Use it to extract FET records, build device graphs, train or compare models, screen probes, or prepare DFT checks.
license: MIT
---

# T3: agent-ready FET sensor design

This repository is self-contained and is the preferred starting point: example records, the prompts and the code for every stage are here.

Read this file first. Open a `references/` page only when the task needs it.

## What is here

- `data/records/`: example device-twin records in JSON (`original/`, `augmented_physics/`), `data/prompts/`: initial and optimised extraction prompts per field group, `data/screening/`: an example screening input.
- `t3_fet/`: the method as a small package; every setting is in `t3_fet/config.py`.
- `T3_appendix.pdf`: the full appendix of the article.

## Setup

```bash
pip install -e .                  # core: numpy, pandas, scikit-learn, torch (twin, DTE-GNN, screening, DFT inputs)
pip install -e '.[baselines]'     # + XGBoost, LightGBM, CatBoost
pip install -e '.[descriptors]'   # + RDKit, PubChem/Materials Project/ESM-2/DNABERT-S queries
pip install -e '.[text]'          # + LLM client and text metrics for prompt optimisation (OPENAI_API_KEY)
```

## Fast paths (each command prints one JSON object or one CSV table)

```bash
python -m t3_fet info                                            # records, labels, substances, prompts
python -m t3_fet augment                                         # physics-aware variants
python -m t3_fet train --model dte_gnn --task ldl --out ldl.pkl  # DTE-GNN on the LDL task
python -m t3_fet train --model rf xgb mlp --task udl             # tabular baselines
python -m t3_fet tune --model dte_gnn --task ldl --trials 8      # BALLET search
python -m t3_fet ablation --task ldl --variant gnn_only fp_only
python -m t3_fet screen --task-model ldl=ldl.pkl --candidates data/screening/10.1038_s44221-025-00505-9.json --top 10
python -m t3_fet dft --host probe.pdb --guest target.vasp --out dft_runs
python -m t3_fet text --papers my_papers/ --prompt-group core    # prompt optimisation (needs an LLM key)
python -m t3_fet describe --name graphene --type inorganic       # one material descriptor entry
```

Tasks: `ldl`, `udl`, `sensitivity`. Models: `dte_gnn` and the baselines in `config.BASELINES`. `--profile paper` uses the published settings, `quick` a short run. `--data DIR` reads your own `records/`. `--groups COLUMN` keeps records that share a value together.

## Where to look

| task | read |
|---|---|
| LLM extraction, field groups, prompt optimisation modes, metrics | `references/text.md` |
| twin schema, descriptors, augmentation, graph, DTE-GNN, baselines, BALLET | `references/twin.md` |
| virtual screening, DFT host-guest configurations | `references/translation.md` |

## Invariants

- One record is one FET sensor device reported in one article; augmented variants share the record of their source.
- Labels are classes of the lower / upper detection limit (log ppm) and of sensitivity (`config.TASKS`).
- Every material carries a 25-D macroproperty vector and a 320-D fingerprint slot (`config.MACRO_DIM`, `config.FP_DIM`).
- API keys come from environment variables (`OPENAI_API_KEY`, `MP_API_KEY`).
