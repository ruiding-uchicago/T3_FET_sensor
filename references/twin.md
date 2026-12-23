# Twin: device graph, descriptors and DTE-GNN

Code: `data.py`, `descriptors.py`, `augment.py`, `graph.py`, `models.py`, `baselines.py`, `train.py`, `tune.py`. Settings: `config.FIELDS`, `DESCRIPTORS`, `AUGMENT`, `NODE_TYPES`, `DTE_GNN`, `ABLATIONS`, `BASELINES`, `TUNE`.

- **Schema.** A record holds sensor type, target, channel, dielectric, gate, source/drain, probe, substrate, surface functionalisation, medium, annealing, detection limits, response/recovery, thicknesses, temperature, pH, dimensionality and design type.
- **Descriptors.** Each material gets 25 macroproperties and a 320-D fingerprint or embedding by substance class: molecules (PubChem/RDKit), polymers (repeat unit), inorganic solids (Materials Project), biomolecules (ESM-2) and DNA/RNA (DNABERT-S).
- **Augmentation.** Physics-aware variants change conditions that keep the label (carrier gas, annealing gas, numeric perturbations; `config.AUGMENT`).
- **Graph.** Device layers, electrodes, probe, target, medium and a condition node form a heterogeneous graph (`config.NODE_TYPES`).
- **DTE-GNN.** Typed message passing with residual connections, attention and jumping knowledge, written in plain PyTorch (`config.DTE_GNN`); `ablation` runs the variants in `config.ABLATIONS`.
- **Baselines and tuning.** Tabular baselines on flattened descriptors (`config.BASELINES`); BALLET-style Bayesian optimisation over `config.TUNE` (Zhang et al., ICML 2023).

## Takeaways used downstream

- The device is modelled as a whole (layers, electrodes, probe, target, medium and conditions), not as an analyte–probe pair.
- Physics-aware augmentation enlarges the training set without changing labels.
