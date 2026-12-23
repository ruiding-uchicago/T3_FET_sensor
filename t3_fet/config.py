"""Every setting of the T3 workflow (Text -> Twin -> Translation), in one place.

Sections: text extraction (TextGrad) | twin fields | descriptors | augmentation | graph | labels |
split and profiles | DTE-GNN | ablations | tabular baselines | tuning (BALLET) | screening | DFT.
"""

# ================================================================ Part I: Text (TextGrad prompt optimisation)
TEXT = {
    # inference model (extraction) on an Ollama server
    "inference_model": "deepseek-r1:14b",
    "inference_models_paper": ["DeepSeek-R1-Distill-Qwen-14B", "DeepSeek-R1-Distill-Llama-70B"],
    # critique (summarizer) and updater: "openai:<model>" or "ollama:<model>"
    "critic_model": "openai:o4-mini",
    "updater_model": "openai:o4-mini",
    "critic_models_paper": ["DeepSeek-14B", "DeepSeek-70B", "Qwen-3-235B", "GPT-oss-120B", "GPT-o4-mini-high"],
    "critic_temperature": 1.0,          # summarizer and updater
    "judge_model": "openai:gpt-4o",     # LLM judge of the duels
    "judge_temperature": 0.3,
    "judge_rounds": 1,                  # verdicts per paper and duel; majority decides
    "ollama_host": "127.0.0.1:11434",   # used when OLLAMA_HOST is unset
    "topic": "FET Sensor",              # {T} in the critique template
    "minibatch": 3,                     # papers per minibatch
    "iterations": 2,                    # chained critique -> update steps per minibatch: children iter1, iter2
    "learning_rate": 0.3,               # textual learning rate
    "rounds": 40,                       # minibatches per optimisation run
    "rounds_swept": [20, 40, 60, 100],
    "primary_metric": "bertscore",
    "committee": ["bertscore", "rouge_1", "meteor"],                                     # committee = mean
    "all_metrics": ["bleu", "rouge_1", "meteor", "bertscore", "exact_match", "jaccard"],
    "bertscore_model": "distilbert-base-uncased",
    # corpus and protocol
    "core_papers": 844, "fold_train": 583, "fold_test": 261, "folds": 3,
    "extended_field_share": 0.2,        # share of papers annotated for each extended field group
    "deployment_papers": 1686,          # top strategies applied, then expert curation
    "top_strategies": [("M8", 40), ("M2", 20), ("M7", 20)],   # (mode, minibatches) reused for the extended fields
    "grid_paper": {"inference": 2, "critic": 4, "modes": 8, "repeats": 5},   # 320 optimisation runs
}


def issue_count(lr: float) -> int:
    """Issues the critic must name per step: lr >= 0.8 -> 3, >= 0.4 -> 2, else 1."""
    return 3 if lr >= 0.8 else 2 if lr >= 0.4 else 1


def change_percentage(lr: float) -> int:
    """Largest share of the prompt the updater may change: min(int(5 + 20 lr), 25) %."""
    return min(int(5 + lr * 20), 25)


# Winner-selection modes M1-M8
#   basis: "hard" = committee score of parent / children, "duel" = LLM-judge verdict
#   duel: "none" | "child" (iter1 vs iter2) | "hierarchical" (child champion vs parent)
#   feedback: the parent's hard scores are shown to the critic
#   enforce: a child replaces the parent
MODES = {
    "M1": {"basis": "hard", "duel": "none", "feedback": False, "enforce": False},
    "M2": {"basis": "hard", "duel": "none", "feedback": True, "enforce": False},
    "M3": {"basis": "hard", "duel": "child", "feedback": False, "enforce": False},
    "M4": {"basis": "duel", "duel": "child", "feedback": False, "enforce": False},
    "M5": {"basis": "hard", "duel": "child", "feedback": True, "enforce": False},
    "M6": {"basis": "duel", "duel": "hierarchical", "feedback": False, "enforce": False},
    "M7": {"basis": "duel", "duel": "hierarchical", "feedback": False, "enforce": True},
    "M8": {"basis": "duel", "duel": "hierarchical", "feedback": True, "enforce": True},
}
PROMPT_GROUPS = ["core", "electrodes_architecture", "material_layers", "sensitivity_response", "synthesis_thermal"]

# ================================================================ Part II: Twin
# 8 core + 20 extended fields in 5 categories
FIELDS = {
    "core": ["sensor_type", "detect_target", "lower_detection_limit", "upper_detection_limit", "probe_material",
             "test_operating_temperature_celcius", "pH_value", "test_medium"],
    "electrodes_architecture": ["gate", "source", "drain", "structure_design_type"],
    "material_layers": ["channel", "dielectric_layer", "dielectric_layer_thickness", "substrate",
                        "substrate_thickness", "surface_functionalization", "structure_dimensionality"],
    "sensitivity_response": ["sensitivity_numerator", "sensitivity_denominator", "response_time", "recovery_time"],
    "synthesis_thermal": ["hydrothermal_temperature", "hydrothermal_time", "annealing_temperature", "annealing_time",
                          "annealing_atmosphere"],
}
# fields holding material entries {name, substance_type, macroproperties (25), fingerprint (320)}
MATERIAL_FIELDS = ["channel", "dielectric_layer", "gate", "source", "drain", "substrate", "probe_material",
                   "surface_functionalization", "annealing_atmosphere", "detect_target", "test_medium"]
SENSOR_TYPES = ["gas", "liquid", "bio"]
DESIGN_TYPES = ["standard", "remote", "floating_gate", "dual_gate"]
DIMENSIONALITY = ["1D", "2D", "3D"]

# ---------------------------------------------------------------- descriptors (descriptors.py)
MACRO_DIM = 25          # macroproperties per material, used in stored order
FP_DIM = 320            # fingerprint / embedding slot per material (shorter vectors padded with None)
SUBSTANCE_ONEHOT = ["inorganic", "molecules", "polymers", "biomolecules", "other"]   # one-hot order
MACRO_KEYS = {
    # Materials Project; fingerprint = matminer MAGPIE (132 values)
    "inorganic": ["formation_energy_per_atom", "energy_above_hull", "band_gap", "density", "epsilon_x", "epsilon_y",
                  "epsilon_z", "dielectric_total", "k_vrh", "g_vrh", "poisson_ratio", "me_avg", "mh_avg",
                  "magnetization", "cs_cubic", "cs_hexagonal", "cs_orthorhombic", "cs_tetragonal", "cs_trigonal",
                  "cs_monoclinic", "cs_triclinic", "eg_metal", "eg_semiconductor", "eg_insulator", "eg_other"],
    # PubChem (+ ChEMBL: aromatic_rings, qed_weighted, np_likeness_score); Morgan r = 2, 256 bits
    "molecules": ["Charge", "aromatic_rings", "FeatureRingCount3D", "FeatureCationCount3D", "FeatureAnionCount3D",
                  "TPSA", "XLogP", "HBondDonorCount", "HBondAcceptorCount", "FeatureDonorCount3D",
                  "FeatureAcceptorCount3D", "MolecularWeight", "HeavyAtomCount", "Volume3D", "XStericQuadrupole3D",
                  "YStericQuadrupole3D", "ZStericQuadrupole3D", "RotatableBondCount", "EffectiveRotorCount3D",
                  "ConformerModelRMSD3D", "Complexity", "FeatureHydrophobeCount3D", "FeatureCount3D", "qed_weighted",
                  "np_likeness_score"],
    # 7 bulk properties (PoLyInfo, PPPDB, Polymer Genome) + 18 monomer descriptors; Morgan of the repeat unit
    "polymers": ["molar_mass_repeat_g_mol", "density_g_cm3", "Tg_C", "Td_C", "Tm_C", "dielectric_constant",
                 "youngs_modulus_GPa", "Charge", "TPSA", "HBondDonorCount", "HBondAcceptorCount", "MolecularWeight",
                 "HeavyAtomCount", "RotatableBondCount", "XLogP", "Complexity", "FeatureRingCount3D",
                 "FeatureCationCount3D", "FeatureAnionCount3D", "FeatureDonorCount3D", "FeatureAcceptorCount3D",
                 "Volume3D", "EffectiveRotorCount3D", "FeatureHydrophobeCount3D", "aromatic_rings"],
    # UniProt sequence -> Biopython ProteinAnalysis; ESM-2 embedding (320)
    "biomolecules": ["sequence_length", "molecular_weight_kDa", "isoelectric_point", "aromaticity",
                     "instability_index", "gravy", "charge_at_pH7", "charge_at_pH5", "aromatic_fraction",
                     "aliphatic_fraction", "polar_fraction", "charged_fraction", "positive_fraction",
                     "negative_fraction", "helix_fraction", "turn_fraction", "sheet_fraction", "cysteine_count",
                     "proline_count", "glycine_fraction", "extinction_coefficient_reduced",
                     "extinction_coefficient_oxidized", "average_flexibility", "tiny_fraction", "large_fraction"],
    # sequence statistics; DNABERT-S embedding 768 -> 256 block means, padded to 320
    "nucleic_acids": ["length", "gc_content", "at_content", "a_count", "c_count", "g_count", "t_count", "u_count",
                      "purine_pyrimidine_ratio", "tm_celsius", "delta_g_kcal_mol", "complexity",
                      "longest_homopolymer", "cpg_count", "gc_skew", "at_skew", "dinuc_CG", "dinuc_GC", "dinuc_AT",
                      "dinuc_TA", "dinuc_GG", "dinuc_CC", "dinuc_AA", "dinuc_TT", "is_rna"],
}
DESCRIPTORS = {
    "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/rest/pug",
    "chembl_url": "https://www.ebi.ac.uk/chembl/api/data",
    "uniprot_url": "https://rest.uniprot.org/uniprotkb/search",
    "timeout_s": 30,
    "pubchem_properties": ["MolecularFormula", "CanonicalSMILES", "Charge", "TPSA", "XLogP", "HBondDonorCount",
                           "HBondAcceptorCount", "MolecularWeight", "HeavyAtomCount", "RotatableBondCount",
                           "Complexity", "Volume3D", "XStericQuadrupole3D", "YStericQuadrupole3D",
                           "ZStericQuadrupole3D", "FeatureCount3D", "FeatureAcceptorCount3D", "FeatureDonorCount3D",
                           "FeatureAnionCount3D", "FeatureCationCount3D", "FeatureRingCount3D",
                           "FeatureHydrophobeCount3D", "ConformerModelRMSD3D", "EffectiveRotorCount3D"],
    "chembl_properties": ["aromatic_rings", "qed_weighted", "np_likeness_score"],
    "morgan_radius": 2, "morgan_bits": 256,
    "band_gap_semiconductor_max": 3.0,     # eV: 0 -> metal, < 3 -> semiconductor, >= 3 -> insulator
    "mp_fields": ["formation_energy_per_atom", "energy_above_hull", "band_gap", "density", "e_total", "k_vrh",
                  "g_vrh", "homogeneous_poisson", "total_magnetization", "symmetry", "formula_pretty"],
    "esm_model": "facebook/esm2_t6_8M_UR50D", "esm_max_length": 1024,      # mean of the last hidden state
    "amino_acid_map": {"U": "C", "B": "N", "Z": "Q", "X": "A", "J": "L", "O": "K"},
    "dnabert_model": "zhihan1996/DNABERT-S", "dnabert_dim": 256,
    "nn_params": {"AA/TT": -1.00, "AT/TA": -0.88, "TA/AT": -0.58, "CA/GT": -1.45, "GT/CA": -1.44, "CT/GA": -1.28,
                  "GA/CT": -1.30, "CG/GC": -2.17, "GC/CG": -2.24, "GG/CC": -1.84, "TT/AA": -1.00, "TG/AC": -1.45,
                  "AC/TG": -1.30, "AG/TC": -1.28, "TC/AG": -1.44, "CC/GG": -1.84},   # kcal/mol, initiation +0.2
    "dg_initiation": 0.2,
    "wallace_max_length": 14,     # Tm = 2(A+T+U) + 4(G+C) below this length, else 64.9 + 41 (GC - 16.4) / N
}

# ---------------------------------------------------------------- augmentation (augment.py)
AUGMENT = {
    "field_prob": 0.15,      # each numeric field is selected with this probability per record file
    "variants": 2,           # numeric variants per record file when any field is selected
    # Gaussian centred at 1 ("mul") or 0 ("add"), std = (upper - lower) / 4, clipped to [lower, upper]
    "bounds": {
        "temperature": {"gas": ("mul", 0.92, 1.08), "bio": ("add", -4.0, 4.0), "liquid": ("mul", 0.92, 1.08)},
        "pH": {"bio": ("add", -0.6, 0.6), "liquid": ("add", -0.8, 0.8)},     # gas and pH sensors keep their pH
        "dielectric_thickness": ("mul", 0.85, 1.15),
        "substrate_thickness": ("mul", 0.85, 1.15),
        "annealing_temperature": ("mul", 0.92, 1.08),
        "annealing_time": ("mul", 0.85, 1.15),
    },
    "record_field": {"temperature": "test_operating_temperature_celcius", "pH": "pH_value",
                     "dielectric_thickness": "dielectric_layer_thickness", "substrate_thickness": "substrate_thickness",
                     "annealing_temperature": "annealing_temperature", "annealing_time": "annealing_time"},
    "suffix": {"temperature": "t", "pH": "p", "dielectric_thickness": "d", "substrate_thickness": "s",
               "annealing_temperature": "at", "annealing_time": "ai"},     # <stem>_num_<key><variant>.json
    "pH_range": (0.0, 14.0),
    "pH_sensor_terms": ["ph", "h+", "hydrogen ion"],     # detect_target names of pH sensors
    "macro_noise": 0.08,       # material noise on every saved variant: N(0, 0.08 |v|), N(0, 0.08) if v = 0
    "fingerprint_flip": 0.08,  # bit-flip probability (binary fingerprints); embeddings: N(0, 0.08 |v|), 0.008 if v = 0
    # discrete transformations
    "carrier_names": ["nitrogen", "n2", "air", "dry air", "dry_air"],      # gas-sensor test medium that is replaced
    "carrier_replacements": ["argon", "helium", "neon"],
    "inert_names": {"nitrogen": "nitrogen", "n2": "nitrogen", "argon": "argon", "ar": "argon", "helium": "helium",
                    "he": "helium", "neon": "neon", "ne": "neon", "vacuum": "vacuum", "air": "air",
                    "dry air": "air", "dry_air": "air", "inert atmosphere": "inert atmosphere",
                    "nitrogen/argon": "nitrogen/argon"},
    "inert_gases": ["nitrogen", "argon", "helium", "neon"],
}

# ---------------------------------------------------------------- graph (graph.py)
NODE_TYPES = ["channel", "gate_top", "gate_bottom", "dielectric_top", "dielectric_bottom", "floating_gate", "source",
              "drain", "substrate", "surface_functionalization", "probe_material", "detect_target", "test_medium",
              "electrolyte", "process_annealing", "condition"]
NODE_FIELD = {"channel": "channel", "gate_top": "gate", "gate_bottom": "gate", "dielectric_top": "dielectric_layer",
              "dielectric_bottom": "dielectric_layer", "floating_gate": "gate", "source": "source", "drain": "drain",
              "substrate": "substrate", "surface_functionalization": "surface_functionalization",
              "probe_material": "probe_material", "detect_target": "detect_target", "test_medium": "test_medium",
              "electrolyte": "test_medium", "process_annealing": "annealing_atmosphere"}
CONDITION_SCALARS = ["dielectric_layer_thickness", "substrate_thickness", "test_operating_temperature_celcius",
                     "annealing_temperature", "annealing_time", "hydrothermal_temperature", "hydrothermal_time",
                     "pH_min", "pH_max"]          # + sensitivity_denominator_value for the sensitivity task
NUMERATOR_UNITS = ["%", "mV", "other"]           # sensitivity numerator unit one-hot
DENOMINATOR_UNITS = ["ppm", "decade", "other"]   # sensitivity denominator unit one-hot
UNITS = {    # unit conversions of the condition scalars: nm, °C, h; concentrations in ppm
    "length_nm": {"nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3, "mm": 1e6, "cm": 1e7, "m": 1e9, "å": 0.1},
    "time_h": {"h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0, "min": 1 / 60, "mins": 1 / 60,
               "minute": 1 / 60, "minutes": 1 / 60, "s": 1 / 3600, "sec": 1 / 3600, "d": 24.0, "day": 24.0,
               "days": 24.0},
    "conc_ppm": {"ppm": 1.0, "ppb": 1e-3, "ppt": 1e-6, "%": 1e4},
    "voltage_mV": {"mv": 1.0, "v": 1e3},
}
FP_FIELDS = {"tpm": ["detect_target", "probe_material", "test_medium"],
             "key": ["channel", "detect_target", "probe_material", "test_medium", "surface_functionalization"],
             "all": MATERIAL_FIELDS}                     # fingerprint fields of the residual branch
READOUT = ["channel", "detect_target", "probe_material", "condition", "test_medium"]

# ---------------------------------------------------------------- labels
# value = log10 (ppm) of the detection limits, log10 |numerator| for sensitivity; class = bin index (3 classes)
TASKS = {
    "ldl": {"field": "lower_detection_limit_logppm", "bins": (-6.0, 0.0), "abs_log": False, "good": 0},
    "udl": {"field": "upper_detection_limit_logppm", "bins": (0.0, 2.0), "abs_log": False, "good": 2},
    "sensitivity": {"field": "sensitivity_numerator", "bins": (0.0, 2.0), "abs_log": True, "good": 2},
}
MEDIUM_CLASS = 1          # medium class of every task (good-vs-medium metrics)

# ---------------------------------------------------------------- split and profiles (train.py)
SPLIT = {"test_size": 0.2, "groups": None, "val_size": 0.2}   # val: inner split of the training records (best epoch)
PROFILES = {
    "paper": {"folds": 5, "epoch_scale": 1.0, "tune_folds": 5},   # anchor epochs, 5-fold stratified CV
    "quick": {"folds": 2, "epoch_scale": 0.05, "tune_folds": 2},  # smoke tests / interactive use
}

# ---------------------------------------------------------------- DTE-GNN (models.py)
# anchor = BALLET-selected configuration, reused by every ablation
DTE_GNN = {
    "hidden": 128, "dropout": 0.2, "lr": 1e-4, "weight_decay": 5e-5,
    "alpha": 0.15,            # GCNII initial residual: h <- (1 - alpha) h + alpha x0
    "pretrain_epochs": 40,    # stage 1: GNN branch (E_gnn)
    "fp_epochs": 20,          # stage 2: GNN frozen, fingerprint branch + gate (E_fp)
    "init_gate": 0.25,        # gate value at the start of stage 2
    "batch_size": 32, "gnn_layers": 1,      # SAGE convolution per relation, summed over relations
    "jk": True,               # readout = [last layer, max over layers]
    "att_readout": True,      # attention pooling per readout node type + LayerNorm
    "self_loops": True, "class_weights": False,
    "fp_branch": "mlp", "fp_fields": "key",
    "edge_mode": "normal",    # normal | complete (all node-type pairs) | none
    "grad_clip": 5.0,         # AdamW, cross-entropy
    "trans_layers": 2, "trans_heads": 4,                                               # transformer branch
    "snn_beta": 0.9, "snn_time_steps": 16, "snn_threshold": 1.0, "snn_min_input": 0.01,  # SNN branch
}

# 14 variants = anchor + 13 changes
ABLATIONS = {
    "anchor": {},
    "no_jk": {"jk": False}, "no_att": {"att_readout": False}, "no_jk_att": {"jk": False, "att_readout": False},
    "gnn_only": {"fp_epochs": 0}, "fp_only": {"pretrain_epochs": 0},
    "fp_transformer": {"fp_branch": "transformer"}, "fp_snn": {"fp_branch": "snn"},
    "depth0": {"gnn_layers": 0}, "depth2": {"gnn_layers": 2},
    "alpha0.05": {"alpha": 0.05}, "alpha0.25": {"alpha": 0.25},
    "no_self_loops": {"self_loops": False}, "class_weights": {"class_weights": True},
}

# ---------------------------------------------------------------- tabular baselines (baselines.py)
# features: all node feature vectors of the graph, concatenated (+ the 11 fingerprints with "fingerprints": True)
BASELINES = {
    "rf": {"n_estimators": 200, "max_depth": 12, "class_weight": "balanced", "n_jobs": -1},
    "extra": {"n_estimators": 200, "max_depth": 12, "class_weight": "balanced", "n_jobs": -1},
    "dt": {"max_depth": 12, "class_weight": "balanced"},
    "xgb": {"max_depth": 6, "n_estimators": 400, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
            "reg_lambda": 1.0, "tree_method": "hist"},                                   # extra [baselines]
    "lgbm": {"n_estimators": 200, "max_depth": 8, "learning_rate": 0.05, "class_weight": "balanced",
             "verbose": -1},                                                             # extra [baselines]
    "gbdt": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1},
    "catboost": {"iterations": 200, "depth": 6, "learning_rate": 0.05, "auto_class_weights": "Balanced"},  # [baselines]
    "adaboost": {"n_estimators": 100, "learning_rate": 0.5},
    "logreg": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced"},                   # + StandardScaler
    "lin_svm": {"C": 1.0, "class_weight": "balanced"},                                   # + StandardScaler
    "rbf_svm": {"C": 3.0, "gamma": "scale", "class_weight": "balanced", "probability": True},   # + StandardScaler
    "knn": {"n_neighbors": 10, "weights": "distance"},                                   # + StandardScaler
    "mlp": {"hidden_layer_sizes": (96,), "max_iter": 150, "batch_size": 64, "alpha": 5e-4, "early_stopping": True,
            "learning_rate_init": 1e-3},                                                 # + StandardScaler
    "lda": {},                                                                           # + StandardScaler
    "qda": {"reg_param": 0.0},                                                           # + StandardScaler
    "ridge": {"alpha": 1.0},                                                             # + StandardScaler
    "gnb": {},
}
BASELINE_FEATURES = {"fingerprints": False}
MODELS = ("dte_gnn",) + tuple(BASELINES)

# ---------------------------------------------------------------- tuning (tune.py)
# BALLET (Zhang et al., ICML 2023): Gaussian-process BO restricted to a high-confidence region of interest
# (superlevel set of the surrogate) around a warm start. The study ran FMRG-Ballet's ol_filter_dkbo_one_shot
# (deep-kernel GP, 40 training iterations, lr 1e-2, UCB with beta 5).
TUNE = {
    "method": "ballet",       # "ballet" | "random"
    "objective": "f1_macro",
    "trials": 100,            # evaluations per search
    "batch": 3,               # candidates per surrogate fit
    "ballet": {"init": 5, "kappa": 5.0},    # random points incl. the warm start; bounds mu +/- kappa sigma
    "warm_start": {"hidden": 64, "dropout": 0.25, "lr": 1e-4, "weight_decay": 1e-5, "pretrain_epochs": 40,
                   "fp_epochs": 20, "init_gate": 0.3, "batch_size": 32},     # manually tuned start
    "space": {   # DTE-GNN grid: 19,440 configurations
        "dte_gnn": {"hidden": [64, 96, 128], "dropout": [0.1, 0.15, 0.2, 0.25, 0.3, 0.35],
                    "lr": [3e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4], "weight_decay": [5e-6, 1e-5, 5e-5, 1e-4],
                    "pretrain_epochs": [10, 20, 40], "fp_epochs": [10, 20, 30],
                    "init_gate": [0.1, 0.15, 0.2, 0.25, 0.3], "batch_size": [32]},
        # baselines: grids around the published settings (same ROI-BO protocol)
        "rf": {"n_estimators": [100, 200, 400], "max_depth": [6, 12, 24]},
        "extra": {"n_estimators": [100, 200, 400], "max_depth": [6, 12, 24]},
        "dt": {"max_depth": [6, 12, 24]},
        "xgb": {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.05, 0.1]},
        "lgbm": {"max_depth": [4, 8, 12], "learning_rate": [0.03, 0.05, 0.1]},
        "gbdt": {"max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
        "catboost": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.05, 0.1]},
        "adaboost": {"n_estimators": [50, 100, 200], "learning_rate": [0.25, 0.5, 1.0]},
        "logreg": {"C": [0.1, 1.0, 10.0]}, "lin_svm": {"C": [0.1, 1.0, 10.0]}, "rbf_svm": {"C": [1.0, 3.0, 10.0]},
        "knn": {"n_neighbors": [5, 10, 20]}, "mlp": {"hidden_layer_sizes": [(64,), (96,), (128,)],
                                                     "alpha": [1e-4, 5e-4, 1e-3]},
        "lda": {"solver": ["svd", "lsqr"]}, "qda": {"reg_param": [0.0, 0.1, 0.5]}, "ridge": {"alpha": [0.1, 1.0, 10.0]},
        "gnb": {"var_smoothing": [1e-9, 1e-7]},
    },
}

# ================================================================ Part III: Translation
# ---------------------------------------------------------------- virtual screening (screen.py)
SCREEN = {
    "template": "10.1038_s44221-025-00505-9.json",   # remote-gate rGO PFOS sensor of Wang et al. (2025)
    "swap": "probe_material",                        # node and fingerprint replaced by each candidate
    # sensitivity condition: numerator % or mV, denominator 1e-6 ppm (1 ppt)
    "sensitivity_numerators": {"pct": "%", "mV": "mV"},
    "sensitivity_denominator": (1e-6, "ppm"),
    "sens_floor": 1e-6,          # S_target = P(LDL=0) P(UDL=2) max(P(sens%=2), P(sensmV=2), floor)
    "min_target_score": 0.01, "min_selectivity": 1.0,  # filters before ranking by selectivity
    "batch": 2048, "top": 10,
    # selectivity = S_PFOS S_PFOA / (S_DDS S_TCAA); neutral forms for the GNN
    "targets": {"PFOS": {"cid": 74483, "name": "perfluorooctanesulfonic acid", "role": "target"},
                "PFOA": {"cid": 9554, "name": "perfluorooctanoic acid", "role": "target"},
                "DDS": {"cid": 3423265, "name": "dodecylsulfonic acid", "role": "interferent"},
                "TCAA": {"cid": 6421, "name": "trichloroacetic acid", "role": "interferent"}},
    "library_paper": {"molecules": 123_239_643, "source": "PubChem CID-SMILES"},
}

# ---------------------------------------------------------------- DFT host-guest configurations (dft.py)
DFT = {
    "insert_depths": [-8, -6, -4, -2, 0, 2, 4, 6, 8],    # Å along the cavity normal; modes mA / mB (180° flip)
    "lying_rotations": [0, 90, 180, 270],                  # degrees about the cavity normal; upper and lower face
    "side_angles": [0, 60, 120, 180, 240, 300],            # azimuth of the side approach
    "gap": 2.0,                                            # Å between host and guest extents (lying, side)
    "box": 50.0,                                           # cubic box (Å); host cavity centred at box / 2
    "vasp_host": {"insert_depths": [-6, -4, -2, 0, 2, 4, 6], "lying_rotations": [0, 90, 180], "side_angles": []},
    # Gaussian 16 levels of theory
    "pre_opt": "PM6", "opt": "B3LYP/6-31G(d), SMD water", "single_point": "M06-2X/6-31+G(d), SMD water, tight SCF",
    "esp_cdd": "wB97XD/6-311+G(2d,2p), SMD water, cubegen 100^3 grid",
    "hartree_kcal": 627.509474,
    "anion_charge": -1,       # PFOA-, PFOS-, DDS-, TCA- ; probes neutral
}
