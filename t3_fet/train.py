"""Train and evaluate the three device-performance classifiers.

fit        normaliser + model on the records passed in -> Trained (predict, predict_proba, save, load)
evaluate   stratified cross-validation of one model -> metrics (mean, std, per fold)
compare    evaluate for several models; a model whose optional dependency is missing is skipped
ablation   the anchor and the architecture variants of `config.ABLATIONS`

Records are split by publication record: the variants of a record follow it into the same part, and only
original records are scored. Hyper-parameters are chosen on the training part (`tune.search`), and the
normaliser is fitted on the training part as well.
"""
from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import config, data, graph
from .baselines import baseline, baseline_threads, missing

NUM_CLASSES = 3


# ---------------------------------------------------------------- feature scaling
@dataclass
class Normalizer:
    """Standardises the descriptor blocks, the extra scalars and the fingerprint sequence."""

    task: str = "ldl"
    fields: str = "key"
    stats: dict = field(default_factory=dict)

    def _slices(self, ntype: str) -> list[slice]:
        if ntype == "condition":
            n = len(config.CONDITION_SCALARS) + (1 if self.task == "sensitivity" else 0)
            return [slice(0, n)]
        out = [slice(0, graph.MACRO)]
        if ntype in ("test_medium", "electrolyte", "process_annealing"):
            out.append(slice(graph.MATERIAL_DIM, graph.MATERIAL_DIM + 2))
        return out

    def fit(self, graphs: list[dict]) -> "Normalizer":
        for ntype in config.NODE_TYPES:
            stacked = np.stack([g["nodes"][ntype] for g in graphs])
            entry = []
            for sl in self._slices(ntype):
                part = stacked[:, sl]
                entry.append((sl, part.mean(axis=0), part.std(axis=0) + 1e-6))
            self.stats[ntype] = entry
        seq = np.stack([graph.fp_sequence(g, self.fields) for g in graphs])
        self.stats["__fp__"] = (seq.mean(axis=0), seq.std(axis=0) + 1e-6)
        return self

    def transform(self, graphs: list[dict]) -> list[dict]:
        fp_mean, fp_std = self.stats["__fp__"]
        names = config.FP_FIELDS[self.fields] if isinstance(self.fields, str) else self.fields
        out = []
        for g in graphs:
            nodes = {}
            for ntype, vec in g["nodes"].items():
                vec = np.array(vec, dtype=float)
                for sl, mean, std in self.stats[ntype]:
                    vec[sl] = (vec[sl] - mean) / std
                nodes[ntype] = vec
            seq = (graph.fp_sequence(g, self.fields) - fp_mean) / fp_std
            fp = dict(g["fp"])
            for i, name in enumerate(names):
                fp[name] = seq[i]
            out.append({**g, "nodes": nodes, "fp": fp})
        return out


# ---------------------------------------------------------------- splitting
def _group_key(record: dict, groups: str | None) -> str:
    return str(record.get(groups if groups else "record", "")).strip().lower()


def with_variants(records: list[dict], keys: set[str], groups: str | None = None) -> list[dict]:
    return [r for r in records if _group_key(r, groups) in keys]


def split(records: list[dict], test_size: float | None = None, groups: str | None = None):
    """-> (train records with their variants, test records). Only originals go into the test part."""
    from sklearn.model_selection import train_test_split
    test_size = config.SPLIT["test_size"] if test_size is None else test_size
    orig = data.originals(records)
    keys = sorted({_group_key(r, groups) for r in orig})
    labels = [_first_label(orig, k, groups) for k in keys]
    strat = labels if len(set(labels)) > 1 and min(labels.count(v) for v in set(labels)) >= 2 else None
    train_keys, test_keys = train_test_split(keys, test_size=test_size, stratify=strat)
    return with_variants(records, set(train_keys), groups), with_variants(data.originals(records), set(test_keys), groups)


def _first_label(records: list[dict], key: str, groups: str | None, task: str = "ldl") -> int:
    for r in records:
        if _group_key(r, groups) == key:
            y = graph.label(r, task)
            if y is not None:
                return y
    return -1


def cv_folds(records: list[dict], folds: int = 5, groups: str | None = None, task: str = "ldl"):
    """Yield (train records with variants, test originals) per stratified fold over the publication records."""
    from sklearn.model_selection import KFold, StratifiedKFold
    orig = data.originals(records)
    keys = sorted({_group_key(r, groups) for r in orig})
    labels = [_first_label(orig, k, groups, task) for k in keys]
    counts = {v: labels.count(v) for v in set(labels)}
    folds = max(2, min(folds, len(keys)))
    splitter = (StratifiedKFold(n_splits=folds, shuffle=True) if min(counts.values()) >= folds
                else KFold(n_splits=folds, shuffle=True))
    iterator = (splitter.split(keys, labels) if isinstance(splitter, StratifiedKFold) else splitter.split(keys))
    for train_idx, test_idx in iterator:
        train_keys = {keys[i] for i in train_idx}
        test_keys = {keys[i] for i in test_idx}
        yield with_variants(records, train_keys, groups), with_variants(orig, test_keys, groups)


# ---------------------------------------------------------------- trained model
@dataclass
class Trained:
    kind: str
    task: str
    params: dict
    normalizer: Normalizer
    model: object
    relations: list = field(default_factory=list)
    in_dims: dict = field(default_factory=dict)
    classes: list = field(default_factory=list)

    def _graphs(self, records: list[dict]) -> list[dict]:
        if records and isinstance(records[0], dict) and "nodes" in records[0]:
            built = list(records)
        else:
            built = [graph.build(r, self.task, self.params.get("self_loops", True)) for r in records]
        return self.normalizer.transform(built)

    def _estimator_proba(self, X) -> np.ndarray:
        """Class probabilities over the labels the estimator was given, in its own column order."""
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(X))
        scores = np.asarray(self.model.decision_function(X))
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict_proba(self, records: list[dict], batch: int = 256) -> np.ndarray:
        graphs = self._graphs(records)
        if self.kind != "dte_gnn":
            X = np.stack([graph.flatten(g, self.params.get("fingerprints")) for g in graphs])
            with baseline_threads():
                dense = self._estimator_proba(X)
            proba = np.zeros((len(dense), NUM_CLASSES))
            order = getattr(self.model, "classes_", np.arange(dense.shape[1]))
            for column, index in enumerate(order):
                proba[:, self.classes[int(index)]] = dense[:, column]
            return proba
        import torch
        from .models import collate
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(graphs), batch):
                part = graphs[i:i + batch]
                for g in part:
                    g.setdefault("y", 0)
                logits = self.model(collate(part, self.params["fp_fields"], self.relations))
                out.append(torch.softmax(logits, dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, NUM_CLASSES))

    def predict(self, records: list[dict]) -> np.ndarray:
        return self.predict_proba(records).argmax(1)

    def save(self, path: str):
        with baseline_threads(), open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Trained":
        with baseline_threads(), open(path, "rb") as f:
            return pickle.load(f)


def params_for(kind: str, params: dict | None = None, profile: str = "quick") -> dict:
    base = dict(config.DTE_GNN) if kind == "dte_gnn" else {**config.BASELINE_FEATURES, **config.BASELINES[kind]}
    merged = {**base, **(params or {})}
    if kind == "dte_gnn":
        scale = config.PROFILES[profile]["epoch_scale"]
        for key in ("pretrain_epochs", "fp_epochs"):
            if merged[key]:
                merged[key] = max(1, int(round(merged[key] * scale)))
    return merged


# ---------------------------------------------------------------- fitting
def _train_torch(train_graphs: list[dict], val_graphs: list[dict], params: dict, relations, in_dims, fields):
    import torch
    from torch.utils.data import DataLoader
    from .models import build, collate

    model = build(in_dims, relations, NUM_CLASSES, len(config.FP_FIELDS[fields]), params)
    weight = None
    if params["class_weights"]:
        counts = np.bincount([g["y"] for g in train_graphs], minlength=NUM_CLASSES).astype(float)
        counts[counts == 0] = 1.0
        w = counts.sum() / counts
        weight = torch.tensor(w / w.mean(), dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    loader = DataLoader(list(range(len(train_graphs))), batch_size=int(params["batch_size"]), shuffle=True,
                        collate_fn=list)
    val_batch = collate(val_graphs, fields, relations) if val_graphs else None

    def run_stage(stage: int, epochs: int):
        if epochs <= 0:
            return
        model.set_stage(stage, params["init_gate"])
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            return
        opt = torch.optim.AdamW(trainable, lr=params["lr"], weight_decay=params["weight_decay"])
        best_score, best_state = -1.0, None
        for _ in range(epochs):
            model.train()
            for idx in loader:
                batch = collate([train_graphs[i] for i in idx], fields, relations)
                opt.zero_grad()
                loss = loss_fn(model(batch), batch["y"])
                if torch.isnan(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
                opt.step()
            if val_batch is not None:
                model.eval()
                with torch.no_grad():
                    acc = float((model(val_batch).argmax(1) == val_batch["y"]).float().mean())
                if acc > best_score:
                    best_score, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if best_state:
            model.load_state_dict(best_state)

    run_stage(1, params["pretrain_epochs"])
    run_stage(2, params["fp_epochs"])
    model.eval()
    return model


def fit(kind: str = "dte_gnn", records: list[dict] | None = None, params: dict | None = None,
        profile: str = "quick", task: str = "ldl", groups: str | None = None) -> Trained:
    """Fit the normaliser and one model on `records` (originals plus their variants)."""
    if kind not in config.MODELS:
        raise ValueError(f"unknown model {kind!r}; choose from {config.MODELS}")
    records = data.load_records() if records is None else records
    p = params_for(kind, params, profile)
    self_loops = p.get("self_loops", True)
    graphs = graph.build_all(records, task, self_loops)
    if not graphs:
        raise RuntimeError(f"no record carries a label for task {task!r}")
    if kind == "dte_gnn":
        inner_train, inner_val = split(records, config.SPLIT["val_size"], groups)
        val_graphs = graph.build_all(inner_val, task, self_loops)
        train_records = inner_train if val_graphs else records
        train_graphs = graph.build_all(train_records, task, self_loops) or graphs
        norm = Normalizer(task, p["fp_fields"]).fit(train_graphs)
        relations = graph.all_relations(self_loops)
        in_dims = graph.node_dims(task)
        model = _train_torch(norm.transform(train_graphs), norm.transform(val_graphs), p, relations, in_dims,
                             p["fp_fields"])
        return Trained(kind, task, p, norm, model, relations, in_dims)
    norm = Normalizer(task, "key").fit(graphs)
    scaled = norm.transform(graphs)
    X = np.stack([graph.flatten(g, p.get("fingerprints")) for g in scaled])
    y = np.array([g["y"] for g in scaled])
    classes = np.unique(y)
    model_params = {k: v for k, v in p.items() if k != "fingerprints"}
    with baseline_threads():
        model = baseline(kind, model_params).fit(X, np.searchsorted(classes, y))
    return Trained(kind, task, p, norm, model, classes=[int(c) for c in classes])


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred, proba=None, task: str = "ldl") -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score, top_k_accuracy_score)
    labels = list(range(NUM_CLASSES))
    kw = {"labels": labels, "zero_division": 0, "average": "macro"}
    out = {"accuracy": accuracy_score(y_true, y_pred), "f1_macro": f1_score(y_true, y_pred, **kw),
           "precision_macro": precision_score(y_true, y_pred, **kw), "recall_macro": recall_score(y_true, y_pred, **kw)}
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if proba is not None and len(y_true):
        try:
            out["accuracy_at_2"] = top_k_accuracy_score(y_true, proba, k=2, labels=labels)
        except ValueError:
            pass
        onehot = np.eye(NUM_CLASSES)[y_true]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["auc_prc"] = float(average_precision_score(onehot, proba, average="macro"))
    good = config.TASKS[task]["good"]
    mask = (y_true == good) | (y_true == config.MEDIUM_CLASS)
    if mask.sum():
        binary_true = (y_true[mask] == good).astype(int)
        out["good_medium_accuracy"] = float((binary_true == (y_pred[mask] == good).astype(int)).mean())
        if proba is not None and len(set(binary_true.tolist())) == 2:
            out["good_medium_auc"] = float(roc_auc_score(binary_true, proba[mask][:, good]))
    return {k: float(v) for k, v in out.items()}


# ---------------------------------------------------------------- evaluation
def evaluate(kind: str = "dte_gnn", task: str = "ldl", profile: str = "quick", records: list[dict] | None = None,
             folds: int | None = None, params: dict | None = None, tune_trials: int = 0,
             groups: str | None = None, augment: bool = True) -> dict:
    """Cross-validation over the publication records -> mean / std and per-fold results."""
    records = data.load_records(augment) if records is None else records
    if not augment:
        records = data.originals(records)
    folds = config.PROFILES[profile]["folds"] if folds is None else folds
    runs = []
    for train_records, test_records in cv_folds(records, folds, groups, task):
        p = params
        if tune_trials:
            from .tune import search
            p, _ = search(kind, train_records, trials=tune_trials, profile=profile, task=task, groups=groups)
        model = fit(kind, train_records, p, profile, task, groups)
        test_graphs = graph.build_all(test_records, task, model.params.get("self_loops", True))
        if not test_graphs:
            continue
        proba = model.predict_proba(test_graphs)
        y_true = [g["y"] for g in test_graphs]
        runs.append({**metrics(y_true, proba.argmax(1), proba, task), "train_records": len(train_records),
                     "test_records": len(test_graphs), "params": model.params})
    if not runs:
        raise RuntimeError(f"no fold produced labelled test records for task {task!r}")
    keys = sorted({k for r in runs for k, v in r.items() if isinstance(v, float)})
    values = {k: [r[k] for r in runs if k in r] for k in keys}
    return {"model": kind, "task": task, "profile": profile, "folds": len(runs), "augment": augment,
            "groups": groups,
            "mean": {k: float(np.mean(v)) for k, v in values.items()},
            "std": {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in values.items()},
            "runs": runs}


def compare(kinds, task: str = "ldl", profile: str = "quick", **kw) -> dict:
    """evaluate() for several models -> {"models": {kind: result}, "skipped": [...]}."""
    out, skipped = {}, []
    for kind in kinds:
        pkg = missing(kind)
        if pkg:
            warnings.warn(f"skipping {kind}: {pkg} is not installed (pip install 't3-fet[baselines]')")
            skipped.append(kind)
            continue
        out[kind] = evaluate(kind, task, profile, **kw)
    if not out:
        raise RuntimeError(f"no model could be fitted (skipped: {skipped})")
    return {"task": task, "profile": profile, "models": out, "skipped": skipped}


def ablation(names=None, task: str = "ldl", profile: str = "quick", **kw) -> dict:
    """The anchor and the architecture variants of `config.ABLATIONS`."""
    names = list(config.ABLATIONS) if names is None else list(names)
    out = {}
    for name in names:
        if name not in config.ABLATIONS:
            raise ValueError(f"unknown ablation {name!r}; choose from {tuple(config.ABLATIONS)}")
        out[name] = evaluate("dte_gnn", task, profile, params=config.ABLATIONS[name], **kw)
    return {"task": task, "profile": profile, "variants": out}
