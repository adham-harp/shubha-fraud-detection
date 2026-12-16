"""Histogram gradient boosting for binary labels, written from scratch with numpy.

One model per dataset: this class is the model for wide numeric tables (the IEEE-CIS real-data check). It is not used
by the API or the console. Trees grow level by level on 64-bin histograms; every node (not only the leaves) stores its
own value, which makes the plain-words "approximate contributions" (Saabas) possible: the bias plus the per-feature
contributions add up to the raw log-odds score of a row (within 1e-9). They are approximate because the credit for a
step is given to the feature that made the split, which depends on the order of the splits in the tree.

Saved files are JSON (never pickle) and are checked hard on load: a size cap, caps on trees, nodes, depth, features and
strings, finite numbers only, children after their parent, and fixed error sentences that never echo the file.
"""
import json
import math
import os

import numpy as np

MODEL_TYPE = "gbm"
BAD_MODEL = "The file is not a valid saved gradient boosting model."
MAX_BYTES = 64 * 1024 * 1024
MAX_TREES = 3000
MAX_DEPTH = 6
MAX_NODES = 2 ** (MAX_DEPTH + 1) - 1
MAX_FEATURES = 2000
MAX_STRING = 100
N_BINS = 64
BIG = 1e15          # threshold of a "no real value goes right" split (only missing values go right)
MAX_ABS_SCORE = 1e6
MAX_ABS_THRESHOLD = 1e15
_EDGE_SAMPLE = 200_000
_PARAM_KEYS = ("n_trees", "learning_rate", "max_depth", "l2", "min_samples_leaf", "subsample", "colsample_bytree",
               "early_stopping_rounds", "seed", "best_iteration")


def _refuse_constant(_name):
    raise ValueError(BAD_MODEL)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_bounded(v, limit) -> bool:
    return _is_num(v) and abs(v) <= limit


def _is_text(v) -> bool:
    return isinstance(v, str) and 0 < len(v) <= MAX_STRING and v.isprintable()


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def as_matrix(rows) -> np.ndarray:
    """A 2-D float array from a list of rows (None becomes NaN) or an array; infinite values are refused."""
    if isinstance(rows, np.ndarray):
        arr = rows if rows.dtype in (np.float32, np.float64) else rows.astype(np.float64)
    else:
        try:
            arr = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("X must be a table of numbers (a list of rows of numbers or None)") from None
    if arr.ndim != 2:
        raise ValueError("X must be a 2-D table of rows")
    if np.isinf(arr).any():
        raise ValueError("X must not contain infinite values")
    return arr


def _edges(col: np.ndarray, n_bins: int) -> np.ndarray:
    """Split points of one column: real data values, at most n_bins - 2 of them (bin n_bins - 1 is for NaN)."""
    valid = col[~np.isnan(col)]
    if len(valid) > _EDGE_SAMPLE:
        valid = valid[:: int(math.ceil(len(valid) / _EDGE_SAMPLE))]
    if len(valid) == 0:
        return np.empty(0, dtype=np.float64)
    uniq = np.unique(valid).astype(np.float64)
    if len(uniq) <= n_bins - 1:
        return uniq[:-1]
    q = np.quantile(valid.astype(np.float64), np.linspace(0, 1, n_bins)[1:-1], method="lower")
    return np.unique(q)[: n_bins - 2]


def _logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class GradientBoosting:
    """Binary gradient boosting classifier (logistic loss) with histogram split search and level-wise trees."""

    def __init__(self, n_trees=200, learning_rate=0.1, max_depth=4, l2=1.0, min_samples_leaf=20, subsample=1.0,
                 colsample_bytree=1.0, early_stopping_rounds=None, seed=42, model_version="gbm", feature_set="custom",
                 feature_names=None):
        if not 1 <= n_trees <= MAX_TREES or not 1 <= max_depth <= MAX_DEPTH:
            raise ValueError(f"n_trees must be 1..{MAX_TREES} and max_depth 1..{MAX_DEPTH}")
        if not 0 < learning_rate <= 1 or l2 < 0 or min_samples_leaf < 1:
            raise ValueError("learning_rate must be in (0, 1], l2 >= 0 and min_samples_leaf >= 1")
        if not 0 < subsample <= 1 or not 0 < colsample_bytree <= 1:
            raise ValueError("subsample and colsample_bytree must be in (0, 1]")
        self.n_trees = int(n_trees)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.l2 = float(l2)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = int(seed)
        self.model_version = model_version
        self.feature_set = feature_set
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.n_bins = N_BINS
        self.classes_ = (0, 1)
        self.class_counts_ = {0: 0, 1: 0}
        self.n_features_ = 0
        self.base_score = 0.0
        self.trees_ = []
        self.best_iteration = None
        self.history_ = []
        self._threshold = None

    # threshold -------------------------------------------------------------------------------------------------
    @property
    def threshold(self):
        """The alert threshold chosen on validation data (None until set); always within 0..1."""
        return self._threshold

    @threshold.setter
    def threshold(self, value):
        if value is not None and (not _is_num(value) or not 0 <= value <= 1):
            raise ValueError("threshold must be a number from 0 to 1")
        self._threshold = None if value is None else float(value)

    # training --------------------------------------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, progress=None, progress_every=10):
        """Train on X (rows x features, NaN allowed) and y (0/1); early stopping uses the validation set only."""
        X = as_matrix(X)
        y = np.asarray(y, dtype=np.float64)
        if len(X) != len(y) or len(y) == 0 or not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("y must hold one 0/1 label per row")
        if y.sum() == 0 or y.sum() == len(y):
            raise ValueError("the training labels need both classes")
        n, n_feat = X.shape
        if not 1 <= n_feat <= MAX_FEATURES:
            raise ValueError(f"the table needs 1..{MAX_FEATURES} columns")
        if self.feature_names is None:
            self.feature_names = [f"f{i}" for i in range(n_feat)]
        if len(self.feature_names) != n_feat:
            raise ValueError("feature_names must match the number of columns")
        has_val = X_val is not None
        if has_val:
            X_val = as_matrix(X_val)
            y_val = np.asarray(y_val, dtype=np.float64)
            if X_val.shape[1] != n_feat or len(X_val) != len(y_val) or len(y_val) == 0:
                raise ValueError("the validation table must match the training table")
        self.n_features_ = n_feat
        self.class_counts_ = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
        edges = [_edges(X[:, f], self.n_bins) for f in range(n_feat)]
        binned = np.empty((n_feat, n), dtype=np.uint8)
        for f in range(n_feat):                      # one feature at a time: never an N x F int64 index
            col = X[:, f]
            b = np.searchsorted(edges[f], col, side="left")
            b[np.isnan(col)] = self.n_bins - 1
            binned[f] = b
        prevalence = y.mean()
        self.base_score = float(math.log(prevalence / (1 - prevalence)))
        score = np.full(n, self.base_score)
        score_val = np.full(len(X_val), self.base_score) if has_val else None
        rng = np.random.default_rng(self.seed)
        self.trees_, self.history_ = [], []
        best_loss, best_iter, stale = math.inf, None, 0
        for t in range(self.n_trees):
            p = _sigmoid(score)
            g = p - y
            h = np.maximum(p * (1 - p), 1e-12)
            rows = np.arange(n) if self.subsample >= 1 else np.sort(
                rng.choice(n, size=max(1, int(n * self.subsample)), replace=False))
            feats = np.arange(n_feat) if self.colsample_bytree >= 1 else np.sort(
                rng.choice(n_feat, size=max(1, int(round(n_feat * self.colsample_bytree))), replace=False))
            tree, bin_split = self._grow(binned, g, h, rows, feats, edges)
            self.trees_.append(tree)
            score += self._traverse_binned(tree, bin_split, binned)
            line = {"tree": t + 1, "train_logloss": _logloss(y, _sigmoid(score))}
            if has_val:
                score_val += self._traverse(tree, X_val)[0]
                line["val_logloss"] = _logloss(y_val, _sigmoid(score_val))
                if line["val_logloss"] < best_loss - 1e-12:
                    best_loss, best_iter, stale = line["val_logloss"], t, 0
                else:
                    stale += 1
            self.history_.append(line)
            if progress is not None and (t + 1) % max(1, progress_every) == 0:
                progress(line)
            if has_val and self.early_stopping_rounds and stale >= self.early_stopping_rounds:
                break
        if has_val and best_iter is not None and self.early_stopping_rounds:
            self.trees_ = self.trees_[: best_iter + 1]
            self.best_iteration = best_iter + 1
        else:
            self.best_iteration = len(self.trees_)
        return self

    def _grow(self, binned, g, h, rows, feats, edges):
        """Grow one level-wise tree; returns (tree arrays, bin split index per node)."""
        nb, real = self.n_bins, self.n_bins - 1
        lam, msl = self.l2 + 1e-12, self.min_samples_leaf
        feat, thr, nanl, left, right, val, bsplit = [], [], [], [], [], [], []

        def new_node():
            for lst, v in ((feat, -1), (thr, 0.0), (nanl, 0), (left, -1), (right, -1), (val, 0.0), (bsplit, 0)):
                lst.append(v)
            return len(feat) - 1

        level = [new_node()]
        idx = np.asarray(rows, dtype=np.int64)
        loc = np.zeros(len(idx), dtype=np.int64)
        for depth in range(self.max_depth + 1):
            m = len(level)
            gi, hi = g[idx], h[idx]
            g_tot = np.bincount(loc, weights=gi, minlength=m)
            h_tot = np.bincount(loc, weights=hi, minlength=m)
            for j in range(m):
                val[level[j]] = float(-g_tot[j] / (h_tot[j] + lam) * self.learning_rate)
            if depth == self.max_depth:
                break
            best_gain = np.full(m, 1e-9)
            best_feat = np.full(m, -1, dtype=np.int64)
            best_bin = np.zeros(m, dtype=np.int64)
            best_nan = np.zeros(m, dtype=bool)
            parent = g_tot ** 2 / (h_tot + lam)
            ar = np.arange(m)
            cand = np.arange(real)
            for f in feats:
                key = loc * nb + binned[f][idx]
                gh = np.bincount(key, weights=gi, minlength=m * nb).reshape(m, nb)
                hh = np.bincount(key, weights=hi, minlength=m * nb).reshape(m, nb)
                ch = np.bincount(key, minlength=m * nb).reshape(m, nb)
                cg, chh, cc = np.cumsum(gh[:, :real], 1), np.cumsum(hh[:, :real], 1), np.cumsum(ch[:, :real], 1)
                c_tot = ch.sum(1)
                valid = cand <= len(edges[f])
                for nan_left in (False, True):
                    gl = cg + (gh[:, real:] if nan_left else 0.0)
                    hl = chh + (hh[:, real:] if nan_left else 0.0)
                    cl = cc + (ch[:, real:] if nan_left else 0)
                    gr, hr, cr = g_tot[:, None] - gl, h_tot[:, None] - hl, c_tot[:, None] - cl
                    ok = valid & (cl >= msl) & (cr >= msl)
                    gain = np.where(ok, gl ** 2 / (hl + lam) + gr ** 2 / (hr + lam) - parent[:, None], -np.inf)
                    k = np.argmax(gain, axis=1)
                    top = gain[ar, k]
                    better = top > best_gain
                    best_gain = np.where(better, top, best_gain)
                    best_feat = np.where(better, f, best_feat)
                    best_bin = np.where(better, k, best_bin)
                    best_nan = np.where(better, nan_left, best_nan)
            splitting = np.flatnonzero(best_feat >= 0)
            if len(splitting) == 0:
                break
            child_base = np.full(m, -1, dtype=np.int64)
            new_level = []
            for rank, j in enumerate(splitting):
                nid, f, b = level[j], int(best_feat[j]), int(best_bin[j])
                lid, rid = new_node(), new_node()
                feat[nid], thr[nid] = f, (float(edges[f][b]) if b < len(edges[f]) else BIG)
                nanl[nid], left[nid], right[nid], bsplit[nid] = int(best_nan[j]), lid, rid, b
                child_base[j] = 2 * rank
                new_level += [lid, rid]
            row_feat = best_feat[loc]
            keep = row_feat >= 0
            idx, loc, row_feat = idx[keep], loc[keep], row_feat[keep]
            new_loc = np.empty(len(idx), dtype=np.int64)
            for f in np.unique(row_feat):
                mk = row_feat == f
                bins = binned[f][idx[mk]]
                lj = loc[mk]
                go_left = np.where(bins == real, best_nan[lj], bins <= best_bin[lj])
                new_loc[mk] = child_base[lj] + np.where(go_left, 0, 1)
            level, loc = new_level, new_loc
        tree = {"feature": np.array(feat, dtype=np.int64), "threshold": np.array(thr, dtype=np.float64),
                "nan_left": np.array(nanl, dtype=np.int64), "left": np.array(left, dtype=np.int64),
                "right": np.array(right, dtype=np.int64), "value": np.array(val, dtype=np.float64)}
        return tree, np.array(bsplit, dtype=np.int64)

    def _traverse_binned(self, tree, bin_split, binned):
        """Leaf values of every training row, walking the binned table (used only while training)."""
        n = binned.shape[1]
        node = np.zeros(n, dtype=np.int64)
        rows = np.arange(n)
        real = self.n_bins - 1
        for _ in range(self.max_depth):
            f = tree["feature"][node]
            internal = f >= 0
            if not internal.any():
                break
            b = binned[np.where(internal, f, 0), rows]
            go_left = np.where(b == real, tree["nan_left"][node] == 1, b <= bin_split[node])
            nxt = np.where(go_left, tree["left"][node], tree["right"][node])
            node = np.where(internal, nxt, node)
        return tree["value"][node]

    # prediction ------------------------------------------------------------------------------------------------
    @staticmethod
    def _traverse(tree, X, contrib=None):
        """(leaf values, bias part) of every row; fills contrib (rows x features) when it is given."""
        n = len(X)
        node = np.zeros(n, dtype=np.int64)
        rows = np.arange(n)
        depth = 0
        while True:
            f = tree["feature"][node]
            internal = f >= 0
            if not internal.any():
                break
            fc = np.where(internal, f, 0)
            x = X[rows, fc]
            go_left = np.where(np.isnan(x), tree["nan_left"][node] == 1, x <= tree["threshold"][node])
            nxt = np.where(go_left, tree["left"][node], tree["right"][node])
            if contrib is not None:
                diff = np.where(internal, tree["value"][nxt] - tree["value"][node], 0.0)
                contrib[rows, fc] += diff
            node = np.where(internal, nxt, node)
            depth += 1
            if depth > MAX_DEPTH + 1:
                raise ValueError(BAD_MODEL)
        return tree["value"][node], tree["value"][0]

    def _check_cols(self, X):
        if X.shape[1] != self.n_features_:
            raise ValueError("the table has the wrong number of columns")

    def predict_raw(self, X) -> np.ndarray:
        """Log-odds score of every row (float64 array)."""
        X = as_matrix(X)
        self._check_cols(X)
        score = np.full(len(X), self.base_score)
        for tree in self.trees_:
            score += self._traverse(tree, X)[0]
        return score

    def predict_proba_array(self, X) -> np.ndarray:
        """Probability of class 1 for every row (array)."""
        return _sigmoid(self.predict_raw(X))

    def predict_proba(self, rows) -> list:
        """Probability of class 1 for each row of a list of feature lists (None means missing)."""
        return [float(v) for v in self.predict_proba_array(rows)]

    def contributions(self, X):
        """Approximate (Saabas) contributions: (bias array, rows x features array); bias + sum equals predict_raw."""
        X = as_matrix(X)
        self._check_cols(X)
        contrib = np.zeros(X.shape, dtype=np.float64)
        bias = np.full(len(X), self.base_score)
        for tree in self.trees_:
            bias += tree["value"][0]
            self._traverse(tree, X, contrib)
        return bias, contrib

    # save and load ---------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        """The JSON-ready form of the model."""
        params = {k: getattr(self, k, None) for k in _PARAM_KEYS}
        return {
            "model_type": MODEL_TYPE, "model_version": self.model_version, "feature_set": self.feature_set,
            "feature_names": list(self.feature_names or []), "n_features": self.n_features_, "classes": [0, 1],
            "class_counts": {"0": self.class_counts_[0], "1": self.class_counts_[1]},
            "base_score": self.base_score, "threshold": self._threshold, "params": params,
            "trees": [{k: v.tolist() for k, v in t.items()} for t in self.trees_],
        }

    def save(self, path) -> None:
        """Write the model as JSON; never overwrites an existing file (FileExistsError)."""
        with open(path, "x", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, allow_nan=False)

    @classmethod
    def load(cls, path):
        """Read and validate a saved model; ValueError with a fixed sentence for anything wrong."""
        with open(path, "rb") as fh:
            raw = fh.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError(BAD_MODEL)
        try:
            data = json.loads(raw.decode("utf-8"), parse_constant=_refuse_constant)
        except (ValueError, RecursionError):
            raise ValueError(BAD_MODEL) from None
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data):
        """Build a model from parsed JSON after checking every field; ValueError(BAD_MODEL) on any problem."""
        try:
            return cls._from_dict(data)
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError):
            raise ValueError(BAD_MODEL) from None

    @classmethod
    def _from_dict(cls, data):
        def bad():
            raise ValueError(BAD_MODEL)

        if not isinstance(data, dict) or data.get("model_type") != MODEL_TYPE:
            bad()
        for key in ("model_version", "feature_set"):
            if not _is_text(data[key]):
                bad()
        n_feat = data["n_features"]
        names = data["feature_names"]
        if not _is_int(n_feat) or not 1 <= n_feat <= MAX_FEATURES:
            bad()
        if not isinstance(names, list) or len(names) != n_feat:
            bad()
        if not all(_is_text(s) for s in names):
            bad()
        if data["classes"] != [0, 1] or any(_is_int(c) is False for c in data["classes"]):
            bad()
        counts = data["class_counts"]
        if not isinstance(counts, dict) or set(counts) != {"0", "1"}:
            bad()
        if not all(_is_int(v) and v >= 0 for v in counts.values()):
            bad()
        if not _is_bounded(data["base_score"], MAX_ABS_SCORE):
            bad()
        threshold = data["threshold"]
        if threshold is not None and (not _is_num(threshold) or not 0 <= threshold <= 1):
            bad()
        params = data["params"]
        if not isinstance(params, dict) or set(params) - set(_PARAM_KEYS):
            bad()
        if any(v is not None and not _is_num(v) for v in params.values()):
            bad()
        trees = data["trees"]
        if not isinstance(trees, list) or not 1 <= len(trees) <= MAX_TREES:
            bad()
        kept = {k: v for k, v in params.items() if v is not None and k != "best_iteration"}
        for key in ("n_trees", "max_depth", "min_samples_leaf", "early_stopping_rounds", "seed"):
            if key in kept:
                if not isinstance(kept[key], int) and float(kept[key]).is_integer() is False:
                    bad()
                kept[key] = int(kept[key])
        try:
            model = cls(model_version=data["model_version"], feature_set=data["feature_set"], feature_names=names,
                        **kept)
        except (ValueError, TypeError, OverflowError):
            bad()
        model.n_features_ = n_feat
        model.base_score = float(data["base_score"])
        model.class_counts_ = {0: counts["0"], 1: counts["1"]}
        model._threshold = None if threshold is None else float(threshold)
        model.trees_ = [cls._tree_from_json(t, n_feat) for t in trees]
        model.best_iteration = len(model.trees_)
        return model

    @staticmethod
    def _tree_from_json(t, n_feat):
        def bad():
            raise ValueError(BAD_MODEL)

        keys = ("feature", "threshold", "nan_left", "left", "right", "value")
        if not isinstance(t, dict) or set(t) != set(keys):
            bad()
        size = len(t["feature"])
        if not 1 <= size <= MAX_NODES or any(not isinstance(t[k], list) or len(t[k]) != size for k in keys):
            bad()
        for k in ("feature", "nan_left", "left", "right"):
            if not all(_is_int(v) for v in t[k]):
                bad()
        if not all(_is_bounded(v, MAX_ABS_THRESHOLD) for v in t["threshold"]):
            bad()
        if not all(_is_bounded(v, MAX_ABS_SCORE) for v in t["value"]):
            bad()
        depth = [0] * size
        parent_seen = [False] * size
        for i in range(size):
            f, lf, rt, nl = t["feature"][i], t["left"][i], t["right"][i], t["nan_left"][i]
            if nl not in (0, 1):
                bad()
            if f == -1:
                if lf != -1 or rt != -1:
                    bad()
                continue
            if not 0 <= f < n_feat or not (i < lf < size) or not (i < rt < size) or lf == rt:
                bad()
            if parent_seen[lf] or parent_seen[rt]:
                bad()
            parent_seen[lf] = parent_seen[rt] = True
            depth[lf] = depth[rt] = depth[i] + 1
            if depth[lf] > MAX_DEPTH:
                bad()
        if not all(parent_seen[1:]):
            bad()
        return {"feature": np.array(t["feature"], dtype=np.int64),
                "threshold": np.array(t["threshold"], dtype=np.float64),
                "nan_left": np.array(t["nan_left"], dtype=np.int64), "left": np.array(t["left"], dtype=np.int64),
                "right": np.array(t["right"], dtype=np.int64), "value": np.array(t["value"], dtype=np.float64)}


def model_file_size_ok(path) -> bool:
    """True when the file is small enough to load."""
    return os.path.getsize(path) <= MAX_BYTES
