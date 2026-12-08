from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from tfacd.data.data_inspector import (
    ATTACK_TYPE_CANDIDATES,
    LABEL_CANDIDATES,
    TIME_CANDIDATES,
    _find_candidate,
    identifier_like_columns,
)
from tfacd.data.temporal import build_sequence_index


@dataclass
class PreparedData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    num_classes: int
    feature_dim: int


def _resolve_column(frame: pd.DataFrame, configured: str, candidates: list[str]) -> str:
    if configured and configured != "auto":
        if configured not in frame.columns:
            raise KeyError(f"Configured column '{configured}' not found")
        return configured
    found = _find_candidate(list(frame.columns), candidates)
    if found is None:
        raise KeyError(f"Could not auto-detect a column from candidates: {candidates}")
    return found


def _resolve_target_columns(frame: pd.DataFrame, cfg: dict[str, Any]) -> tuple[str, str | None, str]:
    label_col = _resolve_column(frame, cfg.get("label_column", "auto"), LABEL_CANDIDATES)
    attack_type = _find_candidate(list(frame.columns), ATTACK_TYPE_CANDIDATES)
    target_col = attack_type if attack_type and frame[attack_type].nunique() > 2 else label_col
    return label_col, attack_type, target_col


def _feature_columns(
    frame: pd.DataFrame,
    cfg: dict[str, Any],
    label_col: str,
    attack_type: str | None,
    target_col: str,
) -> tuple[pd.DataFrame, list[str]]:
    explicit_drop = set(cfg.get("drop_columns", []))
    explicit_drop.update({label_col, target_col})
    if attack_type:
        explicit_drop.add(attack_type)

    x = frame.drop(columns=[c for c in explicit_drop if c in frame.columns]).copy()

    leakage_tokens = {"attack_label", "attack_type", "attack", "label", "class", "target"}
    auto_drop = [
        column
        for column in x.columns
        if column.lower().strip().replace(" ", "_") in leakage_tokens
    ]
    auto_drop += identifier_like_columns(list(x.columns), cfg.get("identifier_patterns", []))
    x = x.drop(columns=sorted(set(auto_drop)), errors="ignore")
    return x.replace([np.inf, -np.inf], np.nan), sorted(set(auto_drop))


def _coerce_numeric_like_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw CSV dtypes before feature selection/transforming.

    Numeric-like columns are converted to numeric dtypes so traffic metrics are
    not accidentally one-hot encoded as categories. Columns that are genuinely
    heterogeneous (for example a mixture of strings and floats in the same
    column) are normalized so every non-missing categorical value is a string.
    ``OneHotEncoder`` requires a categorical feature to have uniformly typed
    values; leaving ``["foo", 1.0]`` as an object column causes sklearn to fail
    during ``fit_transform`` with ``Got ['float', 'str']``.

    Missing values remain ``np.nan`` so the downstream categorical
    ``SimpleImputer`` can still handle them correctly.
    """
    out = frame.copy()
    for column in list(out.columns):
        if pd.api.types.is_numeric_dtype(out[column]):
            continue
        non_null = out[column].dropna()
        if non_null.empty:
            continue
        coerced = pd.to_numeric(non_null, errors="coerce")
        if coerced.notna().all():
            out[column] = pd.to_numeric(out[column], errors="coerce")
        else:
            # Genuinely categorical/object data may contain mixed Python types
            # (e.g. strings plus numeric placeholders). Normalize only the
            # non-missing values to strings; keep missing values as np.nan so
            # SimpleImputer(strategy="most_frequent") still works as intended.
            out[column] = out[column].map(lambda value: str(value) if pd.notna(value) else np.nan)
    return out


def _build_transformer(x_train: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric = list(x_train.select_dtypes(include=["number", "bool"]).columns)
    categorical = [column for column in x_train.columns if column not in numeric]

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=64)),
        ]
    )
    transformer = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return transformer, numeric, categorical


def _save_prepared(
    out: Path,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    transformer: ColumnTransformer,
    encoder: LabelEncoder,
    metadata: dict[str, Any],
    heldout_row_indices: np.ndarray | None = None,
) -> PreparedData:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "prepared.npz",
        x_train=x_train,
        y_train=y_train.astype(np.int64),
        x_val=x_val,
        y_val=y_val.astype(np.int64),
        x_test=x_test,
        y_test=y_test.astype(np.int64),
    )
    joblib.dump(transformer, out / "preprocessor.joblib")
    joblib.dump(encoder, out / "label_encoder.joblib")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if heldout_row_indices is not None:
        np.save(out / "heldout_row_indices.npy", heldout_row_indices.astype(np.int64))

    feature_dim = int(x_train.shape[-1])
    return PreparedData(
        x_train,
        y_train.astype(np.int64),
        x_val,
        y_val.astype(np.int64),
        x_test,
        y_test.astype(np.int64),
        metadata["num_classes"],
        feature_dim,
    )


def _write_session_split_manifest(
    output_dir: Path,
    session_meta: pd.DataFrame,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    test_ids: np.ndarray,
    *,
    split_parameters: dict[str, Any],
) -> dict[str, Any]:
    """Persist split hashes without publishing raw endpoint/session identifiers."""
    def fingerprint(ids: np.ndarray) -> tuple[int, str]:
        if len(ids) == 0:
            values: list[str] = []
        else:
            values = sorted(
                str(value)
                for value in session_meta.iloc[ids]["session_id"].drop_duplicates().tolist()
            )
        encoded = "\n".join(values).encode("utf-8")
        return len(values), hashlib.sha256(encoded).hexdigest()

    counts_and_hashes = {
        name: fingerprint(indices)
        for name, indices in (("train", train_ids), ("validation", val_ids), ("test", test_ids))
    }
    hashes = {name: item[1] for name, item in counts_and_hashes.items()}
    overall = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
    payload = {
        "manifest_version": 1,
        "method": "flow/session-disjoint split; chronological ordering when configured",
        "split_parameters": split_parameters,
        "sessions_per_split": {name: item[0] for name, item in counts_and_hashes.items()},
        "session_id_sha256_by_split": hashes,
        "session_split_sha256": overall,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "session_split_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return payload


def _sequences_to_tensor(
    transformer: ColumnTransformer,
    features: pd.DataFrame,
    window_indices: np.ndarray,
    sequence_ids: np.ndarray,
) -> np.ndarray:
    """Materialize flow-based windows as [N, seq_len, feature_dim]."""
    selected = window_indices[sequence_ids]
    unique_rows, inverse = np.unique(selected.reshape(-1), return_inverse=True)
    encoded = transformer.transform(features.iloc[unique_rows]).astype(np.float32)
    seq_len = selected.shape[1]
    return encoded[inverse].reshape(len(sequence_ids), seq_len, -1)


def _preprocess_row_based(config: dict[str, Any], frame: pd.DataFrame) -> PreparedData:
    cfg = config["data"]
    label_col, attack_type, target_col = _resolve_target_columns(frame, cfg)
    x, auto_drop = _feature_columns(frame, cfg, label_col, attack_type, target_col)
    y_raw = frame[target_col].astype(str).fillna("UNKNOWN")

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    seed = int(config.get("seed", 42))
    test_size = float(cfg.get("test_size", 0.15))
    val_size = float(cfg.get("validation_size", 0.15))
    split_strategy = cfg.get("split_strategy", "row_random")

    if split_strategy == "session_temporal":
        temporal_cfg = cfg.get("temporal", {})
        timestamp_column = temporal_cfg.get("timestamp_column", cfg.get("timestamp_column", "auto"))
        if timestamp_column == "auto":
            timestamp_column = _find_candidate(list(frame.columns), TIME_CANDIDATES)
        if not timestamp_column:
            raise ValueError("data.split_strategy='session_temporal' requires a timestamp column")
        seq_meta, window_indices = build_sequence_index(
            frame, sequence_length=1, stride=1, timestamp_column=timestamp_column,
            group_columns=temporal_cfg.get("group_columns"),
            inactivity_seconds=temporal_cfg.get("inactivity_seconds", 30.0),
            label_column=target_col,
        )
        chronological = bool(temporal_cfg.get("chronological_split", True))
        train_ids, val_ids, test_ids = _split_temporal_ids_by_session(
            seq_meta, test_size=test_size, val_size=val_size, seed=seed, chronological=chronological
        )
        if len(train_ids) == 0 or len(val_ids) == 0 or len(test_ids) == 0:
            raise ValueError(
                "Session-safe temporal row split failed: each of train/validation/test must contain at least one session. "
                f"Found train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)} windows across "
                f"{seq_meta['session_id'].nunique()} session(s)."
            )
        split_manifest = _write_session_split_manifest(
            Path(cfg["output_dir"]), seq_meta, train_ids, val_ids, test_ids,
            split_parameters={
                "seed": seed, "split_strategy": "session_temporal", "test_size": test_size,
                "validation_size": val_size, "timestamp_column": timestamp_column,
                "inactivity_seconds": temporal_cfg.get("inactivity_seconds", 30.0),
                "group_columns": temporal_cfg.get("group_columns"),
                "chronological_split": chronological,
            },
        )
        idx_train = window_indices[train_ids, 0]
        idx_val = window_indices[val_ids, 0]
        idx_test = window_indices[test_ids, 0]
        y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
        split_metadata = {
            "split_strategy": "session_temporal",
            "timestamp_column": timestamp_column,
            "inactivity_seconds": temporal_cfg.get("inactivity_seconds", 30.0),
            "sessions_train": int(seq_meta.iloc[train_ids]["session_id"].nunique()),
            "sessions_val": int(seq_meta.iloc[val_ids]["session_id"].nunique()),
            "sessions_test": int(seq_meta.iloc[test_ids]["session_id"].nunique()),
            "session_split_sha256": split_manifest["session_split_sha256"],
        }
    elif split_strategy == "row_random":
        idx = np.arange(len(y))
        idx_train_val, idx_test, y_train_val, y_test = train_test_split(
            idx, y, test_size=test_size, random_state=seed, stratify=y
        )
        relative_val = val_size / (1.0 - test_size)
        idx_train, idx_val, y_train, y_val = train_test_split(
            idx_train_val, y_train_val, test_size=relative_val, random_state=seed, stratify=y_train_val
        )
        split_metadata = {"split_strategy": "row_random"}
    else:
        raise ValueError(f"unknown data.split_strategy={split_strategy!r}; expected 'row_random' or 'session_temporal'")

    x_train, x_val, x_test = x.iloc[idx_train], x.iloc[idx_val], x.iloc[idx_test]

    transformer, numeric, categorical = _build_transformer(x_train)
    x_train_arr = transformer.fit_transform(x_train).astype(np.float32)
    x_val_arr = transformer.transform(x_val).astype(np.float32)
    x_test_arr = transformer.transform(x_test).astype(np.float32)

    auto_drop = sorted(set(auto_drop))
    metadata = {
        "split_mode": "row",
        "seed": seed,
        **split_metadata,
        "target_column": target_col,
        "input_columns": list(x.columns),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "feature_dim": int(x_train_arr.shape[1]),
        "num_classes": int(len(encoder.classes_)),
        "classes": encoder.classes_.tolist(),
        "auto_dropped_leakage": auto_drop,
        "sequence_length": 1,
        "temporal_windows": False,
    }
    return _save_prepared(
        Path(cfg["output_dir"]),
        x_train_arr,
        y_train,
        x_val_arr,
        y_val,
        x_test_arr,
        y_test,
        transformer,
        encoder,
        metadata,
        heldout_row_indices=idx_test,
    )


def _split_temporal_ids_by_session(
    seq_meta: pd.DataFrame,
    test_size: float,
    val_size: float,
    seed: int = 42,
    chronological: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split windows by session, optionally preserving chronological order.

    With chronological=True:
        earliest sessions -> train
        next sessions     -> validation
        latest sessions   -> test

    All windows belonging to one session remain within one split.
    """
    required = {"session_id"}
    missing = required - set(seq_meta.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    session_ids = seq_meta["session_id"].drop_duplicates().to_numpy()

    if len(session_ids) == 0:
        empty = np.array([], dtype=np.int64)
        return empty.copy(), empty.copy(), empty.copy()

    if chronological:
        if "start_time" not in seq_meta:
            raise ValueError(
                "chronological=True requires a start_time column"
            )

        start_times = pd.to_datetime(
            seq_meta["start_time"],
            format="ISO8601",
            errors="coerce",
            utc=True,
        )

        if start_times.isna().any():
            raise ValueError(
                "chronological split cannot proceed because start_time "
                "contains missing or invalid timestamps"
            )

        # Determine each session's earliest start time, then order sessions
        # from earliest to latest. Stable sorting makes tie handling deterministic.
        timed = pd.DataFrame(
            {
                "session_id": seq_meta["session_id"].to_numpy(),
                "_start_time": start_times.to_numpy(),
            }
        )

        session_starts = timed.groupby(
            "session_id",
            sort=False,
        )["_start_time"].min()

        ordered_sessions = session_starts.sort_values(
            kind="mergesort"
        ).index.to_numpy()

    else:
        rng = np.random.default_rng(seed)
        ordered_sessions = session_ids.copy()
        rng.shuffle(ordered_sessions)

    # Preserve the project's existing size-allocation policy.
    total_sessions = len(ordered_sessions)

    test_count = (
        max(1, int(round(total_sessions * test_size)))
        if total_sessions > 1
        else 1
    )

    val_count = (
        max(1, int(round(total_sessions * val_size)))
        if total_sessions > 2
        else 0
    )

    if total_sessions <= 3:
        train_count = max(
            1,
            total_sessions - test_count - val_count,
        )
    else:
        train_count = total_sessions - test_count - val_count

    if train_count <= 0:
        train_count = 1

    if test_count + val_count >= total_sessions:
        val_count = max(
            0,
            total_sessions - test_count - 1,
        )
        train_count = total_sessions - test_count - val_count

    if chronological:
        # Do not shuffle these groups: assign contiguous chronological ranges.
        train_sessions = ordered_sessions[:train_count]

        val_sessions = ordered_sessions[
            train_count : train_count + val_count
        ]

        test_sessions = ordered_sessions[
            train_count + val_count :
        ]

    else:
        # Preserve the existing randomized, but session-safe, split.
        test_sessions = ordered_sessions[:test_count]

        val_sessions = ordered_sessions[
            test_count : test_count + val_count
        ]

        train_sessions = ordered_sessions[
            test_count + val_count :
        ]

    # Use positional row indices because the returned IDs index seq_meta and
    # window_indices, rather than relying on seq_meta's external index labels.
    session_values = seq_meta["session_id"].to_numpy()

    def indices_for(sessions: np.ndarray) -> np.ndarray:
        pieces = [
            np.flatnonzero(session_values == session)
            for session in sessions
        ]

        pieces = [piece for piece in pieces if len(piece)]

        if not pieces:
            return np.array([], dtype=np.int64)

        return np.concatenate(pieces).astype(np.int64, copy=False)

    train_ids = indices_for(train_sessions)
    val_ids = indices_for(val_sessions)
    test_ids = indices_for(test_sessions)

    return train_ids, val_ids, test_ids

def _preprocess_temporal(config: dict[str, Any], frame: pd.DataFrame) -> PreparedData:
    cfg = config["data"]
    temporal_cfg = cfg.get("temporal", {})
    seq_len = int(cfg.get("sequence_length", 1))
    stride = int(cfg.get("sequence_stride", 1))

    label_col, attack_type, target_col = _resolve_target_columns(frame, cfg)
    timestamp_column = temporal_cfg.get("timestamp_column", cfg.get("timestamp_column", "auto"))
    if timestamp_column == "auto":
        timestamp_column = _find_candidate(list(frame.columns), TIME_CANDIDATES)
    if not timestamp_column:
        raise ValueError(
            "sequence_length > 1 requires a timestamp column for flow/session windowing"
        )

    seq_meta, window_indices = build_sequence_index(
        frame,
        sequence_length=seq_len,
        stride=stride,
        timestamp_column=timestamp_column,
        group_columns=temporal_cfg.get("group_columns"),
        inactivity_seconds=temporal_cfg.get("inactivity_seconds", 30.0),
        label_column=target_col,
    )
    if len(seq_meta) == 0:
        raise ValueError(
            "No flow/session windows were produced. Lower sequence_length or inspect the dataset."
        )

    # The canonical split is derived from single-observation session metadata.
    # This prevents short sessions disappearing before L>1 windows are created
    # from changing split membership relative to the L=1 baseline.
    singleton_meta, singleton_indices = build_sequence_index(
        frame, sequence_length=1, stride=1, timestamp_column=timestamp_column,
        group_columns=temporal_cfg.get("group_columns"),
        inactivity_seconds=temporal_cfg.get("inactivity_seconds", 30.0),
        label_column=target_col,
    )
    seed = int(config.get("seed", 42))
    test_size = float(cfg.get("test_size", 0.15))
    val_size = float(cfg.get("validation_size", 0.15))
    chronological = bool(temporal_cfg.get("chronological_split", True))
    train_single_ids, val_single_ids, test_single_ids = _split_temporal_ids_by_session(
        singleton_meta, test_size, val_size, seed=seed, chronological=chronological,
    )
    train_sessions = set(singleton_meta.iloc[train_single_ids]["session_id"].astype(str))
    val_sessions = set(singleton_meta.iloc[val_single_ids]["session_id"].astype(str))
    test_sessions = set(singleton_meta.iloc[test_single_ids]["session_id"].astype(str))
    train_ids = np.flatnonzero(seq_meta["session_id"].astype(str).isin(train_sessions).to_numpy())
    val_ids = np.flatnonzero(seq_meta["session_id"].astype(str).isin(val_sessions).to_numpy())
    test_ids = np.flatnonzero(seq_meta["session_id"].astype(str).isin(test_sessions).to_numpy())

    # REVIEW FIX (P0 - leakage-safe split fallback): this used to silently fall
    # back to a random sequence-level train_test_split whenever the session-safe
    # split produced an empty split. That fallback does NOT keep a session in a
    # single split, so overlapping/adjacent windows from the same session could
    # land on both sides of train/test - reintroducing exactly the leakage the
    # session-safe splitter exists to prevent. A leakage-safe split silently
    # becoming a leakage-prone one is a correctness bug, not something to
    # recover from quietly. Fail loudly with a diagnostic instead, so the person
    # running preprocessing has to make a deliberate choice (fewer sessions,
    # different session/group_columns, or accept the tradeoff explicitly) rather
    # than unknowingly training/evaluating on a leaky split.
    if len(train_ids) == 0 or len(val_ids) == 0 or len(test_ids) == 0:
        total_sessions = int(singleton_meta["session_id"].nunique())
        raise ValueError(
            "Session-safe temporal split failed: could not assign every split "
            f"(train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}) "
            f"at least one session out of {total_sessions} total session(s) for "
            f"test_size={test_size}, validation_size={val_size}. Refusing to fall "
            "back to a random sequence-level split, since that would allow "
            "overlapping windows from the same session to leak across train/test. "
            "Fix by: increasing the dataset/session count, lowering "
            "test_size/validation_size, adjusting temporal.group_columns or "
            "temporal.inactivity_seconds so sessions merge/split differently, or "
            "explicitly accepting a non-session-safe split by changing this code "
            "path with full awareness of the leakage tradeoff."
        )

    split_manifest = _write_session_split_manifest(
        Path(cfg["output_dir"]), singleton_meta, train_single_ids, val_single_ids, test_single_ids,
        split_parameters={
            "seed": seed, "split_strategy": "session_temporal", "test_size": test_size,
            "validation_size": val_size, "timestamp_column": timestamp_column,
            "inactivity_seconds": temporal_cfg.get("inactivity_seconds", 30.0),
            "group_columns": temporal_cfg.get("group_columns"),
            "chronological_split": chronological,
        },
    )
    # Use a shared class vocabulary across L=1 and L>1. A class absent from
    # sequence endpoints should be reported with zero support, not removed.
    encoder = LabelEncoder()
    encoder.fit(frame[target_col].astype(str).fillna("UNKNOWN"))
    y = encoder.transform(seq_meta["label"].astype(str))

    features, _ = _feature_columns(frame, cfg, label_col, attack_type, target_col)
    # Fit on the same raw training-session rows as L=1, not only rows included
    # in one of the complete L-length windows.
    train_rows = np.unique(singleton_indices[train_single_ids].reshape(-1))
    transformer, numeric, categorical = _build_transformer(features.iloc[train_rows])
    transformer.fit(features.iloc[train_rows])

    x_train_arr = _sequences_to_tensor(transformer, features, window_indices, train_ids)
    x_val_arr = _sequences_to_tensor(transformer, features, window_indices, val_ids)
    x_test_arr = _sequences_to_tensor(transformer, features, window_indices, test_ids)

    # Preserve one endpoint row index per sequence IN PREDICTION ORDER. This is
    # required to compare the L=1 and L>1 models on exactly the same held-out rows.
    heldout_row_indices = window_indices[test_ids][:, -1].astype(np.int64, copy=False)

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    test_sequence_meta = seq_meta.iloc[test_ids].copy()
    test_sequence_meta["final_row_index"] = heldout_row_indices
    test_sequence_meta.to_json(out / "test_sequence_index.json", orient="records", indent=2)

    metadata = {
        "split_mode": "temporal_sequence",
        "split_strategy": "session_temporal",
        "seed": seed,
        "target_column": target_col,
        "input_columns": list(features.columns),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "feature_dim": int(x_train_arr.shape[-1]),
        "num_classes": int(len(encoder.classes_)),
        "classes": encoder.classes_.tolist(),
        "sequence_length": seq_len,
        "sequence_stride": stride,
        "temporal_windows": True,
        "timestamp_column": timestamp_column,
        "inactivity_seconds": temporal_cfg.get("inactivity_seconds", 30.0),
        "sequences_total": int(len(seq_meta)),
        "sequences_train": int(len(train_ids)),
        "sequences_val": int(len(val_ids)),
        "sequences_test": int(len(test_ids)),
        "sessions_train": int(singleton_meta.iloc[train_single_ids]["session_id"].nunique()),
        "sessions_val": int(singleton_meta.iloc[val_single_ids]["session_id"].nunique()),
        "sessions_test": int(singleton_meta.iloc[test_single_ids]["session_id"].nunique()),
        "session_split_sha256": split_manifest["session_split_sha256"],
    }
    return _save_prepared(
        out,
        x_train_arr,
        y[train_ids],
        x_val_arr,
        y[val_ids],
        x_test_arr,
        y[test_ids],
        transformer,
        encoder,
        metadata,
        heldout_row_indices=heldout_row_indices,
    )


def preprocess(config: dict[str, Any]) -> PreparedData:
    cfg = config["data"]
    raw_path = Path(cfg["raw_csv"])
    chunks = []
    for chunk in pd.read_csv(raw_path, nrows=cfg.get("max_rows"), low_memory=False, chunksize=100000):
        chunks.append(chunk)
    frame = pd.concat(chunks, ignore_index=True)
    frame = _coerce_numeric_like_columns(frame)

    seq_len = int(cfg.get("sequence_length", 1))
    if seq_len > 1:
        return _preprocess_temporal(config, frame)
    if seq_len != 1:
        raise ValueError("sequence_length must be >= 1")
    return _preprocess_row_based(config, frame)


def load_prepared(output_dir: str | Path) -> PreparedData:
    out = Path(output_dir)
    arrays = np.load(out / "prepared.npz")
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    return PreparedData(
        arrays["x_train"],
        arrays["y_train"],
        arrays["x_val"],
        arrays["y_val"],
        arrays["x_test"],
        arrays["y_test"],
        metadata["num_classes"],
        metadata["feature_dim"],
    )


def heldout_indices(config: dict[str, Any]) -> np.ndarray:
    """Return held-out raw CSV row indices for streaming replay checks.

    Row-based preprocessing reproduces the stratified test split directly.
    Temporal preprocessing reads the saved final-row indices of test windows.
    """
    cfg = config["data"]
    out = Path(cfg["output_dir"])
    saved = out / "heldout_row_indices.npy"
    if saved.exists():
        return np.load(saved)

    raw_path = Path(cfg["raw_csv"])
    header = pd.read_csv(raw_path, nrows=0)
    label_col = _resolve_column(header, cfg.get("label_column", "auto"), LABEL_CANDIDATES)
    attack_type = _find_candidate(list(header.columns), ATTACK_TYPE_CANDIDATES)

    usecols = {label_col} | ({attack_type} if attack_type else set())
    chunks = []
    for chunk in pd.read_csv(raw_path, nrows=cfg.get("max_rows"), usecols=list(usecols), dtype=str, chunksize=100000):
        chunks.append(chunk)
    target_frame = pd.concat(chunks, ignore_index=True)
    target_col = attack_type if attack_type and target_frame[attack_type].nunique() > 2 else label_col
    y_raw = target_frame[target_col].astype(str).fillna("UNKNOWN")
    y = LabelEncoder().fit_transform(y_raw)

    seed = int(config.get("seed", 42))
    test_size = float(cfg.get("test_size", 0.15))
    val_size = float(cfg.get("validation_size", 0.15))

    idx = np.arange(len(y))
    idx_trainval, idx_test, y_trainval, y_test = train_test_split(
        idx, y, test_size=test_size, random_state=seed, stratify=y
    )
    relative_val = val_size / (1.0 - test_size)
    train_test_split(idx_trainval, y_trainval, test_size=relative_val, random_state=seed, stratify=y_trainval)

    prepared_path = out / "prepared.npz"
    if prepared_path.exists():
        metadata_path = out / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        if metadata.get("split_mode", "row") == "row":
            prepared_y_test = np.load(prepared_path)["y_test"]
            if not np.array_equal(y_test, prepared_y_test):
                raise AssertionError(
                    "heldout_indices() reproduced a different split than prepared.npz's y_test - "
                    "preprocess()'s split logic or config (seed/test_size/validation_size/max_rows) "
                    "changed without this function being updated to match. Refusing to return "
                    "indices that would silently replay the wrong rows."
                )
    return idx_test
