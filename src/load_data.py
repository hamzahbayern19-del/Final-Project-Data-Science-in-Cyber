"""Load and parse the NSL-KDD network intrusion dataset."""

from pathlib import Path
from typing import Tuple

import pandas as pd

COLUMN_NAMES = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [name for name in COLUMN_NAMES[:41] if name not in CATEGORICAL_FEATURES]
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_NAME = "label"


def _read_nsl_kdd(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, header=None, names=COLUMN_NAMES)
    frame["is_attack"] = (frame[TARGET_NAME] != "normal").astype(int)
    return frame


def load_nsl_kdd_train(path) -> pd.DataFrame:
    """Load the official NSL-KDD training partition."""
    return _read_nsl_kdd(Path(path))


def load_nsl_kdd_test(path) -> pd.DataFrame:
    """Load the official NSL-KDD test partition."""
    return _read_nsl_kdd(Path(path))


def load_nsl_kdd_combined(train_path, test_path) -> pd.DataFrame:
    """Concatenate train and test sets for exploratory duplicate analysis."""
    train = load_nsl_kdd_train(train_path)
    test = load_nsl_kdd_test(test_path)
    combined = pd.concat([train, test], ignore_index=True)
    combined["partition"] = ["train"] * len(train) + ["test"] * len(test)
    return combined
