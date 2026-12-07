"""Các bộ tiền xử lý dùng chung cho pipeline ML và mạng nơ-ron."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .loading import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _boolean_to_float32(values: object) -> np.ndarray:
    """Đổi cột bool/nullable-bool thành 0/1 và giữ nguyên NaN."""
    return pd.DataFrame(values).astype("boolean").to_numpy(
        dtype=np.float32,
        na_value=np.nan,
    )


# Chỉ fit imputer và scaler trên train để validation/test không rò rỉ thống kê.
def make_preprocessor(
    *,
    scale_numeric: bool = True,
    sparse_threshold: float = 0.3,
) -> ColumnTransformer:
    """Tạo transformer chỉ được fit trên các hàng train.

    Biến số được điền bằng trung vị và có thể chuẩn hóa. Biến phân loại được điền bằng mode, one-hot và xử lý an toàn giá trị chưa gặp. Biến bool được điền bằng mode, giữ dạng 0/1 và không scale. Transformer không chứa ID hoặc nhãn.
    """
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(steps=numeric_steps)
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    binary = Pipeline(
        steps=[
            (
                "to_numeric",
                FunctionTransformer(
                    _boolean_to_float32,
                    feature_names_out="one-to-one",
                ),
            ),
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
            ("binary", binary, list(BINARY_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=sparse_threshold,
        verbose_feature_names_out=False,
    )
