"""Transformer Feature Engineering cho các mô hình Machine Learning."""

from __future__ import annotations

from typing import Any, Final
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold

from ..data.loading import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

TARGET_ENCODING_COLUMNS: Final[tuple[str, ...]] = tuple(CATEGORICAL_FEATURES)
TARGET_ENCODING_SMOOTHING: Final[float] = 20.0
TARGET_ENCODING_FOLDS: Final[int] = 5
TARGET_ENCODING_RANDOM_STATE: Final[int] = 42

ENGINEERED_NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "risk_flags_count",
    "amount_to_balance_ratio",
    "amount_by_category_zscore",
    "velocity_burst_rate",
    "cvv_retry_x_merchant_risk",
    "impossible_travel_speed",
    "time_sin",
    "time_cos",
    "channel_device_freq",
    "log_amount_usd",
    "log_account_balance_usd",
    "log_distance_from_home_km",
    "log_hours_since_last_txn",
    "log_txn_count_last_24h",
    "log_velocity_score",
    "amount_x_merchant_risk",
    "velocity_x_foreign_transaction",
    "distance_x_ip_country_mismatch",
    "freq_merchant_category",
    "freq_card_type",
    "freq_auth_method",
    "freq_channel",
    "freq_device_type",
    "target_enc_merchant_category",
    "target_enc_card_type",
    "target_enc_auth_method",
    "target_enc_channel",
    "target_enc_device_type",
)

ALL_NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    *NUMERIC_FEATURES,
    *ENGINEERED_NUMERIC_FEATURES,
)


def get_numeric_features(X: pd.DataFrame | np.ndarray) -> list[str]:
    """Trả các đặc trưng số đang có trong X, gồm gốc và tạo thêm."""
    if isinstance(X, pd.DataFrame):
        return [c for c in ALL_NUMERIC_FEATURES if c in X.columns]
    return list(ALL_NUMERIC_FEATURES)


# Làm mượt target mean về prior để nhóm hiếm không bị quá khớp.
def _smoothed_target_mapping(
    categories: pd.Series,
    target: np.ndarray,
    prior: float,
) -> dict[str, float]:
    grouped = pd.DataFrame(
        {
            "category": categories.astype(str).to_numpy(),
            "target": target,
        }
    ).groupby("category", sort=False)["target"].agg(["sum", "count"])
    smoothed = (
        grouped["sum"] + TARGET_ENCODING_SMOOTHING * prior
    ) / (grouped["count"] + TARGET_ENCODING_SMOOTHING)
    return smoothed.to_dict()


def _positive_log1p(values: pd.Series) -> np.ndarray:
    array = np.nan_to_num(
        values.to_numpy(dtype=float),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return np.log1p(np.maximum(array, 0.0))


# Tạo tần suất, tương tác số và target encoding từ train.
class MLFeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo frequency encoding, Target Encoding và tương tác số từ train.

    ``fit_transform`` dùng Target Encoding OOF cho hàng train. ``transform`` dùng mapping fit trên toàn bộ phần train cho validation/test.
    """

    def __init__(self) -> None:
        self.category_amount_mean_: dict[str, float] = {}
        self.category_amount_std_: dict[str, float] = {}
        self.global_amount_mean_: float = 0.0
        self.global_amount_std_: float = 1.0
        self.channel_device_freqs_: dict[str, float] = {}
        self.category_frequencies_: dict[str, dict[str, float]] = {}
        self.target_encodings_: dict[str, dict[str, float]] = {}
        self.target_prior_: float = 0.0
        self.is_fitted_: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: Any = None,
    ) -> MLFeatureEngineer:
        """Chỉ fit các thống kê tổng hợp trên phần train được cung cấp."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        target: np.ndarray | None = None
        if y is not None:
            target = np.asarray(y, dtype=float)
            if (
                target.ndim != 1
                or len(target) != len(X)
                or not np.isfinite(target).all()
                or not np.isin(target, (0.0, 1.0)).all()
            ):
                raise ValueError("Target encoding requires one finite binary label per row.")
            self.target_prior_ = float(target.mean())
        else:
            self.target_prior_ = 0.0

        # 1. Thống kê amount toàn cục để dùng khi thiếu nhóm
        if "amount_usd" in X.columns:
            self.global_amount_mean_ = float(X["amount_usd"].mean())
            std_val = float(X["amount_usd"].std())
            self.global_amount_std_ = std_val if np.isfinite(std_val) and std_val > 1e-5 else 1.0
        else:
            self.global_amount_mean_ = 0.0
            self.global_amount_std_ = 1.0

        # 2. Trung bình và độ lệch chuẩn amount theo nhóm
        if "merchant_category" in X.columns and "amount_usd" in X.columns:
            stats = X.groupby("merchant_category")["amount_usd"].agg(["mean", "std"])
            self.category_amount_mean_ = stats["mean"].to_dict()
            self.category_amount_std_ = (
                stats["std"].fillna(self.global_amount_std_).to_dict()
            )
        else:
            self.category_amount_mean_ = {}
            self.category_amount_std_ = {}

        # 3. Bảng tần suất kết hợp channel và device_type
        if "channel" in X.columns and "device_type" in X.columns:
            pairs = X["channel"].astype(str) + "_" + X["device_type"].astype(str)
            pair_counts = pairs.value_counts(normalize=True)
            self.channel_device_freqs_ = pair_counts.to_dict()
        else:
            self.channel_device_freqs_ = {}

        # 4. Tần suất từng cột phân loại, chỉ học từ phần dùng để fit.
        self.category_frequencies_ = {}
        for column in CATEGORICAL_FEATURES:
            if column in X.columns:
                frequencies = X[column].astype(str).value_counts(normalize=True)
                self.category_frequencies_[column] = frequencies.to_dict()

        # 5. Validation/test dùng mapping Target Encoding đã làm mượt từ train.
        self.target_encodings_ = {}
        if target is not None:
            for column in TARGET_ENCODING_COLUMNS:
                if column in X.columns:
                    self.target_encodings_[column] = _smoothed_target_mapping(
                        X[column],
                        target,
                        self.target_prior_,
                    )

        self.is_fitted_ = True
        return self

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Any = None,
        **fit_params: Any,
    ) -> pd.DataFrame:
        """Fit mapping từ train và tạo Target Encoding OOF cho các hàng train."""
        self.fit(X, y)
        if y is None:
            return self.transform(X)

        target = np.asarray(y, dtype=np.int8)
        counts = np.bincount(target, minlength=2)
        encoded = self.transform(X)
        if counts.min() < 2:
            for column in TARGET_ENCODING_COLUMNS:
                output_column = f"target_enc_{column}"
                if output_column in encoded.columns:
                    encoded[output_column] = self.target_prior_
            return encoded

        n_splits = min(TARGET_ENCODING_FOLDS, int(counts.min()))
        # OOF target encoding: mỗi mapping chỉ học từ các fold còn lại.
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=TARGET_ENCODING_RANDOM_STATE,
        )
        out_of_fold = {
            column: np.full(len(X), self.target_prior_, dtype=float)
            for column in TARGET_ENCODING_COLUMNS
            if column in X.columns
        }
        for fit_indices, held_out_indices in splitter.split(np.zeros(len(target)), target):
            fold_target = target[fit_indices].astype(float)
            fold_prior = float(fold_target.mean())
            for column in out_of_fold:
                mapping = _smoothed_target_mapping(
                    X.iloc[fit_indices][column],
                    fold_target,
                    fold_prior,
                )
                held_out_categories = X.iloc[held_out_indices][column].astype(str)
                out_of_fold[column][held_out_indices] = (
                    held_out_categories.map(mapping).fillna(fold_prior).to_numpy(dtype=float)
                )

        for column, values in out_of_fold.items():
            encoded[f"target_enc_{column}"] = values
        return encoded

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Áp thống kê đã fit từ train và thêm các đặc trưng số."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        X_out = X.copy()

        # 1. risk_flags_count: tổng số cờ rủi ro đang bật
        existing_binary = [c for c in BINARY_FEATURES if c in X_out.columns]
        if existing_binary:
            X_out["risk_flags_count"] = (
                X_out[existing_binary].astype(bool).astype(float).sum(axis=1)
            )
        else:
            X_out["risk_flags_count"] = 0.0

        # 2. amount_to_balance_ratio: số tiền giao dịch chia số dư tài khoản
        if "amount_usd" in X_out.columns and "account_balance_usd" in X_out.columns:
            safe_balance = (
                np.maximum(X_out["account_balance_usd"].to_numpy(dtype=float), 0.0) + 1.0
            )
            X_out["amount_to_balance_ratio"] = (
                X_out["amount_usd"].to_numpy(dtype=float) / safe_balance
            )
        else:
            X_out["amount_to_balance_ratio"] = 0.0

        # 3. amount_by_category_zscore: chuẩn hóa số tiền theo nhóm merchant
        if "amount_usd" in X_out.columns and "merchant_category" in X_out.columns:
            cats = X_out["merchant_category"].astype(str)
            cat_mean = cats.map(self.category_amount_mean_).fillna(self.global_amount_mean_).to_numpy(dtype=float)
            cat_std = cats.map(self.category_amount_std_).fillna(self.global_amount_std_).to_numpy(dtype=float)
            safe_std = np.where(cat_std < 1e-5, self.global_amount_std_, cat_std)
            X_out["amount_by_category_zscore"] = (
                X_out["amount_usd"].to_numpy(dtype=float) - cat_mean
            ) / (safe_std + 1e-5)
        else:
            X_out["amount_by_category_zscore"] = 0.0

        # 4. velocity_burst_rate: tương tác velocity với số giao dịch và độ trễ
        if (
            "velocity_score" in X_out.columns
            and "txn_count_last_24h" in X_out.columns
            and "hours_since_last_txn" in X_out.columns
        ):
            safe_hours = (
                np.maximum(X_out["hours_since_last_txn"].to_numpy(dtype=float), 0.0) + 0.1
            )
            X_out["velocity_burst_rate"] = (
                X_out["velocity_score"].to_numpy(dtype=float)
                * X_out["txn_count_last_24h"].to_numpy(dtype=float)
            ) / safe_hours
        else:
            X_out["velocity_burst_rate"] = 0.0

        # 5. cvv_retry_x_merchant_risk: tương tác số lần thử CVV và rủi ro merchant
        if "cvv_retry_count" in X_out.columns and "merchant_risk_score" in X_out.columns:
            X_out["cvv_retry_x_merchant_risk"] = (
                X_out["cvv_retry_count"].to_numpy(dtype=float)
                * X_out["merchant_risk_score"].to_numpy(dtype=float)
            )
        else:
            X_out["cvv_retry_x_merchant_risk"] = 0.0

        # 6. impossible_travel_speed: khoảng cách từ nhà chia thời gian đã trôi qua
        if "distance_from_home_km" in X_out.columns and "hours_since_last_txn" in X_out.columns:
            safe_hours = (
                np.maximum(X_out["hours_since_last_txn"].to_numpy(dtype=float), 0.0) + 0.1
            )
            X_out["impossible_travel_speed"] = (
                X_out["distance_from_home_km"].to_numpy(dtype=float) / safe_hours
            )
        else:
            X_out["impossible_travel_speed"] = 0.0

        # 7 và 8. Mã hóa thời gian theo chu kỳ bằng time_sin và time_cos
        if "time_of_day_hour" in X_out.columns:
            hour_arr = X_out["time_of_day_hour"].to_numpy(dtype=float)
            X_out["time_sin"] = np.sin(2.0 * np.pi * hour_arr / 24.0)
            X_out["time_cos"] = np.cos(2.0 * np.pi * hour_arr / 24.0)
        else:
            X_out["time_sin"] = 0.0
            X_out["time_cos"] = 0.0

        # 9. channel_device_freq: tần suất của cặp channel và device
        if "channel" in X_out.columns and "device_type" in X_out.columns:
            pairs = X_out["channel"].astype(str) + "_" + X_out["device_type"].astype(str)
            X_out["channel_device_freq"] = pairs.map(
                getattr(self, "channel_device_freqs_", {})
            ).fillna(0.0).to_numpy(dtype=float)
        else:
            X_out["channel_device_freq"] = 0.0

        # 10–15. Biến đổi log giữ thứ tự và nén phân phối lệch phải.
        for source, output in (
            ("amount_usd", "log_amount_usd"),
            ("account_balance_usd", "log_account_balance_usd"),
            ("distance_from_home_km", "log_distance_from_home_km"),
            ("hours_since_last_txn", "log_hours_since_last_txn"),
            ("txn_count_last_24h", "log_txn_count_last_24h"),
            ("velocity_score", "log_velocity_score"),
        ):
            X_out[output] = (
                _positive_log1p(X_out[source]) if source in X_out.columns else 0.0
            )

        # 16–18. Tương tác theo nghiệp vụ với tỷ lệ và biến chỉ báo rõ ràng.
        if "amount_usd" in X_out.columns and "merchant_risk_score" in X_out.columns:
            X_out["amount_x_merchant_risk"] = (
                X_out["amount_usd"].to_numpy(dtype=float)
                * X_out["merchant_risk_score"].to_numpy(dtype=float)
                / 100.0
            )
        else:
            X_out["amount_x_merchant_risk"] = 0.0
        if "velocity_score" in X_out.columns and "is_foreign_transaction" in X_out.columns:
            X_out["velocity_x_foreign_transaction"] = (
                X_out["velocity_score"].to_numpy(dtype=float)
                * X_out["is_foreign_transaction"].astype(float).to_numpy()
            )
        else:
            X_out["velocity_x_foreign_transaction"] = 0.0
        if (
            "distance_from_home_km" in X_out.columns
            and "ip_country_mismatch" in X_out.columns
        ):
            X_out["distance_x_ip_country_mismatch"] = (
                X_out["distance_from_home_km"].to_numpy(dtype=float)
                * X_out["ip_country_mismatch"].astype(float).to_numpy()
            )
        else:
            X_out["distance_x_ip_country_mismatch"] = 0.0

        # 19–23. Tần suất danh mục chỉ fit trên phần train.
        frequency_maps = getattr(self, "category_frequencies_", {})
        for column in CATEGORICAL_FEATURES:
            output_column = f"freq_{column}"
            if column in X_out.columns:
                mapping = frequency_maps.get(column, {})
                X_out[output_column] = (
                    X_out[column].astype(str).map(mapping).fillna(0.0).to_numpy(dtype=float)
                )
            else:
                X_out[output_column] = 0.0

        # 24–28. Target mean chỉ dùng nhãn của phần được fit.
        target_maps = getattr(self, "target_encodings_", {})
        prior = float(getattr(self, "target_prior_", 0.0))
        for column in TARGET_ENCODING_COLUMNS:
            output_column = f"target_enc_{column}"
            if column in X_out.columns:
                X_out[output_column] = (
                    X_out[column]
                    .astype(str)
                    .map(target_maps.get(column, {}))
                    .fillna(prior)
                    .to_numpy(dtype=float)
                )
            else:
                X_out[output_column] = prior

        # Làm sạch NaN và inf trong các đặc trưng vừa tạo
        for col in ENGINEERED_NUMERIC_FEATURES:
            if col in X_out.columns:
                X_out[col] = np.nan_to_num(
                    X_out[col].to_numpy(dtype=float),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

        return X_out
