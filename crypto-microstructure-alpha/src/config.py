"""Project configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations used by the project."""

    root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    tardis_download_dir: Path = PROJECT_ROOT / "data" / "raw" / "tardis"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    charts_dir: Path = PROJECT_ROOT / "results" / "charts"
    metrics_dir: Path = PROJECT_ROOT / "results" / "metrics"

    @property
    def default_book_csv(self) -> Path:
        return self.raw_data_dir / "book.csv"

    @property
    def default_trades_csv(self) -> Path:
        return self.raw_data_dir / "trades.csv"

    @property
    def processed_dataset(self) -> Path:
        return self.processed_data_dir / "features_targets.csv"


@dataclass(frozen=True)
class DataConfig:
    """Raw data and sampling assumptions."""

    timestamp_col: str = "timestamp"
    resample_freq: str = "1s"
    max_quote_staleness_seconds: int = 10


@dataclass(frozen=True)
class FeatureConfig:
    """Feature windows expressed in seconds."""

    return_windows_seconds: tuple[int, ...] = (5, 10, 30)
    volatility_windows_seconds: tuple[int, ...] = (10, 30, 60)
    trade_windows_seconds: tuple[int, ...] = (5, 15, 30)


@dataclass(frozen=True)
class TargetConfig:
    """Prediction target definition."""

    horizon_seconds: int = 30
    target_col: str = "target_30s"
    forward_return_col: str = "future_return_30s"


@dataclass(frozen=True)
class SplitConfig:
    """Chronological train/validation/test split."""

    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    test_fraction: float = 0.20


@dataclass(frozen=True)
class ModelConfig:
    """Model and signal thresholds."""

    random_state: int = 42
    logistic_c: float = 1.0
    tree_n_estimators: int = 300
    tree_max_depth: int | None = 6
    tree_min_samples_leaf: int = 50
    imbalance_threshold: float = 0.20
    probability_threshold_grid: tuple[float, ...] = (
        0.50,
        0.525,
        0.55,
        0.575,
        0.60,
        0.625,
        0.65,
        0.675,
        0.70,
    )


@dataclass(frozen=True)
class BacktestConfig:
    """Simple long/flat execution assumptions."""

    default_probability_threshold: float = 0.65
    fee_bps: float = 1.0
    slippage_bps: float = 1.0
    spread_cross_fraction: float = 0.5
    min_trades_for_threshold_selection: int = 10


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration object."""

    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


def with_resample_frequency(config: AppConfig, resample_freq: str) -> AppConfig:
    """Return a copy of ``config`` with a different sampling frequency."""

    return AppConfig(
        paths=config.paths,
        data=DataConfig(
            timestamp_col=config.data.timestamp_col,
            resample_freq=resample_freq,
            max_quote_staleness_seconds=config.data.max_quote_staleness_seconds,
        ),
        features=config.features,
        target=config.target,
        split=config.split,
        model=config.model,
        backtest=config.backtest,
    )
