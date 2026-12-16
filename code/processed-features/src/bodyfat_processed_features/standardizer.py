"""Leakage-safe fit/transform standardization for processed features (P8).

The transformer implements the two reference-distribution features from
``research/feature-engineering/feature-candidates.md``:

* within-sex z-standardization of caller-specified features, using
  training-fold statistics only, optionally within sex x age band;
* ``z_log_waist_hip_ratio = (ln(waist/hip) - mean_ref) / sd_ref`` with
  the same reference statistics (emitted unless
  ``include_z_log_waist_hip_ratio=False``);
* generalized sex-normalized variants (unit P8b): canonical base
  features requested by name via ``sex_normalized_features`` emit
  ``z_sex_<feature>`` / ``z_sex_log_<feature>`` per the specification
  in :mod:`bodyfat_processed_features.normalized`, under a raw /
  normalized / both ablation condition
  (``sex_normalized_condition``;
  :func:`sex_normalized_ablation_config` builds a config whose output
  is exactly one condition). Log-scale variants of non-positive
  bases are ``None``.

Leakage contract
----------------
``fit(train_rows)`` is the only method that estimates statistics, and
it reads only the rows handed to it. ``transform(rows)`` never
recomputes anything from the rows it transforms: each output row is a
function of that input row and the frozen statistics stored by
``fit``. Consequently a row's transformed values are unchanged when
other rows are permuted, added, or removed, and transforming a single
row alone gives the same result as transforming it inside a batch.
The test suite proves these properties directly.

Reference-group fallback
------------------------
For each standardized feature, statistics are stored at up to three
levels: sex x age band (only when ``age_band_edges`` is configured),
sex, and pooled (all training rows with a usable value, regardless of
sex). At transform time the most specific *usable* level wins, where
usable means ``n >= min_cell_n`` and a positive, finite standard
deviation. The fallback chain is::

    (sex, age band) -> (sex) -> pooled -> None

* A sparse or constant sex x age-band cell falls back to the sex level.
* A sparse or constant sex cell falls back to the pooled level
  (unless ``allow_pooled_fallback=False``, in which case it is
  ``None``).
* Missing or unrecognized sex (including ``intersex_or_other`` and
  ``unknown``) has no sex level, so it uses the pooled level directly
  (or ``None`` when pooled fallback is disabled).
* Missing, non-finite, or negative age (when age bands are configured)
  skips the band level and uses the sex level.
* A feature with no usable level at all (for example hip circumference
  absent from the whole training fold, as in NHANES before 2017-2018)
  transforms to ``None`` for every row. ``fit`` does not fail on such
  features; panels differ by era and that is expected.

The pooled level is a deliberate, documented compromise for sparse
cells and unknown sex: it reintroduces some between-sex level
difference for exactly those rows. Set ``allow_pooled_fallback=False``
for the strict within-sex-only variant; the choice belongs to the
ablation, not to this code.

Inputs and outputs
------------------
``fit``/``transform`` accept either an iterable of row mappings
(contract variable names -> cleaned values) or a pandas-like frame
(any object with ``columns`` and ``to_dict("records")``; pandas itself
is not imported). ``transform`` always returns a list of dicts, one
per input row, in input order, with a fixed key set
(:attr:`ProcessedFeatureTransformer.output_feature_names`): the
dimensionless circumference/height ratios, the density proxies, one
``z_<feature>`` per configured z-feature, and
``z_log_waist_hip_ratio``. Raw ``sex_recorded``, ``weight_kg``,
``height_cm``, and any BMI form are never emitted.

A z-feature name may name a derived feature from
:mod:`bodyfat_processed_features.derived` (the default) or any numeric
input column (for example ``skinfold_triceps_mm`` or a feature
precomputed by unit N4); derived names take precedence over raw
columns of the same name. Standardizing raw ``weight_kg`` or
``height_cm`` is not forbidden in code, because ablation arms differ,
but it is outside the processed condition and never happens by
default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence, Union

from .common import AGE, SEX, Row, Value, as_float, is_missing, normalize_sex
from .normalized import (
    SEX_NORMALIZED_BASE_FEATURES,
    NormalizedVariantSpec,
    get_normalized_variant,
)
from .derived import (
    DENSITY_PROXY_FEATURES,
    HEIGHT_RATIO_FEATURES,
    LOG_WAIST_HIP_RATIO,
    compute_derived_features,
)

__all__ = [
    "DEFAULT_Z_FEATURES",
    "SEX_NORMALIZED_CONDITIONS",
    "ProcessedFeatureConfig",
    "ProcessedFeatureTransformer",
    "CellStats",
    "NotFittedError",
    "sex_normalized_ablation_config",
]

#: Ablation conditions for requested sex-normalized bases: emit the
#: raw base only, the normalized variant only, or both.
SEX_NORMALIZED_CONDITIONS: tuple[str, ...] = ("raw", "normalized", "both")

# Default standardized set: log circumference/height ratio for every
# site, plus log density proxies (logs because density proxies are
# right-skewed; the raw proxies are still emitted unstandardized).
# z_log_waist_hip_ratio is added on top of this set, always.
DEFAULT_Z_FEATURES: tuple[str, ...] = tuple(
    f"log_{name}" for name in HEIGHT_RATIO_FEATURES
) + tuple(f"log_{name}" for name in DENSITY_PROXY_FEATURES)

_SNAPSHOT_VERSION = 2
_SUPPORTED_SNAPSHOT_VERSIONS = (1, 2)


class NotFittedError(RuntimeError):
    """Raised when ``transform``/snapshot is called before ``fit``."""


@dataclass(frozen=True)
class CellStats:
    """Reference statistics for one feature in one reference cell.

    ``sd`` is ``None`` when it is undefined (``n <= ddof``). Cells are
    stored even when unusable, so a snapshot shows exactly what the
    training fold contained; usability is decided at transform time
    from ``n``, ``sd``, and the configured ``min_cell_n``.
    """

    n: int
    mean: float
    sd: Optional[float]


@dataclass(frozen=True)
class ProcessedFeatureConfig:
    """Configuration for :class:`ProcessedFeatureTransformer`.

    * ``z_features``: features to z-standardize within the reference
      group, emitted as ``z_<feature>``. Derived-feature names or raw
      numeric column names. May be empty; ``z_log_waist_hip_ratio`` is
      emitted regardless.
    * ``age_band_edges``: optional strictly increasing age edges, e.g.
      ``(30, 40, 50)`` gives bands ``<30``, ``[30,40)``, ``[40,50)``,
      ``>=50`` within each sex. ``None`` (default) standardizes within
      sex only.
    * ``min_cell_n``: minimum training-fold count for a reference cell
      to be usable; sparser cells fall back to the next level.
      Default 30. This is a starting value, not a measured optimum.
    * ``ddof``: delta degrees of freedom for the standard deviation;
      1 (sample SD, default) or 0 (population SD).
    * ``include_height_ratios`` / ``include_density_proxies``: emit the
      raw dimensionless ratios / density proxies alongside the
      z-features.
    * ``allow_pooled_fallback``: allow the pooled (both-sex) level as
      the last fallback; see the module docstring.
    * ``sex_normalized_features``: canonical base features (see
      :data:`bodyfat_processed_features.SEX_NORMALIZED_BASE_FEATURES`)
      requested by base name; each emits its specification variant
      ``z_sex_<feature>`` / ``z_sex_log_<feature>`` (scale fixed by
      the specification, not per-request) and/or the raw base,
      according to ``sex_normalized_condition``. Unknown or
      ineligible base names raise ``ValueError``.
    * ``sex_normalized_condition``: ``"raw"`` (raw bases only, no
      reference statistics estimated for them), ``"normalized"``
      (variants only), or ``"both"`` (default). Raw and normalized
      are separate ablation conditions; see
      :func:`sex_normalized_ablation_config` for a config whose
      output is exactly one condition.
    * ``include_z_log_waist_hip_ratio``: emit the legacy P8 hip
      feature (default ``True``, as in P8). Set ``False`` for a pure
      raw/normalized ablation output; the generalized variant is
      requested as base ``waist_hip_ratio`` instead.
    """

    z_features: tuple[str, ...] = DEFAULT_Z_FEATURES
    age_band_edges: Optional[tuple[float, ...]] = None
    min_cell_n: int = 30
    ddof: int = 1
    include_height_ratios: bool = True
    include_density_proxies: bool = True
    allow_pooled_fallback: bool = True
    sex_normalized_features: tuple[str, ...] = ()
    sex_normalized_condition: str = "both"
    include_z_log_waist_hip_ratio: bool = True

    def __post_init__(self) -> None:
        z_features = tuple(self.z_features)
        for name in z_features:
            if not isinstance(name, str) or not name:
                raise ValueError(f"z_features must be non-empty strings, got {name!r}")
        if len(set(z_features)) != len(z_features):
            raise ValueError(f"z_features contains duplicates: {z_features!r}")
        object.__setattr__(self, "z_features", z_features)

        if self.age_band_edges is not None:
            edges = tuple(float(edge) for edge in self.age_band_edges)
            if not edges:
                raise ValueError("age_band_edges must be non-empty or None")
            if any(not math.isfinite(edge) for edge in edges):
                raise ValueError(f"age_band_edges must be finite, got {edges!r}")
            if any(b <= a for a, b in zip(edges, edges[1:])):
                raise ValueError(
                    f"age_band_edges must be strictly increasing, got {edges!r}"
                )
            object.__setattr__(self, "age_band_edges", edges)

        if isinstance(self.min_cell_n, bool) or not isinstance(self.min_cell_n, int):
            raise ValueError(f"min_cell_n must be an int, got {self.min_cell_n!r}")
        if self.min_cell_n < 1:
            raise ValueError(f"min_cell_n must be >= 1, got {self.min_cell_n}")
        if self.ddof not in (0, 1):
            raise ValueError(f"ddof must be 0 or 1, got {self.ddof!r}")

        normalized = tuple(self.sex_normalized_features)
        for name in normalized:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "sex_normalized_features must be non-empty strings, "
                    f"got {name!r}"
                )
        if len(set(normalized)) != len(normalized):
            raise ValueError(
                f"sex_normalized_features contains duplicates: {normalized!r}"
            )
        unknown = [
            name for name in normalized
            if name not in SEX_NORMALIZED_BASE_FEATURES
        ]
        if unknown:
            raise ValueError(
                "sex_normalized_features has no sex-normalized variant "
                f"for {unknown!r}; eligible bases are "
                "SEX_NORMALIZED_BASE_FEATURES (see normalized.py for "
                "the eligibility rules)"
            )
        object.__setattr__(self, "sex_normalized_features", normalized)
        if self.sex_normalized_condition not in SEX_NORMALIZED_CONDITIONS:
            raise ValueError(
                "sex_normalized_condition must be one of "
                f"{SEX_NORMALIZED_CONDITIONS!r}, "
                f"got {self.sex_normalized_condition!r}"
            )


def sex_normalized_ablation_config(
    condition: str,
    base_features: Sequence[str],
    *,
    age_band_edges: Optional[tuple[float, ...]] = None,
    min_cell_n: int = 30,
    ddof: int = 1,
    allow_pooled_fallback: bool = True,
) -> ProcessedFeatureConfig:
    """Config whose output is exactly one raw/normalized condition.

    ``condition`` is ``"raw"``, ``"normalized"``, or ``"both"``;
    ``base_features`` are canonical base names from
    ``SEX_NORMALIZED_BASE_FEATURES``. Height ratios, density
    proxies, legacy ``z_features``, and the legacy hip feature are
    all switched off, so the three conditions differ only in
    whether each requested base appears raw, sex-normalized, or
    both. ``age_band_edges`` selects the sex x age-band reference
    instead of sex only, identically in every condition.
    """
    return ProcessedFeatureConfig(
        z_features=(),
        age_band_edges=age_band_edges,
        min_cell_n=min_cell_n,
        ddof=ddof,
        include_height_ratios=False,
        include_density_proxies=False,
        allow_pooled_fallback=allow_pooled_fallback,
        sex_normalized_features=tuple(base_features),
        sex_normalized_condition=condition,
        include_z_log_waist_hip_ratio=False,
    )


# Reference-cell key: () pooled, (sex,), or (sex, band_label).
_CellKey = tuple[str, ...]


def _format_edge(edge: float) -> str:
    return f"{edge:g}"


def _band_labels(edges: tuple[float, ...]) -> tuple[str, ...]:
    labels = [f"lt{_format_edge(edges[0])}"]
    labels += [
        f"{_format_edge(lo)}_{_format_edge(hi)}"
        for lo, hi in zip(edges, edges[1:])
    ]
    labels.append(f"ge{_format_edge(edges[-1])}")
    return tuple(labels)


def _coerce_rows(rows: object, argument: str) -> list[Row]:
    """Normalize fit/transform input to a list of row mappings.

    Accepts an iterable of mappings or a pandas-like frame (``columns``
    attribute plus ``to_dict("records")``) without importing pandas.
    A single mapping is rejected: wrap one row in a list, so a column
    dict is never silently read as a row.
    """
    if isinstance(rows, (str, bytes)) or isinstance(rows, Mapping):
        raise TypeError(
            f"{argument} must be an iterable of row mappings or a "
            f"DataFrame-like object, got {type(rows).__name__}"
        )
    to_dict = getattr(rows, "to_dict", None)
    if callable(to_dict) and hasattr(rows, "columns"):
        records = to_dict("records")
        return _coerce_rows(records, argument)
    if not isinstance(rows, Iterable):
        raise TypeError(
            f"{argument} must be an iterable of row mappings or a "
            f"DataFrame-like object, got {type(rows).__name__}"
        )
    coerced: list[Row] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(
                f"{argument}[{index}] must be a mapping, "
                f"got {type(row).__name__}"
            )
        coerced.append(row)
    return coerced


class ProcessedFeatureTransformer:
    """Fit reference statistics on a training fold; transform any rows.

    Typical use inside a cross-validation loop::

        transformer = ProcessedFeatureTransformer(
            ProcessedFeatureConfig(age_band_edges=(30, 40, 50))
        )
        train_features = transformer.fit_transform(train_rows)
        test_features = transformer.transform(test_rows)

    ``fit`` may be called again to refit on a new training fold; the
    previous statistics are replaced wholesale. Statistics can be
    persisted with the model artifact via :meth:`stats_snapshot` and
    restored without refitting via :meth:`from_snapshot`, so the exact
    reference distribution behind a prediction is auditable.
    """

    def __init__(self, config: Optional[ProcessedFeatureConfig] = None) -> None:
        self._config = config if config is not None else ProcessedFeatureConfig()
        # Features whose reference statistics are estimated: the
        # configured z-features plus log waist-hip ratio, always.
        fit_features = list(self._config.z_features)
        if (
            self._config.include_z_log_waist_hip_ratio
            and LOG_WAIST_HIP_RATIO not in fit_features
        ):
            fit_features.append(LOG_WAIST_HIP_RATIO)
        self._fit_features: tuple[str, ...] = tuple(fit_features)
        self._normalized_specs: tuple[NormalizedVariantSpec, ...] = tuple(
            get_normalized_variant(name)
            for name in self._config.sex_normalized_features
        )
        # Statistics keys: legacy z-features by feature name,
        # sex-normalized variants by variant name (so a legacy
        # z_<feature> and a variant of the same base never collide).
        # The raw condition estimates no reference statistics.
        stats_keys = list(self._fit_features)
        if self._config.sex_normalized_condition != "raw":
            stats_keys.extend(
                spec.variant_name for spec in self._normalized_specs
            )
        self._stats_keys: tuple[str, ...] = tuple(stats_keys)
        self._stats: Optional[dict[str, dict[_CellKey, CellStats]]] = None
        self._n_train_rows: Optional[int] = None

    # -- introspection -------------------------------------------------

    @property
    def config(self) -> ProcessedFeatureConfig:
        return self._config

    @property
    def is_fitted(self) -> bool:
        return self._stats is not None

    @property
    def n_train_rows(self) -> Optional[int]:
        """Rows handed to the last ``fit`` (``None`` before fitting)."""
        return self._n_train_rows

    @property
    def output_feature_names(self) -> tuple[str, ...]:
        """Fixed output key set, in emission order (known before fit)."""
        names: list[str] = []
        if self._config.include_height_ratios:
            names.extend(HEIGHT_RATIO_FEATURES)
        if self._config.include_density_proxies:
            names.extend(DENSITY_PROXY_FEATURES)
        names.extend(f"z_{name}" for name in self._config.z_features)
        if self._config.include_z_log_waist_hip_ratio:
            hip_z = f"z_{LOG_WAIST_HIP_RATIO}"
            if hip_z not in names:
                names.append(hip_z)
        condition = self._config.sex_normalized_condition
        for spec in self._normalized_specs:
            if condition in ("raw", "both"):
                names.append(spec.base_feature)
            if condition in ("normalized", "both"):
                names.append(spec.variant_name)
        # A raw base may already be emitted above (height ratios,
        # density proxies); keep the first occurrence only.
        return tuple(dict.fromkeys(names))

    # -- reference groups ----------------------------------------------

    def _age_band(self, row: Row) -> Optional[str]:
        edges = self._config.age_band_edges
        if edges is None:
            return None
        age = as_float(AGE, row.get(AGE))
        if age is None or age < 0.0:
            return None
        labels = _band_labels(edges)
        for edge, label in zip(edges, labels):
            if age < edge:
                return label
        return labels[-1]

    def _cell_keys_for_row(self, row: Row) -> list[_CellKey]:
        """Fallback chain for a row, most specific level first."""
        sex = normalize_sex(row.get(SEX))
        keys: list[_CellKey] = []
        if sex is not None:
            band = self._age_band(row)
            if band is not None:
                keys.append((sex, band))
            keys.append((sex,))
        if self._config.allow_pooled_fallback:
            keys.append(())
        return keys

    def _feature_value(
        self, feature: str, row: Row, derived: Mapping[str, Value]
    ) -> Value:
        if feature in derived:
            return derived[feature]
        return as_float(feature, row.get(feature))

    def _base_value(
        self,
        spec: NormalizedVariantSpec,
        row: Row,
        derived: Mapping[str, Value],
    ) -> Value:
        """Raw (pre-scale) value of a sex-normalized base feature.

        Resolution order: a package derived feature of the same
        name; an explicit input column under the base (registry
        canonical) name, e.g. precomputed by unit N4; the package
        derived alias named in the specification (with its unit
        factor), when the input column is absent or missing.
        """
        base = spec.base_feature
        if base in derived:
            return derived[base]
        if base in row and not is_missing(row.get(base)):
            return as_float(base, row.get(base))
        alias = spec.package_derived_name
        if alias is not None and alias in derived:
            value = derived[alias]
            return None if value is None else value * spec.derived_value_factor
        return as_float(base, row.get(base))

    @staticmethod
    def _scaled_value(spec: NormalizedVariantSpec, value: Value) -> Value:
        """Apply the specification scale; log of non-positive is None."""
        if value is None:
            return None
        if spec.scale == "log":
            return math.log(value) if value > 0.0 else None
        return value

    # -- fit ------------------------------------------------------------

    def fit(self, train_rows: Union[Iterable[Row], object]) -> "ProcessedFeatureTransformer":
        """Estimate reference statistics from training-fold rows only.

        Only usable (present, finite) values contribute, per feature
        and per cell; a feature absent from the whole training fold
        simply gets no cells. Returns ``self``. Raises ``ValueError``
        on an empty training fold rather than fitting empty statistics
        silently.
        """
        rows = _coerce_rows(train_rows, "train_rows")
        if not rows:
            raise ValueError("fit requires at least one training row")

        collected: dict[str, dict[_CellKey, list[float]]] = {
            key: {} for key in self._stats_keys
        }
        for row in rows:
            derived = compute_derived_features(row)
            sex = normalize_sex(row.get(SEX))
            band = self._age_band(row) if sex is not None else None
            keys: list[_CellKey] = [()]
            if sex is not None:
                keys.append((sex,))
                if band is not None:
                    keys.append((sex, band))
            values: dict[str, Value] = {
                feature: self._feature_value(feature, row, derived)
                for feature in self._fit_features
            }
            if self._config.sex_normalized_condition != "raw":
                for spec in self._normalized_specs:
                    values[spec.variant_name] = self._scaled_value(
                        spec, self._base_value(spec, row, derived)
                    )
            for stats_key, value in values.items():
                if value is None:
                    continue
                cells = collected[stats_key]
                for key in keys:
                    cells.setdefault(key, []).append(value)

        stats: dict[str, dict[_CellKey, CellStats]] = {}
        for feature, cells in collected.items():
            feature_stats: dict[_CellKey, CellStats] = {}
            for key, values in cells.items():
                n = len(values)
                mean = math.fsum(values) / n
                if n > self._config.ddof:
                    variance = (
                        math.fsum((value - mean) ** 2 for value in values)
                        / (n - self._config.ddof)
                    )
                    sd: Optional[float] = math.sqrt(variance)
                else:
                    sd = None
                feature_stats[key] = CellStats(n=n, mean=mean, sd=sd)
            stats[feature] = feature_stats

        self._stats = stats
        self._n_train_rows = len(rows)
        return self

    def fit_transform(
        self, train_rows: Union[Iterable[Row], object]
    ) -> list[dict[str, Value]]:
        """Fit on training rows and transform those same rows."""
        rows = _coerce_rows(train_rows, "train_rows")
        self.fit(rows)
        return self.transform(rows)

    # -- transform ------------------------------------------------------

    def _z_score(
        self, feature: str, value: Value, keys: Sequence[_CellKey]
    ) -> Value:
        if value is None:
            return None
        assert self._stats is not None  # guarded by transform()
        cells = self._stats[feature]
        for key in keys:
            cell = cells.get(key)
            if cell is None:
                continue
            if cell.n < self._config.min_cell_n:
                continue
            if cell.sd is None or cell.sd <= 0.0 or not math.isfinite(cell.sd):
                continue
            return (value - cell.mean) / cell.sd
        return None

    def transform(
        self, rows: Union[Iterable[Row], object]
    ) -> list[dict[str, Value]]:
        """Transform rows with the frozen training-fold statistics.

        Never estimates anything from ``rows``: each output row depends
        only on the corresponding input row and the statistics stored
        by :meth:`fit`. Raises :class:`NotFittedError` before fitting.
        """
        if self._stats is None:
            raise NotFittedError(
                "ProcessedFeatureTransformer.transform called before fit"
            )
        coerced = _coerce_rows(rows, "rows")
        output: list[dict[str, Value]] = []
        for row in coerced:
            derived = compute_derived_features(row)
            keys = self._cell_keys_for_row(row)
            result: dict[str, Value] = {}
            if self._config.include_height_ratios:
                for name in HEIGHT_RATIO_FEATURES:
                    result[name] = derived[name]
            if self._config.include_density_proxies:
                for name in DENSITY_PROXY_FEATURES:
                    result[name] = derived[name]
            for feature in self._fit_features:
                value = self._feature_value(feature, row, derived)
                result[f"z_{feature}"] = self._z_score(feature, value, keys)
            condition = self._config.sex_normalized_condition
            for spec in self._normalized_specs:
                base_value = self._base_value(spec, row, derived)
                if condition in ("raw", "both") and (
                    spec.base_feature not in result
                ):
                    result[spec.base_feature] = base_value
                if condition in ("normalized", "both"):
                    result[spec.variant_name] = self._z_score(
                        spec.variant_name,
                        self._scaled_value(spec, base_value),
                        keys,
                    )
            output.append(result)
        return output

    # -- snapshot --------------------------------------------------------

    @staticmethod
    def _cell_key_to_str(key: _CellKey) -> str:
        if len(key) == 0:
            return "pooled"
        if len(key) == 1:
            return f"sex:{key[0]}"
        return f"sex_age:{key[0]}:{key[1]}"

    @staticmethod
    def _cell_key_from_str(text: str) -> _CellKey:
        if text == "pooled":
            return ()
        parts = text.split(":")
        if len(parts) == 2 and parts[0] == "sex" and parts[1] in ("male", "female"):
            return (parts[1],)
        if (
            len(parts) == 3
            and parts[0] == "sex_age"
            and parts[1] in ("male", "female")
            and parts[2]
        ):
            return (parts[1], parts[2])
        raise ValueError(f"unrecognized reference-cell key {text!r}")

    def stats_snapshot(self) -> dict[str, object]:
        """JSON-serializable snapshot of config + reference statistics.

        Store this with the model artifact: it is the complete record
        of the training-fold reference distribution behind every
        z-feature, including cells too sparse to be usable.
        """
        if self._stats is None:
            raise NotFittedError(
                "ProcessedFeatureTransformer.stats_snapshot called before fit"
            )
        config = self._config
        return {
            "version": _SNAPSHOT_VERSION,
            "n_train_rows": self._n_train_rows,
            "config": {
                "z_features": list(config.z_features),
                "age_band_edges": (
                    list(config.age_band_edges)
                    if config.age_band_edges is not None
                    else None
                ),
                "min_cell_n": config.min_cell_n,
                "ddof": config.ddof,
                "include_height_ratios": config.include_height_ratios,
                "include_density_proxies": config.include_density_proxies,
                "allow_pooled_fallback": config.allow_pooled_fallback,
                "sex_normalized_features": list(
                    config.sex_normalized_features
                ),
                "sex_normalized_condition": config.sex_normalized_condition,
                "include_z_log_waist_hip_ratio": (
                    config.include_z_log_waist_hip_ratio
                ),
            },
            "stats": {
                feature: {
                    self._cell_key_to_str(key): {
                        "n": cell.n,
                        "mean": cell.mean,
                        "sd": cell.sd,
                    }
                    for key, cell in sorted(
                        cells.items(), key=lambda item: self._cell_key_to_str(item[0])
                    )
                }
                for feature, cells in self._stats.items()
            },
        }

    @classmethod
    def from_snapshot(
        cls, snapshot: Mapping[str, object]
    ) -> "ProcessedFeatureTransformer":
        """Restore a fitted transformer from :meth:`stats_snapshot`.

        No training rows are read; the restored transformer transforms
        identically to the one that produced the snapshot.
        """
        if snapshot.get("version") not in _SUPPORTED_SNAPSHOT_VERSIONS:
            raise ValueError(
                f"unsupported snapshot version {snapshot.get('version')!r}"
            )
        raw_config = snapshot.get("config")
        raw_stats = snapshot.get("stats")
        if not isinstance(raw_config, Mapping) or not isinstance(raw_stats, Mapping):
            raise ValueError("snapshot must contain 'config' and 'stats' mappings")
        edges = raw_config.get("age_band_edges")
        config = ProcessedFeatureConfig(
            z_features=tuple(raw_config.get("z_features", ())),  # type: ignore[arg-type]
            age_band_edges=tuple(edges) if edges is not None else None,  # type: ignore[arg-type]
            min_cell_n=raw_config.get("min_cell_n", 30),  # type: ignore[arg-type]
            ddof=raw_config.get("ddof", 1),  # type: ignore[arg-type]
            include_height_ratios=bool(raw_config.get("include_height_ratios", True)),
            include_density_proxies=bool(
                raw_config.get("include_density_proxies", True)
            ),
            allow_pooled_fallback=bool(raw_config.get("allow_pooled_fallback", True)),
            sex_normalized_features=tuple(
                raw_config.get("sex_normalized_features", ())  # type: ignore[arg-type]
            ),
            sex_normalized_condition=str(
                raw_config.get("sex_normalized_condition", "both")
            ),
            include_z_log_waist_hip_ratio=bool(
                raw_config.get("include_z_log_waist_hip_ratio", True)
            ),
        )
        transformer = cls(config)
        if set(raw_stats) != set(transformer._stats_keys):
            raise ValueError(
                "snapshot stats features do not match the snapshot config: "
                f"{sorted(raw_stats)} vs {sorted(transformer._stats_keys)}"
            )
        stats: dict[str, dict[_CellKey, CellStats]] = {}
        for feature, cells in raw_stats.items():
            if not isinstance(cells, Mapping):
                raise ValueError(f"snapshot stats for {feature!r} must be a mapping")
            feature_stats: dict[_CellKey, CellStats] = {}
            for key_text, cell in cells.items():
                if not isinstance(cell, Mapping):
                    raise ValueError(
                        f"snapshot cell {feature!r}/{key_text!r} must be a mapping"
                    )
                sd = cell.get("sd")
                feature_stats[cls._cell_key_from_str(str(key_text))] = CellStats(
                    n=int(cell["n"]),  # type: ignore[arg-type]
                    mean=float(cell["mean"]),  # type: ignore[arg-type]
                    sd=None if sd is None else float(sd),  # type: ignore[arg-type]
                )
            stats[str(feature)] = feature_stats
        transformer._stats = stats
        n_train_rows = snapshot.get("n_train_rows")
        transformer._n_train_rows = (
            None if n_train_rows is None else int(n_train_rows)  # type: ignore[arg-type]
        )
        return transformer
