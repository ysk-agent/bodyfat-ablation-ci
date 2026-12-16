"""Processed sex/weight/height features with leakage-safe standardization.

Unit P8. Implements the "Processing sex, weight, and height" and
"Sex-normalized hip ratio" sections of
``research/feature-engineering/feature-candidates.md``:

* height only as the denominator of dimensionless circumference/height
  ratios;
* weight only inside density proxies (no BMI form);
* sex only through within-sex (optionally sex x age-band)
  z-standardization against training-fold reference statistics,
  including ``z_log_waist_hip_ratio``.

Unit P8b generalizes the sex-normalized variant to every eligible
canonical candidate (``normalized.py`` /
``sex_normalized_variants.csv``): requested by base feature name,
emitted as ``z_sex_<feature>`` / ``z_sex_log_<feature>`` under a
raw / normalized / both ablation condition.

No model connection, no training, no I/O, no imputation, standard
library only. See README.md for the API, fallback rules, and the
leakage contract the tests prove.
"""

from .derived import (
    DENSITY_PROXY_FEATURES,
    DERIVED_FEATURES,
    DERIVED_FEATURE_NAMES,
    HEIGHT_RATIO_FEATURES,
    DerivedFeatureSpec,
    compute_derived_features,
)
from .normalized import (
    SEX_NORMALIZED_BASE_FEATURES,
    SEX_NORMALIZED_VARIANT_NAMES,
    SEX_NORMALIZED_VARIANTS,
    NormalizedVariantSpec,
    get_normalized_variant,
)
from .standardizer import (
    DEFAULT_Z_FEATURES,
    SEX_NORMALIZED_CONDITIONS,
    CellStats,
    NotFittedError,
    ProcessedFeatureConfig,
    ProcessedFeatureTransformer,
    sex_normalized_ablation_config,
)

__all__ = [
    "DEFAULT_Z_FEATURES",
    "DENSITY_PROXY_FEATURES",
    "DERIVED_FEATURES",
    "DERIVED_FEATURE_NAMES",
    "HEIGHT_RATIO_FEATURES",
    "SEX_NORMALIZED_BASE_FEATURES",
    "SEX_NORMALIZED_CONDITIONS",
    "SEX_NORMALIZED_VARIANT_NAMES",
    "SEX_NORMALIZED_VARIANTS",
    "CellStats",
    "DerivedFeatureSpec",
    "NormalizedVariantSpec",
    "NotFittedError",
    "ProcessedFeatureConfig",
    "ProcessedFeatureTransformer",
    "compute_derived_features",
    "get_normalized_variant",
    "sex_normalized_ablation_config",
]
