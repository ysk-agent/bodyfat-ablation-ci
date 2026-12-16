"""Configuration, output-head definitions, and recorded assumptions (T12).

Every configurable default that encodes a project decision lives here so a
training run can dump its full config next to its results (T15).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class HeadSpec:
    """One output head: label column, tier column, training transform."""

    name: str
    label_var: str
    tier_var: str  # schema label-tier column governing this head
    unit: str
    transform: str = "identity"  # "identity" | "log1p"
    clip_lo: float = 0.0
    clip_hi: float = float("inf")
    min_tier: int = 1  # tier is capped at this value (worse) at best


# Heads follow schema.md section 7. Trunk fat is disambiguated into the two
# stored quantities; a bare "trunk_fat_pct" never appears. VAT/SAT area is the
# primary visceral output (visceral-definition.md) trained on a log scale:
# log1p is used so a true 0 cm2 label stays defined (assumption A1).
HEADS: tuple[HeadSpec, ...] = (
    HeadSpec("bodyfat_pct_incl_breast", "label_bodyfat_pct_incl_breast",
             "label_tier_bodyfat", "percent", clip_hi=100.0),
    # Constructed label, tier capped at 3 (schema section 6/7). Denominator
    # is weight - breast mass; men unchanged (assumption A2).
    HeadSpec("bodyfat_pct_excl_breast", "label_bodyfat_pct_excl_breast",
             "label_tier_bodyfat", "percent", clip_hi=100.0, min_tier=3),
    HeadSpec("trunk_fat_pct_of_trunk", "label_trunk_fat_pct_of_trunk",
             "label_tier_bodyfat", "percent", clip_hi=100.0),
    HeadSpec("trunk_fat_pct_of_total_fat", "label_trunk_fat_pct_of_total_fat",
             "label_tier_bodyfat", "percent", clip_hi=100.0),
    HeadSpec("vat_area_cm2", "label_vat_area_cm2", "label_tier_vat", "cm2",
             transform="log1p"),
    HeadSpec("sat_area_cm2", "label_sat_area_cm2", "label_tier_vat", "cm2",
             transform="log1p"),
    HeadSpec("fat_mass_kg", "label_fat_mass_kg", "label_tier_bodyfat", "kg"),
    HeadSpec("lean_soft_tissue_kg", "label_lean_soft_tissue_kg",
             "label_tier_bodyfat", "kg"),
)

HEAD_BY_NAME = {h.name: h for h in HEADS}

# Documented default loss weights by label-quality tier (schema section 6;
# numeric values are T12's to set, undecided item U-03). Tier 5 (home-BIA
# display / self-report) is excluded from label loss by default.
DEFAULT_TIER_WEIGHTS: dict[int, float] = {1: 1.0, 2: 1.0, 3: 0.5, 4: 0.2, 5: 0.0}


@dataclass
class ModelConfig:
    """Shared configuration for both model families."""

    seed: int = 20261216
    heads: tuple[str, ...] = tuple(h.name for h in HEADS)

    # --- recorded assumptions (see README "Assumptions") ---
    include_ancestry: bool = False       # A4: ancestry behind a flag, off
    include_bia: bool = False            # A5: BIA group off by default (U-07)
    include_derived: bool = True         # shell + classical-index features
    adults_only: bool = True             # A3: 18+ primary; minors flagged
    minor_age_years: float = 18.0
    tier_weights: dict[int, float] = field(
        default_factory=lambda: dict(DEFAULT_TIER_WEIGHTS))
    missing_tier_weight: float = 0.5     # unknown tier treated as tier 3
    use_survey_weight: bool = False      # U-09: off until T11/T13 decide

    # --- calibration terms (schema section 5) ---
    # Per calibration-group intercept, shrunk toward 0; never a feature.
    calibration_shrinkage_k: float = 50.0  # effective pseudo-count at 0
    apply_calibration_at_inference: bool = False  # new person -> b = 0

    # --- masked-panel augmentation ---
    mask_template_probs: dict[str, float] = field(default_factory=lambda: {
        "independent": 0.35,
        "minimal": 0.15,          # waist + height + sex + age only
        "circumference": 0.15,    # population + core + circumferences
        "core_only": 0.15,        # population + height/weight
        "single_group": 0.10,     # population + core + one random group
        "none": 0.10,
    })
    mask_variable_drop_prob: float = 0.05

    # --- gradient boosting ---
    gbm_n_aug_copies: int = 2
    gbm_max_iter: int = 300
    gbm_learning_rate: float = 0.06
    gbm_max_leaf_nodes: int = 31
    gbm_min_samples_leaf: int = 20
    gbm_l2_regularization: float = 1.0
    gbm_max_bins: int = 128  # 255 default is ~3x slower here, no gain expected
    gbm_min_head_rows: int = 30
    quantile_alphas: tuple[float, float] = (0.10, 0.90)

    # --- missing-token NN (NumPy implementation, see nn.py) ---
    nn_embedding_dim: int = 8
    nn_hidden_dims: tuple[int, int] = (128, 64)
    nn_epochs: int = 60
    nn_batch_size: int = 256
    nn_learning_rate: float = 2e-3
    nn_weight_decay: float = 1e-4
    nn_dropout: float = 0.10
    nn_val_frac: float = 0.10  # early-stopping split; 0 disables

    def head_specs(self) -> list[HeadSpec]:
        return [HEAD_BY_NAME[name] for name in self.heads]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tier_weights"] = {str(k): v for k, v in self.tier_weights.items()}
        return d
