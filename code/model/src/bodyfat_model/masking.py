"""Masked-panel augmentation.

Training randomly drops variable groups so the fitted model can infer from
any measured subset, including panels no single source dataset has (the
structural-missingness pattern of one dataset must not become a fingerprint
the model memorises). Masked inputs are relabelled mostly structural (1),
sometimes unknown (10) or measured-missing (2), matching how an unmeasured
panel presents at inference. Labels are never masked here; partial-label
handling is the loss mask's job.

Dependency propagation (N5 findings F1/F2/F4): dropping a source variable
or group also drops every feature transitively derived from it
(contract.FEATURE_DEPENDENCIES), plus provenance companions that record the
dropped panel's composition. Without this a masked panel leaks the dropped
measurement through its derivatives: waist through waist_height_ratio /
relative_fat_mass_pct / navy_bodyfat_pct / waist shell features, weight
through bmi_kg_m2 (and deurenberg_bodyfat_pct through BMI), sex/age through
the classical-formula features, a skinfold through shell features and
skinfold_sum_mm. Per-variable dropout propagates the same way, per row.
"""

from __future__ import annotations

import numpy as np

from .config import ModelConfig
from .contract import (BREAST_CAT_VARS, FEATURE_DEPENDENCIES, FeatureSpec,
                       STATUS_MEASURED_MISSING, STATUS_STRUCTURAL,
                       STATUS_UNKNOWN, PreparedData)

# Independent-mode per-group drop probabilities.
GROUP_DROP_PROB: dict[str, float] = {
    "population": 0.05,
    "core": 0.15,
    "circumference": 0.25,
    "length_breadth_depth": 0.50,
    "skinfold": 0.50,
    "ultrasound": 0.60,
    "breast": 0.50,
    "bia": 0.50,
    "derived_shell": 0.40,
    "derived_index": 0.40,
    "method_site": 0.30,
}

# Dropping a source group must also drop the groups derived from it;
# otherwise augmentation leaks the dropped measurements through their
# derivatives (e.g. BMI revealing weight, shell area revealing waist +
# skinfold, RFM/Navy/Deurenberg revealing sex and age). Every group in the
# spec has an entry; an empty list means no group is derived from it (its
# provenance companions, if any, are in GROUP_DEPENDENT_VARIABLES, and
# variable-level dependents propagate via FEATURE_DEPENDENCIES).
# Notes on the less obvious entries:
# - population -> derived_index: RFM/Navy/Deurenberg encode sex, Deurenberg
#   also age. -> bia: the device estimate may use entered age/sex
#   (unconfirmed inputs, dropped conservatively).
# - core -> bia: same, for entered height/weight.
# - length_breadth_depth -> derived_shell: segment volumes use measured
#   segment lengths (alternative to height-derived lengths).
# - method_site -> breast: bra interval bounds and the breast estimate
#   chain derive from bra_system / bra_cup_label.
GROUP_DEPENDENCIES: dict[str, list[str]] = {
    "population": ["derived_index", "bia"],
    "core": ["derived_shell", "derived_index", "bia"],
    "circumference": ["derived_shell", "derived_index", "breast"],
    "length_breadth_depth": ["derived_shell"],
    "skinfold": ["derived_shell", "derived_index"],
    "ultrasound": ["derived_shell"],
    "breast": [],
    "bia": [],
    "derived_shell": [],
    "derived_index": [],
    "method_site": ["breast"],
}

# Provenance companions: variables outside the dropped group whose value
# records that group's presence/composition, so they must drop with it even
# though no FEATURE_DEPENDENCIES entry forces it (e.g. bra_cup_label +
# bra_system jointly reveal the dropped cup-difference interval;
# shell_input_family_* records which thickness family the panel had).
GROUP_DEPENDENT_VARIABLES: dict[str, list[str]] = {
    "circumference": [
        "circumference_method", "waist_site_code", "hip_site_code",
        "chest_site_code", "neck_site_code", "upper_arm_site_code",
        "thigh_site_code", "calf_site_code",
    ],
    "skinfold": ["skinfold_caliper_type"],
    "breast": list(BREAST_CAT_VARS),
    "derived_shell": [
        "shell_input_family_upper_arm", "shell_input_family_waist",
        "shell_input_family_thigh", "shell_input_family_calf",
        "shell_input_family_forearm", "segment_length_source",
    ],
}

MINIMAL_PANEL_NUMERIC = {"waist_circ_cm", "height_cm", "age_years"}
MINIMAL_PANEL_CAT = {"sex_recorded", "waist_site_code"}

_CIRCUMFERENCE_PANEL_GROUPS = {"population", "core", "circumference",
                               "method_site"}
_CORE_PANEL_GROUPS = {"population", "core", "method_site"}


def expand_dropped_groups(groups: set[str]) -> set[str]:
    """Transitive closure of ``groups`` under GROUP_DEPENDENCIES."""
    expanded = set(groups)
    frontier = list(groups)
    while frontier:
        group = frontier.pop()
        for dep in GROUP_DEPENDENCIES.get(group, []):
            if dep not in expanded:
                expanded.add(dep)
                frontier.append(dep)
    return expanded


def _build_dependents() -> dict[str, frozenset[str]]:
    """Reverse transitive closure of FEATURE_DEPENDENCIES."""
    direct: dict[str, set[str]] = {}
    for feature, sources in FEATURE_DEPENDENCIES.items():
        for source in sources:
            direct.setdefault(source, set()).add(feature)
    dependents: dict[str, frozenset[str]] = {}
    for source in direct:
        seen: set[str] = set()
        frontier = list(direct[source])
        while frontier:
            feature = frontier.pop()
            if feature in seen:
                continue
            seen.add(feature)
            frontier.extend(direct.get(feature, ()))
        dependents[source] = frozenset(seen)
    return dependents


_DEPENDENTS = _build_dependents()


def transitive_dependents(variable: str) -> frozenset[str]:
    """Every feature transitively derived from ``variable``."""
    return _DEPENDENTS.get(variable, frozenset())


def _close_over_dependents(dropped: set[str]) -> set[str]:
    """Add every transitive dependent of the dropped variables."""
    closed = set(dropped)
    for var in dropped:
        closed.update(transitive_dependents(var))
    return closed


def _masked_status(rng: np.random.Generator, shape) -> np.ndarray:
    return rng.choice(
        [STATUS_STRUCTURAL, STATUS_UNKNOWN, STATUS_MEASURED_MISSING],
        size=shape, p=[0.7, 0.2, 0.1]).astype(np.int64)


def _mask_variables(out: PreparedData, dropped: set[str],
                    rng: np.random.Generator) -> None:
    for j, var in enumerate(out.spec.numeric_vars):
        if var in dropped:
            out.numeric[:, j] = np.nan
            out.numeric_status[:, j] = _masked_status(rng, out.n)
    for j, var in enumerate(out.spec.cat_vars):
        if var in dropped:
            out.cat_code[:, j] = -1
            out.cat_status[:, j] = _masked_status(rng, out.n)


def drop_groups(prepared: PreparedData, groups: set[str],
                rng: np.random.Generator) -> PreparedData:
    """Return a copy with every variable in ``groups`` (plus dependents) masked.

    Dependents are the GROUP_DEPENDENCIES closure, the provenance
    companions of every dropped group, and every feature transitively
    derived from a dropped variable.
    """
    out = prepared.copy_inputs()
    expanded = expand_dropped_groups(groups)
    dropped = {var for var, group in
               list(out.spec.numeric_group.items())
               + list(out.spec.cat_group.items()) if group in expanded}
    for group in expanded:
        dropped.update(GROUP_DEPENDENT_VARIABLES.get(group, []))
    _mask_variables(out, _close_over_dependents(dropped), rng)
    return out


def keep_only(prepared: PreparedData, numeric_keep: set[str],
              cat_keep: set[str], rng: np.random.Generator) -> PreparedData:
    """Return a copy keeping only the named variables.

    Dependency propagation still applies: a kept feature derived from a
    dropped source is dropped, as is a provenance companion whose trigger
    group is entirely dropped.
    """
    out = prepared.copy_inputs()
    keep = set(numeric_keep) | set(cat_keep)
    all_vars = set(out.spec.numeric_vars) | set(out.spec.cat_vars)
    dropped = _close_over_dependents(all_vars - keep)
    group_of = {**out.spec.numeric_group, **out.spec.cat_group}
    for group, companions in GROUP_DEPENDENT_VARIABLES.items():
        group_vars = {v for v in all_vars if group_of[v] == group}
        if group_vars and not group_vars & keep:
            dropped.update(companions)
    _mask_variables(out, _close_over_dependents(dropped), rng)
    return out


# --------------------------------------------------------------------------
# Row-wise (matrix) propagation shared by augment_panel / augment_rows.
# Variables are ordered numeric-then-categorical, matching PreparedData.
# --------------------------------------------------------------------------

_DEPENDENCY_MATRIX_CACHE: dict[tuple, np.ndarray] = {}


def _dependency_matrix(spec: FeatureSpec) -> np.ndarray:
    """D[f, s] is True iff feature f transitively depends on source s."""
    key = (tuple(spec.numeric_vars), tuple(spec.cat_vars))
    cached = _DEPENDENCY_MATRIX_CACHE.get(key)
    if cached is not None:
        return cached
    variables = list(spec.numeric_vars) + list(spec.cat_vars)
    index = {v: i for i, v in enumerate(variables)}
    matrix = np.zeros((len(variables), len(variables)), dtype=bool)
    for source, features in _DEPENDENTS.items():
        if source not in index:
            continue
        for feature in features:
            if feature in index:
                matrix[index[feature], index[source]] = True
    _DEPENDENCY_MATRIX_CACHE[key] = matrix
    return matrix


def _propagate_keep(keep: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Drop kept features whose source is dropped in the same row."""
    matrix = _dependency_matrix(spec)
    source_dropped = (~keep) @ matrix.T > 0
    return keep & ~source_dropped


def _per_variable_dropout(out: PreparedData, config: ModelConfig,
                          rng: np.random.Generator,
                          eligible_rows: np.ndarray) -> None:
    """Per-variable dropout with dependency propagation, in place.

    A dropout event on an observed variable also masks every feature
    derived from it in that row (value and status, even if the derivative
    was already missing, so its status pattern cannot reconstruct the
    original panel).
    """
    p = config.mask_variable_drop_prob
    if p <= 0:
        return
    n_num = len(out.spec.numeric_vars)
    observed = np.hstack([~np.isnan(out.numeric), out.cat_code >= 0])
    events = (rng.random(observed.shape) < p) & observed
    events[~eligible_rows] = False
    if not events.any():
        return
    matrix = _dependency_matrix(out.spec)
    drop = events | (events @ matrix.T > 0)
    num_drop, cat_drop = drop[:, :n_num], drop[:, n_num:]
    out.numeric[num_drop] = np.nan
    out.numeric_status[num_drop] = _masked_status(rng, int(num_drop.sum()))
    out.cat_code[cat_drop] = -1
    out.cat_status[cat_drop] = _masked_status(rng, int(cat_drop.sum()))


def augment_panel(prepared: PreparedData, config: ModelConfig,
                  rng: np.random.Generator) -> PreparedData:
    """One masked-panel copy of ``prepared`` under the template mixture."""
    templates = config.mask_template_probs
    names = list(templates)
    probs = np.array([templates[k] for k in names], dtype=float)
    probs = probs / probs.sum()
    template = names[rng.choice(len(names), p=probs)]
    all_groups = set(prepared.spec.groups)

    if template == "none":
        out = prepared.copy_inputs()
    elif template == "minimal":
        out = keep_only(prepared, MINIMAL_PANEL_NUMERIC, MINIMAL_PANEL_CAT, rng)
    elif template == "circumference":
        out = drop_groups(prepared, all_groups - _CIRCUMFERENCE_PANEL_GROUPS, rng)
    elif template == "core_only":
        out = drop_groups(prepared, all_groups - _CORE_PANEL_GROUPS, rng)
    elif template == "single_group":
        extra = [g for g in all_groups if g not in _CORE_PANEL_GROUPS
                 and g not in ("derived_shell", "derived_index", "breast")]
        keep = set(_CORE_PANEL_GROUPS)
        if extra:
            keep.add(extra[rng.integers(len(extra))])
        out = drop_groups(prepared, all_groups - keep, rng)
    else:  # independent group drops
        drop = {g for g in all_groups
                if rng.random() < GROUP_DROP_PROB.get(g, 0.3)}
        out = drop_groups(prepared, drop, rng)

    # Per-variable dropout inside kept groups (not for the minimal panel,
    # whose exact composition is a deployment case worth training verbatim).
    if template != "minimal":
        _per_variable_dropout(out, config, rng,
                              np.ones(out.n, dtype=bool))
    return out


def augment_rows(prepared: PreparedData, config: ModelConfig,
                 rng: np.random.Generator) -> PreparedData:
    """Row-wise masked panels: each row independently draws a template.

    Used by the NN (per batch) so one epoch sees many panel combinations.
    Group drops are closed under GROUP_DEPENDENCIES, provenance companions
    drop with their trigger group, kept features derived from a dropped
    source drop, and per-variable dropout propagates to derivatives.
    """
    out = prepared.copy_inputs()
    templates = config.mask_template_probs
    names = list(templates)
    probs = np.array([templates[k] for k in names], dtype=float)
    probs = probs / probs.sum()
    choice = rng.choice(len(names), size=out.n, p=probs)
    groups = prepared.spec.groups
    group_index = {g: i for i, g in enumerate(groups)}
    variables = list(prepared.spec.numeric_vars) + list(prepared.spec.cat_vars)
    var_index = {v: i for i, v in enumerate(variables)}
    var_group = [prepared.spec.numeric_group.get(v)
                 or prepared.spec.cat_group[v] for v in variables]

    # group_drop[row, group]: groups dropped for that row, before closure.
    group_drop = np.zeros((out.n, len(groups)), dtype=bool)
    minimal_rows = np.zeros(out.n, dtype=bool)
    for ti, template in enumerate(names):
        rows = choice == ti
        if not rows.any() or template == "none":
            continue
        if template == "minimal":
            minimal_rows |= rows
            keep_groups = {"population", "core", "circumference",
                           "method_site"}
            for g in groups:
                if g not in keep_groups:
                    group_drop[rows, group_index[g]] = True
        elif template in ("circumference", "core_only", "single_group"):
            keep_groups = (_CIRCUMFERENCE_PANEL_GROUPS
                           if template == "circumference"
                           else _CORE_PANEL_GROUPS)
            for g in groups:
                if g not in keep_groups:
                    group_drop[rows, group_index[g]] = True
            if template == "single_group":
                extra = [g for g in groups if g not in _CORE_PANEL_GROUPS
                         and g not in ("derived_shell", "derived_index",
                                       "breast")]
                if extra:
                    # One extra group per row: un-drop it. The dependency
                    # closure below re-drops anything derived from a group
                    # that stays dropped.
                    row_idx = np.flatnonzero(rows)
                    chosen = rng.choice(extra, size=len(row_idx))
                    for g in extra:
                        sel = row_idx[chosen == g]
                        group_drop[sel, group_index[g]] = False
        else:  # independent: per-row group drops
            row_idx = np.flatnonzero(rows)
            for g in groups:
                group_drop[row_idx, group_index[g]] = (
                    rng.random(len(row_idx)) < GROUP_DROP_PROB.get(g, 0.3))

    # Close group drops under GROUP_DEPENDENCIES (a dropped source group
    # drops its derived groups, transitively).
    changed = True
    while changed:
        changed = False
        for src, deps in GROUP_DEPENDENCIES.items():
            if src not in group_index:
                continue
            src_dropped = group_drop[:, group_index[src]]
            for dep in deps:
                if dep not in group_index:
                    continue
                newly = src_dropped & ~group_drop[:, group_index[dep]]
                if newly.any():
                    group_drop[newly, group_index[dep]] = True
                    changed = True

    # keep[row, var] boolean over numeric-then-categorical variables.
    keep = np.ones((out.n, len(variables)), dtype=bool)
    for j, g in enumerate(var_group):
        keep[:, j] = ~group_drop[:, group_index[g]]
    if minimal_rows.any():
        keep[minimal_rows] = False
        for var in MINIMAL_PANEL_NUMERIC | MINIMAL_PANEL_CAT:
            if var in var_index:
                keep[minimal_rows, var_index[var]] = True
    # Provenance companions drop with their trigger group.
    for group, companions in GROUP_DEPENDENT_VARIABLES.items():
        if group not in group_index:
            continue
        rows = group_drop[:, group_index[group]]
        for var in companions:
            if var in var_index:
                keep[rows, var_index[var]] = False
    # Kept features derived from a dropped source drop.
    keep = _propagate_keep(keep, prepared.spec)

    n_num = len(prepared.spec.numeric_vars)
    num_mask = ~keep[:, :n_num]
    cat_mask = ~keep[:, n_num:]
    # Dropped variables get a fresh masked status even if they were already
    # missing: otherwise the original state (e.g. bust not-applicable for
    # men, structural for women in a dataset without bust measurement)
    # leaks sex/dataset identity into panels where that variable is simply
    # not measured, and the model learns the leak instead of the panel.
    out.numeric[num_mask] = np.nan
    out.numeric_status[num_mask] = _masked_status(rng, int(num_mask.sum()))
    out.cat_code[cat_mask] = -1
    out.cat_status[cat_mask] = _masked_status(rng, int(cat_mask.sum()))

    # Per-variable dropout outside minimal rows, with propagation.
    _per_variable_dropout(out, config, rng, ~minimal_rows)
    return out
