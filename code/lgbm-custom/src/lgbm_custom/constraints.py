"""Monotonicity and interaction constraint builders for LightGBM.

LightGBM takes constraints positionally, aligned with the feature order:

* ``monotone_constraints``: one of ``-1 / 0 / +1`` per feature
  (decreasing / unconstrained / increasing in that feature).
* ``interaction_constraints``: a list of groups (lists of feature indices);
  features may interact along a branch only if they share a group. A feature
  in no group has no interaction partner.

Building those positional structures by hand is error-prone once the feature
list changes, so this module builds them from name-based specifications and
validates lengths, unknown names, duplicates, and conflicts before any
training code sees them. Which features *should* be monotone or forbidden
from interacting is a modelling decision for the caller (see
``research/model-decisions.md``: e.g. larger waist must not lower predicted
body fat; raw sex/weight/height combinations are to be restricted). This
module only encodes and checks a specification; it does not choose one.

Forbidden interactions
----------------------
LightGBM has no native "forbidden" form, only allowed groups. Two routes:

* ``allowed_groups`` + ``forbidden_pairs``/``forbidden_groups``: the
  forbidden specification is used as a consistency check -- if a forbidden
  pair co-occurs in an allowed group (or an allowed group contains a whole
  forbidden group), that is a conflict and raises.
* ``forbidden_pairs`` alone: encoded as pairwise allowed groups (every
  allowed pair becomes a 2-feature group, plus a singleton for a feature
  allowed to interact with nothing). A forbidden pair then shares no group,
  so it cannot interact under LightGBM's group semantics. This encoding is
  conservative for branches involving more than two features -- it may
  forbid some multi-feature branches whose pairs are individually allowed,
  depending on how the installed LightGBM version checks groups -- so
  prefer explicit ``allowed_groups`` when the intended interaction structure
  is known, and use the pairwise encoding when "everything except these
  pairs" is really the intent.
* ``forbidden_groups`` alone cannot be converted exactly (it forbids a
  combination, not its pairs). It raises unless
  ``expand_forbidden_groups_to_pairs=True``, which strengthens it to
  forbidding every pair inside each group.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ._validation import validate_feature_names

MONOTONE_ROLES: dict[str, int] = {
    "increasing": 1,
    "decreasing": -1,
    "none": 0,
    "unconstrained": 0,
}

_MONOTONE_METHODS = ("basic", "intermediate", "advanced")


@dataclass(frozen=True)
class FeatureRole:
    """One feature's role in a constraint specification.

    ``kind="categorical"`` features must be monotone-unconstrained;
    combining a categorical kind with a non-zero monotone direction is a
    conflict and raises in the builder.
    """

    name: str
    monotone: int | str = 0
    kind: str = "numeric"


def _parse_monotone(value, feature: str) -> int:
    if isinstance(value, str):
        key = value.strip().lower()
        if key in MONOTONE_ROLES:
            return MONOTONE_ROLES[key]
        raise ValueError(
            f"unknown monotone role {value!r} for feature {feature!r}; "
            f"expected one of {sorted(MONOTONE_ROLES)} or -1/0/+1"
        )
    if isinstance(value, bool) or value not in (-1, 0, 1):
        raise ValueError(
            f"monotone constraint for feature {feature!r} must be -1, 0 or +1, got {value!r}"
        )
    return int(value)


def _normalise_role_spec(spec) -> dict[str, FeatureRole]:
    """Accept a mapping or an iterable of FeatureRole; return name -> role."""
    roles: dict[str, FeatureRole] = {}

    def add(role: FeatureRole) -> None:
        if role.name in roles:
            existing = roles[role.name]
            if existing != role:
                raise ValueError(
                    f"conflicting role specifications for feature {role.name!r}: "
                    f"{existing!r} vs {role!r}"
                )
            raise ValueError(f"duplicate role specification for feature {role.name!r}")
        roles[role.name] = role

    if isinstance(spec, Mapping):
        for name, value in spec.items():
            if isinstance(value, FeatureRole):
                if value.name != name:
                    raise ValueError(
                        f"role spec key {name!r} does not match FeatureRole name {value.name!r}"
                    )
                add(value)
            elif isinstance(value, Mapping):
                unknown_keys = set(value) - {"monotone", "kind"}
                if unknown_keys:
                    raise ValueError(
                        f"unknown role spec keys for feature {name!r}: {sorted(unknown_keys)}"
                    )
                add(
                    FeatureRole(
                        name=name,
                        monotone=value.get("monotone", 0),
                        kind=value.get("kind", "numeric"),
                    )
                )
            else:
                add(FeatureRole(name=name, monotone=value))
    else:
        for entry in spec:
            if not isinstance(entry, FeatureRole):
                raise ValueError(
                    "role spec must be a mapping or an iterable of FeatureRole, "
                    f"got entry {entry!r}"
                )
            add(entry)
    return roles


def build_monotone_constraints(
    feature_names: Sequence[str],
    spec,
    *,
    strict: bool = False,
    default: int | str = 0,
) -> list[int]:
    """Build LightGBM ``monotone_constraints`` from a name-based role spec.

    ``spec`` is a mapping ``name -> -1/0/+1 | role string | {"monotone": ...,
    "kind": ...} | FeatureRole`` or an iterable of ``FeatureRole``. Features
    absent from the spec get ``default`` (0 unless overridden); with
    ``strict=True`` every feature must appear in the spec. Unknown feature
    names in the spec, duplicate/conflicting entries, and a non-zero
    monotone direction on a ``kind="categorical"`` feature all raise.
    """
    names = validate_feature_names(feature_names)
    roles = _normalise_role_spec(spec)
    unknown = sorted(set(roles) - set(names))
    if unknown:
        raise ValueError(f"role spec names features not in feature_names: {unknown}")
    if strict:
        missing = [name for name in names if name not in roles]
        if missing:
            raise ValueError(f"strict role spec is missing features: {missing}")
    default_value = _parse_monotone(default, "<default>")
    constraints: list[int] = []
    for name in names:
        role = roles.get(name)
        if role is None:
            constraints.append(default_value)
            continue
        value = _parse_monotone(role.monotone, name)
        if role.kind == "categorical" and value != 0:
            raise ValueError(
                f"feature {name!r} is categorical but has monotone constraint {value}; "
                "categorical features must be unconstrained (0)"
            )
        if role.kind not in ("numeric", "categorical"):
            raise ValueError(
                f"unknown kind {role.kind!r} for feature {name!r}; "
                "expected 'numeric' or 'categorical'"
            )
        constraints.append(value)
    return constraints


def validate_monotone_constraints(constraints, feature_names: Sequence[str]) -> list[int]:
    """Validate a positional monotone-constraint list against the feature list."""
    names = validate_feature_names(feature_names)
    values = list(constraints)
    if len(values) != len(names):
        raise ValueError(
            f"monotone_constraints has length {len(values)}, "
            f"expected {len(names)} (one per feature)"
        )
    return [_parse_monotone(value, name) for value, name in zip(values, names)]


def _resolve_group(group, index_of: dict[str, int], n_features: int, what: str) -> list[int]:
    """Resolve one group of names/indices to sorted unique feature indices."""
    if isinstance(group, str):
        raise ValueError(f"{what} group must be an iterable of feature names, not a string")
    indices: list[int] = []
    for entry in group:
        if isinstance(entry, str):
            if entry not in index_of:
                raise ValueError(f"{what} group names unknown feature {entry!r}")
            idx = index_of[entry]
        elif isinstance(entry, bool) or not isinstance(entry, int):
            raise ValueError(
                f"{what} group entries must be feature names or integer indices, got {entry!r}"
            )
        else:
            idx = entry
            if not 0 <= idx < n_features:
                raise ValueError(
                    f"{what} group index {idx} out of range for {n_features} features"
                )
        if idx in indices:
            raise ValueError(f"{what} group contains feature index {idx} twice")
        indices.append(idx)
    if not indices:
        raise ValueError(f"{what} group must be non-empty")
    return sorted(indices)


def build_interaction_constraints(
    feature_names: Sequence[str],
    *,
    allowed_groups: Iterable[Iterable[str | int]] | None = None,
    forbidden_pairs: Iterable[Iterable[str | int]] | None = None,
    forbidden_groups: Iterable[Iterable[str | int]] | None = None,
    expand_forbidden_groups_to_pairs: bool = False,
    add_singletons_for_unlisted: bool = False,
) -> list[list[int]]:
    """Build LightGBM ``interaction_constraints`` (groups of feature indices).

    See the module docstring for the allowed/forbidden semantics. Groups may
    mix feature names and integer indices. Duplicate allowed groups are
    de-duplicated; overlapping groups are fine. With
    ``add_singletons_for_unlisted=True``, features appearing in no group get
    an explicit singleton group (same interaction meaning -- no partner --
    but visible in the parameter dump).
    """
    names = validate_feature_names(feature_names)
    index_of = {name: i for i, name in enumerate(names)}
    n_features = len(names)

    forbidden_pair_set: set[frozenset[int]] = set()
    if forbidden_pairs is not None:
        for pair in forbidden_pairs:
            if isinstance(pair, str):
                raise ValueError(
                    f"forbidden pair must contain exactly 2 distinct features, got {pair!r}"
                )
            pair_entries = list(pair)
            if len(pair_entries) != 2 or pair_entries[0] == pair_entries[1]:
                raise ValueError(
                    f"forbidden pair must contain exactly 2 distinct features, got {pair!r}"
                )
            resolved = _resolve_group(pair_entries, index_of, n_features, "forbidden pair")
            forbidden_pair_set.add(frozenset(resolved))

    forbidden_group_list: list[list[int]] = []
    if forbidden_groups is not None:
        for group in forbidden_groups:
            resolved = _resolve_group(group, index_of, n_features, "forbidden")
            if len(resolved) < 2:
                raise ValueError(f"forbidden group must contain at least 2 features, got {group!r}")
            forbidden_group_list.append(resolved)

    if allowed_groups is None:
        if forbidden_group_list and not expand_forbidden_groups_to_pairs:
            raise ValueError(
                "forbidden_groups alone cannot be converted to LightGBM allowed groups "
                "exactly; provide allowed_groups, use forbidden_pairs, or pass "
                "expand_forbidden_groups_to_pairs=True to forbid every pair inside "
                "each forbidden group (a stronger constraint)"
            )
        if not forbidden_pair_set and not forbidden_group_list:
            raise ValueError(
                "provide allowed_groups, forbidden_pairs, or forbidden_groups; "
                "with none of them there is no interaction constraint to build"
            )
        # Pairwise encoding: every non-forbidden pair is an allowed group.
        expanded = set(forbidden_pair_set)
        for group in forbidden_group_list:
            for i in group:
                for j in group:
                    if i < j:
                        expanded.add(frozenset((i, j)))
        groups: list[list[int]] = []
        has_partner = [False] * n_features
        for i in range(n_features):
            for j in range(i + 1, n_features):
                if frozenset((i, j)) not in expanded:
                    groups.append([i, j])
                    has_partner[i] = has_partner[j] = True
        for i in range(n_features):
            if not has_partner[i]:
                groups.append([i])
        return groups

    groups = []
    seen_groups: set[tuple[int, ...]] = set()
    for group in allowed_groups:
        resolved = _resolve_group(group, index_of, n_features, "allowed")
        key = tuple(resolved)
        if key not in seen_groups:
            seen_groups.add(key)
            groups.append(resolved)
    if not groups:
        raise ValueError("allowed_groups must contain at least one group")

    # Conflict checks: forbidden specification vs allowed groups.
    for group in groups:
        group_set = set(group)
        for pair in forbidden_pair_set:
            if pair <= group_set:
                pair_names = sorted(names[i] for i in pair)
                raise ValueError(
                    f"conflict: forbidden pair {pair_names} co-occurs in allowed group "
                    f"{[names[i] for i in group]}"
                )
        for forbidden in forbidden_group_list:
            if set(forbidden) <= group_set:
                raise ValueError(
                    f"conflict: allowed group {[names[i] for i in group]} contains the "
                    f"whole forbidden group {[names[i] for i in forbidden]}"
                )

    if add_singletons_for_unlisted:
        listed = {idx for group in groups for idx in group}
        for i in range(n_features):
            if i not in listed:
                groups.append([i])
    return groups


def validate_interaction_constraints(constraints, feature_names: Sequence[str]) -> list[list[int]]:
    """Validate positional interaction groups against the feature list."""
    names = validate_feature_names(feature_names)
    index_of = {name: i for i, name in enumerate(names)}
    groups = [
        _resolve_group(group, index_of, len(names), "interaction")
        for group in constraints
    ]
    if not groups:
        raise ValueError("interaction_constraints must contain at least one group")
    return groups


def build_constraint_params(
    feature_names: Sequence[str],
    *,
    monotone_spec=None,
    monotone_method: str = "advanced",
    strict_monotone: bool = False,
    allowed_groups=None,
    forbidden_pairs=None,
    forbidden_groups=None,
    expand_forbidden_groups_to_pairs: bool = False,
    add_singletons_for_unlisted: bool = False,
) -> dict:
    """Assemble a LightGBM parameter dict fragment from name-based specs.

    Only the constraints actually specified are included, so the result can
    be merged into a training parameter dict without silently enabling a
    constraint the caller did not ask for.
    """
    names = validate_feature_names(feature_names)
    if monotone_method not in _MONOTONE_METHODS:
        raise ValueError(
            f"monotone_method must be one of {_MONOTONE_METHODS}, got {monotone_method!r}"
        )
    params: dict = {}
    if monotone_spec is not None:
        params["monotone_constraints"] = build_monotone_constraints(
            names, monotone_spec, strict=strict_monotone
        )
        params["monotone_constraints_method"] = monotone_method
    if allowed_groups is not None or forbidden_pairs is not None or forbidden_groups is not None:
        params["interaction_constraints"] = build_interaction_constraints(
            names,
            allowed_groups=allowed_groups,
            forbidden_pairs=forbidden_pairs,
            forbidden_groups=forbidden_groups,
            expand_forbidden_groups_to_pairs=expand_forbidden_groups_to_pairs,
            add_singletons_for_unlisted=add_singletons_for_unlisted,
        )
    return params


def validate_constraint_params(params: Mapping, feature_names: Sequence[str]) -> dict:
    """Validate a parameter dict's constraint entries; return a normalised copy.

    Unknown keys pass through untouched (this validates constraints, not the
    whole LightGBM parameter space); constraint keys are length/range/value
    checked against ``feature_names``.
    """
    names = validate_feature_names(feature_names)
    normalised = dict(params)
    if "monotone_constraints" in normalised:
        normalised["monotone_constraints"] = validate_monotone_constraints(
            normalised["monotone_constraints"], names
        )
    if "monotone_constraints_method" in normalised:
        method = normalised["monotone_constraints_method"]
        if method not in _MONOTONE_METHODS:
            raise ValueError(
                f"monotone_constraints_method must be one of {_MONOTONE_METHODS}, got {method!r}"
            )
    if "interaction_constraints" in normalised:
        normalised["interaction_constraints"] = validate_interaction_constraints(
            normalised["interaction_constraints"], names
        )
    return normalised
