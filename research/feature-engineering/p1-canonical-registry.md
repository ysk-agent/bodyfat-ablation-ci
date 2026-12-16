# P1 Canonical Feature Registry

Date: 2026-12-16. Unit P1, amended 2026-12-16 by unit P1b (sex-normalized
variants as first-class candidates; see the amendment section below). Local
files only; no model training; no external access. Measurements and naming
resolution only: inclusion in this registry is not adoption of a feature,
and no feature-selection conclusion is drawn.

Companion file: [`p1-canonical-registry.csv`](p1-canonical-registry.csv), one
row per distinct named concept after alias merging, with columns
`canonical_name, registry_status, aliases, family, formula, source_variables,
required_source_variables, conditional_source_variables, unit, missing_rule,
panel_computability, panel_nhanes_early_1999_2006, panel_nhanes_late_2011_2018,
panel_knhanes_2008_2011, panel_knhanes_2024, panel_waist_height,
coverage_n_labelled, coverage_source, duplicate_of,
exact_linear_duplicate_of, canonical_choice_rationale, notes`.
Aliases are semicolon-separated `unit:name` entries (N2/N3/N4/N5/N6/N9, plus
`feature-candidates` for the post-N1-N10 sex-normalized hip ratio and `P8b`
for the 54 sex-normalized variant rows added by the P1b amendment).

## Inputs unified

| Unit | Names in unit | Distinct names mapped into the registry |
|---|---:|---:|
| N3 definition book | 179 | 179 |
| N4 implementation registry | 163 | 163 |
| N2 panel computability | 167 | 167 |
| N5 dependency graph, candidate enumeration | 157 | 157 (151 candidate rows + 6 existing overlaps; a further 26 existing derived-shell/derived-index graph rows are also mapped as intermediates/legacy rows, 183 N5 alias names in total) |
| N6 distribution/redundancy | 156 | 156 |
| N9 KNHANES computability | 104 | 104 (134 alias entries: 3 grouped pairwise-difference rows and 1 grouped shell-fraction row map to multiple canonical rows; Navy men/women are sex branches of one canonical row) |

Every name in those six lists appears as an alias on exactly one registry row,
except the N9 grouped rows noted above. N5 breast-inventory, provenance-
categorical, and BIA rows are outside the candidate scope and are not in this
registry. `z_log_waist_hip_ratio` from `feature-candidates.md` was added as one
canonical shape-ratio row in the original P1 registry; the P1b amendment
reclassifies it as the `duplicate_merged` legacy alias of the spec variant
`z_sex_log_waist_hip_ratio` (see amendment section), so the sex-normalized
waist-hip concept is counted once, among the 54 variant rows.

## Counts

Registry rows in total: **301** (247 pre-amendment rows + 54 sex-normalized
variant rows appended by the P1b amendment). Canonical features: **262**,
of which 194 are base candidate features (`registry_status=canonical`),
54 are sex-normalized variant candidates
(`canonical_sex_normalized`, one per eligible base; see amendment section),
and 14 are canonical intermediates
(`canonical_intermediate`: pinch shell areas and core circumferences that
other features are built from). The canonical total is the pre-amendment 209
minus 1 (the legacy alias `z_log_waist_hip_ratio` moved out of `canonical`)
plus 54 variant rows, a net gain of 53 distinct concepts; the 54 spec bases
map to exactly 54 registry variant rows, with no double-counting of the
waist-hip variant. The remaining rows are audit rows excluded
from the canonical count:

| registry_status | Rows | Meaning |
|---|---:|---|
| canonical | 194 | Base candidate feature with a fixed canonical definition. |
| canonical_sex_normalized | 54 | Sex-normalized variant candidate (`z_sex_<base>` / `z_sex_log_<base>`), fold-dependent; first-class candidate, separate ablation condition from its raw base. |
| canonical_intermediate | 14 | Fixed-definition intermediate (shell area / core circumference). |
| legacy_existing | 8 | Existing pooled column whose definition differs from the canonical fixed definition (available-site sums, mixed pinch/ultrasound core ratios); kept under an explicit legacy name. |
| duplicate_merged | 8 | Exact duplicate or exact linear duplicate of a canonical row; name retained for audit, excluded from the canonical count. Includes the legacy alias `z_log_waist_hip_ratio`. |
| unresolved | 16 | No canonical definition can be fixed from the sources read (see Unresolved ambiguities). |
| rejected | 7 | Unit-mismatched construction, not a candidate feature. |

Canonical features per family (base candidate + sex-normalized variant +
intermediate). Convention: a variant row carries its base feature's family;
`registry_status=canonical_sex_normalized` is the normalized-form marker, so
family totals remain comparable with the pre-amendment table:

| Family | Canonical candidate | Canonical sex-normalized | Canonical intermediate | Canonical total | Legacy | Duplicate merged | Unresolved | Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_ratio | 49 | 22 | 0 | 71 | 0 | 1 | 0 | 0 |
| geometric_volume | 53 | 2 | 7 | 62 | 4 | 5 | 13 | 0 |
| density_proxy | 8 | 4 | 0 | 12 | 0 | 1 | 0 | 0 |
| skinfold_transform | 46 | 10 | 7 | 63 | 3 | 0 | 3 | 0 |
| classical_formula | 31 | 16 | 0 | 47 | 0 | 1 | 0 | 7 |
| age_transform | 7 | 0 | 0 | 7 | 1 | 0 | 0 | 0 |
| **Total** | **194** | **54** | **14** | **262** | **8** | **8** | **16** | **7** |

The pre-amendment canonical total (209) already exceeded the N3 count of 179
because differently defined
constructions that shared one name across units are registered as separate
explicit variants rather than merged silently: fixed-site vs available-site
skinfold sums, subscapular vs abdominal waist shell, measured-length vs
height-proportion segment regimes, waist-hip frustum vs waist-cylinder trunk,
bilateral vs one-sided segment totals and their density denominators,
trunk5/limb4 vs trunk3/limb4 skinfold ratios, and the two
skinfold-to-circumference mappings for subscapular and abdominal sites.

Panel computability of the canonical features (yes counts; panel variable
sets are the N2 cycle-intersection panels for NHANES early/late and
waist+height, and the N9 variable presence for KNHANES 2008-2011 / 2024,
where 2024 adds arm circumference `HE_armcir`). Variant rows inherit panel
computability from their base feature, so a variant `yes` means the base is
computable in that panel; computing the variant additionally requires
`sex_recorded` (and `age_years` under a sex x age-band reference) and
training-fold reference statistics:

| Panel | Canonical computable (yes) | Of canonical total | Of which sex-normalized variants (yes, inherited) |
|---|---:|---:|---:|
| NHANES early 1999-2006 | 123 | 262 | 43 |
| NHANES late 2011-2018 | 39 | 262 | 12 |
| KNHANES 2008-2011 | 28 | 262 | 9 |
| KNHANES 2024 | 39 | 262 | 12 |
| Waist+height (waist, height, age, sex) | 15 | 262 | 4 |

Pre-amendment values on the 209 canonical features were 80 / 27 / 19 / 27 / 11
in the same panel order; the legacy alias moved out of `canonical` was `no`
in every panel, so the increase is exactly the inherited variant counts.

For reference, the unit-level counts on their own enumerations were: N2
computable 79 (early), 29 (late), 21 (KNHANES-assumed), 12 (waist+height) of
167; N9 computable 19 (2008-2011) and 27 (2024) of 104. Registry panel values
are derived from each canonical row's required source variables against the
panel sets, so they differ from the unit counts where a canonical definition
differs from that unit's reading (for example the waist-hip frustum trunk
segment is not computable from the early panel, which has no hip
circumference, whereas the N2/N6 waist-cylinder trunk segment is).
Sex-conditional requirements are in `conditional_source_variables`: Navy
features require hip circumference for female rows only, and Tahara features
are male-only; no canonical row is panel-computable only conditionally,
because every panel that lacks hip also lacks neck circumference.

Coverage on labelled adult rows (denominator 26,342) is recorded for
260 of 262 canonical features; the two canonical features
without a measured or derivable count are
`weight_over_trunk_segment_volume_g_cm3` and its sex-normalized variant
`z_sex_log_weight_over_trunk_segment_volume_g_cm3` (blank inherited, not
n=0). 89 canonical features have coverage n=0, none of them a sex-normalized
variant (eligibility required coverage other than n=0, blank excepted).
Variant coverage is inherited from the base feature: it is the base-feature
count before any fold split, and the variant additionally requires
`sex_recorded` female/male and training-fold reference statistics, so the
usable variant count in any fold is at most the recorded number.
`coverage_source` states whether each count is an N6 measured n, a
same-inputs count, a height-proportion-regime n, a derived zero, or an
inherited base-feature count; counts
are not all measured on the identical definition, and the source column
must be read with the number.

## Amendment 2026-12-16 (P1b): sex-normalized variants

This amendment registers the sex-normalized variants of
`feature-candidates.md` ("Sex-normalized features generally") as first-class
candidates, ingesting the P8b specification
`code/processed-features/src/bodyfat_processed_features/sex_normalized_variants.csv`
mechanically. It changes only the two registry files; no model was trained
and no external access was used. Inclusion is not adoption: raw base and
sex-normalized variant remain separate ablation conditions (raw /
normalized / both), and the processed condition uses normalized variants
without the raw sex dummy, per `feature-candidates.md`.

Variant rows (54, appended after the 247 pre-amendment rows in spec order):

- `canonical_name` is the spec `variant_name`: `z_sex_<base>` on raw scale
  (25 rows) or `z_sex_log_<base>` on log scale (29 rows).
  `registry_status=canonical_sex_normalized`. Family convention: the variant
  row carries the base feature's family; the status is the normalized-form
  marker. By family: `shape_ratio` 22, `skinfold_transform` 10 (including
  4 shell-fraction / shell-to-core rows), `geometric_volume` 2 (shell-core
  pinch circumference/height ratios only), `density_proxy` 4,
  `classical_formula` 16, `age_transform` 0.
- Formula: raw scale `(<base> - mean_ref(<base>)) / sd_ref(<base>)`; log scale
  `(ln(<base>) - mean_ref(ln(<base>))) / sd_ref(ln(<base>))`, where the
  reference group is `sex_recorded`, optionally sex x age band.
  `source_variables` and `required_source_variables` are
  `<base>;sex_recorded`; `conditional_source_variables` records `age_years`
  for the banded reference only. Unit is `z-score (unitless)`. The age-band
  form is not a separate row until specified, as with the original hip row.
- Missing rule: missing if the base feature is missing (or non-positive on
  log scale), or `sex_recorded` is not female/male under the per-sex
  reference; also undefined until usable training-fold reference mean/sd are
  estimated. Never imputed. Sparse-cell / unknown-sex fallback (pooled
  reference vs missing) is an implementation/harness decision recorded in
  the P8/P8b package notes, not fixed by this registry definition.
- Panel computability and labelled coverage are inherited verbatim from the
  base row (see Counts for the resulting panel and coverage totals).
- Every variant row carries `fold_dependent=true` in its notes: reference
  statistics are estimated on the training fold only, applied to
  validation/test, never estimated on the full pooled data (leakage), and
  never stored in the feature parquet. Variants are computed at transform
  time.

Eligibility (P8b, applied to the pre-amendment registry): base
`registry_status` must be `canonical`; family must be `shape_ratio`,
`skinfold_transform`, `density_proxy`, or `classical_formula`, with the shell
fractions (registered under `skinfold_transform`) and the two shell-core
pinch ratios (`geometric_volume`) included explicitly; labelled coverage
must not be n=0, with the single blank-coverage inclusion
`weight_over_trunk_segment_volume_g_cm3`. Scale rule: ratio-like, strictly
positive, right-skewed quantities (circumference ratios, skinfold sums and
ratios, shell-to-core ratio whose log is the shell-fraction logit, density
proxies) use log scale; signed differences over height, bounded shell
fractions in [0, 1], already-log bases, and classical estimates on their
calibrated percent/density scale use raw scale. A `log_` canonical with a
non-log counterpart is the scale of the variant, not a separate base;
single-site log skinfolds have no non-log counterpart and are bases on raw
scale (their variant names still read `z_sex_log_...`, avoiding a double
log). Classical bases already condition on sex inside their formulas
(16 of 54, `base_uses_sex` in the spec); their variants remove the remaining
within-sex level/scale difference and are a separate ablation arm from the
raw estimates.

Exclusions, with the P8b accounting: all 52 pre-amendment non-canonical rows
(14 intermediates are inputs, not candidates; legacy / unresolved /
duplicate-merged / rejected rows are not canonical candidates);
`age_transform` (7; age is the optional banding variable, not a sex-shifted
measurement); the remaining `geometric_volume` features (51; absolute
cm2/cm3 areas and volumes carry body size itself, and their dimensionless
counterparts are the shape ratios and shell fractions already included);
log-form duplicates of an included base (19); n=0 coverage in the eligible
families (`shape_ratio` 10, `skinfold_transform` 34, `density_proxy` 2,
`classical_formula` 15); BMI and ponderal forms (2; excluded from the
processed condition, and sex-normalizing one does not cure that); and the
already sex-normalized hip row, reconciled next.

Naming reconciliation (no double-count): the spec base `waist_hip_ratio`
yields variant `z_sex_log_waist_hip_ratio`, numerically identical to the
pre-existing canonical row `z_log_waist_hip_ratio` per P8b. The spec name is
now the canonical variant row (one of the 54); `z_log_waist_hip_ratio` is
retained as a `duplicate_merged` legacy-alias audit row with
`duplicate_of` / `exact_linear_duplicate_of` =
`z_sex_log_waist_hip_ratio`, excluded from canonical and variant counts.
Totals therefore read: 54 spec bases = 54 registry variant rows
(`canonical_sex_normalized`); registry rows 247 + 54 = 301; canonical
features 209 - 1 + 54 = 262.

Relation to `features_v1.parquet`: the parquet was built from the
pre-amendment registry, identified in `data/pooled/features_v1.metadata.json`
by sha256 `6a9ba1341218f953636e653e28a52a5bb14f00f5397f78717ce9cf925221a03d`
(196,879 bytes, 247 rows). The variants are fold-dependent and are correctly
absent from the parquet, as the metadata already records for
`z_log_waist_hip_ratio` (`not_built_fold_dependent`) and for P8 z-standardized
features generally; no rebuild is needed, or permitted, for the variants,
since baking training-fold statistics into the feature file would leak.
The base features the variants transform are already in the parquet where
built. The amended registry CSV hash is
`d810d16c567b30768029c6f868b38af9e5932748d69bd41b7c101ff5a71b4a6c`
(306,659 bytes, 301 rows); it intentionally no longer matches the hash in
the parquet metadata, which remains the record of the registry version the
parquet was built from.

## Canonical naming and definition rules

1. N3 names are retained where the N3 definition is the canonical one,
   including existing contract names (`waist_height_ratio`,
   `relative_fat_mass_pct`, `bmi_kg_m2`, ...). `hip_buttock` is spelled out;
   `hip_*` forms are aliases. Classical differences are
   `diff_<a>_minus_<b>_pct`.
2. A name that denoted two different definitions is split, and neither
   definition keeps the ambiguous bare name as canonical:
   `skinfold_sum_all9_mm` (fixed 9 sites) vs `skinfold_sum_available_mm`
   (legacy pooled, site set varies) vs `skinfold_sum_triceps_subscapular_mm`
   (strict 2 sites), and likewise their logs and age interactions;
   `shell_total_area_all5_cm2` vs `shell_total_area_available_cm2`.
   This resolves the naming part of the `skinfold_sum_mm` prerequisite in
   `feature-candidates.md`; which sum is used in any model remains a
   measurement/decision item, not settled here.
3. Skinfold-to-circumference ratios name their denominator:
   `skinfold_<site>_over_<circ>_circ_ratio`. Both mappings that appear in
   the units are registered for subscapular (chest, waist) and abdominal
   (abdomen, waist).
4. Shell quantities are canonical in pinch form (alpha=1) with the pinch
   site fixed in the formula. The waist shell pinch site is subscapular in
   the canonical form, because that form reproduces the existing pooled
   `shell_fraction_waist` exactly on the labelled overlap (N6 r=1,
   n=11,974); the abdominal-pinch waist shell (N3 trunk shell volume, N4
   waist shell) is registered as explicit `*_abdominal*` variants.
   Existing pooled shell columns that may be ultrasound-fed are legacy
   mixed-input forms, not the canonical pinch definition.
5. Segment volumes are canonical in the measured-length-else-
   height-proportion regime (N3/existing). Height-proportion-only forms
   carry the `_height_proportion` suffix; where that form is an exact
   multiple of a site volume proxy it is a merged duplicate row (below).
   Trunk segment forms are distinguished as waist-hip frustum vs
   waist cylinder, and totals as bilateral vs one-sided 4-segment.
6. Volume proxies include the `1/(4*pi)` circular-area factor, so the unit
   is a true cm3 cylinder volume (N3/N6). Literal `C^2*height` aliases
   (N4/N5/N9) equal `4*pi` times the canonical value.
7. Missing rule (all canonical rows unless the row states otherwise):
   missing if any required source variable is missing (status != 0;
   source-imputed status 9 never counts as measured) or non-positive where
   division/log/physical quantity requires it; never imputed; partial
   skinfold site sets never sum in fixed-site features. Sex-specific
   classical formulas are missing unless `sex_recorded` is female/male;
   Tahara is male-only. Logarithms are natural except the Navy log10.
   Classical outputs are raw and unclipped; geometrically impossible
   inputs yield missing, not an exception.
8. Sex-normalized variants (P1b amendment) are named `z_sex_<base>` (raw
   scale) or `z_sex_log_<base>` (log scale; the two already-log single-site
   skinfold bases keep the `z_sex_log_...` name on raw scale) after their
   canonical base, carry the base feature's family, and are marked
   `registry_status=canonical_sex_normalized` with `fold_dependent=true` in
   their notes. Raw and normalized forms are separate ablation conditions;
   neither replaces the other in the registry.

## Duplicate resolution

Duplicates merged: **8 audit rows** (`duplicate_merged`: the original 7 below
plus the P1b legacy alias `z_log_waist_hip_ratio`, exact identity duplicate
of `z_sex_log_waist_hip_ratio`), plus exact-linear
alias forms merged without a separate row (literal volume proxies, cm-based
density forms, N4 mean-form trunk/limb ratio). The 12 exact linear pairs
flagged in N6 (|r| > 0.999999) resolve as follows:

| N6 exact pair | Resolution |
|---|---|
| candidate `waist_height_ratio` vs existing `waist_height_ratio` (n=25,797) | One canonical row; candidate and existing are the same feature. |
| candidate `waist_hip_ratio` vs existing `waist_hip_ratio` (n=2,427) | One canonical row. |
| `rfm_pct` vs existing `relative_fat_mass_pct` (n=25,797) | Canonical `relative_fat_mass_pct`; `rfm_pct`/`rfm` are aliases. |
| `upper_arm_fat_area_cand_cm2` vs existing `shell_area_upper_arm_cm2` (n=13,382) | Canonical intermediate `shell_area_upper_arm_cm2`; `upper_arm_fat_area_cm2` is a merged duplicate row. |
| `shell_fraction_ext_upper_arm` vs existing `shell_fraction_upper_arm` (n=13,382) | One canonical pinch row `shell_fraction_upper_arm`. |
| `shell_fraction_ext_waist` vs existing `shell_fraction_waist` (n=11,974) | One canonical pinch row `shell_fraction_waist` with subscapular pinch; this exact match is the evidence fixing the waist pinch site. |
| `skinfold_sum_triceps_subscapular_mm` vs existing `skinfold_sum_mm` (overlap n=11,695) | Not a global duplicate: the existing column sums available sites (n=13,704) and equals a single site where only one is observed. Registered as three distinct rows: 2-site, all-9, and legacy available-site sums. |
| `weight_over_waist_volume_proxy_g_cm3` vs `weight_over_waist2_height_kg_m3` (n=25,787) | Canonical `weight_waist_height_density_kg_m3`; `weight_waist_volume_density_g_cm3` is a merged duplicate row, equal to (pi/250) times the canonical value. |
| Segment volume vs site volume proxy, 4 pairs (upper arm, thigh, calf, trunk-waist-cylinder) | Height-proportion segment volumes are exact multiples (p = 0.19 / 0.245 / 0.246 / 0.30) of the site volume proxies: merged duplicate rows. The canonical segment features are the measured-length-else-height-proportion forms, which are not exact multiples when a measured length is present. |

Other exact linear relations resolved by alias merging: literal
`C^2*height` volume proxies = `4*pi` x canonical volume proxies;
`weight_over_waist_circ2_kg_cm2` = `weight_waist_index_kg_m2`/10000;
`weight_over_waist_circ2_height_kg_cm3` =
`weight_waist_height_density_kg_m3`/1000000; N4 mean-form
`trunk_limb_skinfold_ratio` = 0.8 x `trunk5_limb4_skinfold_sum_ratio`.
Exact monotone (Spearman = 1) relations such as log-vs-raw ratios and
area-proxy-vs-circumference are not duplicates and both forms remain
canonical rows, as enumerated in every unit.

Rejected rows: the 7 N2 pairwise differences against upper-arm fat area
(`diff_*_minus_upper_arm_fat_area`) subtract cm2 from percent and are
registered as `rejected`, consistent with N3/N4/N5/N6 excluding upper-arm
fat area from pairwise differences.

## Unresolved ambiguities

Rows with `registry_status=unresolved` (16) plus definition questions that
affect canonical rows. None of these is resolved by this registry:

1. **Forearm shell thickness source.** No forearm skinfold or ultrasound variable exists in the contract, yet existing `shell_area_forearm_cm2`, `shell_core_circ_forearm_cm`, `shell_fraction_forearm` columns exist. Six rows are unresolved (`shell_area_forearm_cm2`, `shell_core_circ_forearm_cm`, `shell_fraction_forearm`, `shell_to_core_area_ratio_forearm`, `shell_core_circ_forearm_height_ratio`, `segment_shell_volume_forearm_cm3`); their panel computability is `unknown`. This also blocks `shell_total_area_all5_cm2` as a computable feature (coverage n=0 in any case).
2. **N9 enumeration-only segment/shell/core forms** for hip, neck, and chest (9 rows) and the all-7-circumference segment sum (1 row): segment proportions and skinfold pairings are unspecified, so no canonical definition exists. Panel values are `no` because those circumferences are absent from every panel.
3. **Waist/trunk shell pinch site.** Canonical waist shell uses subscapular pinch (exact pooled match); N3 trunk shell volume and N4 waist shell use abdominal pinch; suprailiac and abdominal ultrasound are also named in the schema (N5 U1). Whether the abdominal variants or the subscapular form is the intended trunk shell feature is undecided; both are registered.
4. **Pinch vs ultrasound shell inputs in existing pooled columns.** Canonical shell rows are pinch-only. Existing `shell_*` columns record their input family per row (`shell_input_family_<site>`); whether to split legacy features by input family is undecided (N3 unconfirmed 4).
5. **Segment-length proportions** (0.19 / 0.16 / 0.245 / 0.246 / 0.30) are schema placeholders, not pooled estimates; they enter every height-proportion segment/shell volume, total, density, and `shell_mass_est_kg`. ANSUR calibration is listed in `feature-candidates.md` and not done here.
6. **Existing segment/shell volume construction.** Whether pooled `segment_volume_*` / `segment_shell_volume_*` columns were built with the canonical cylinder/frustum forms, measured-or-height lengths, and trunk endpoints (waist-hip vs waist-chest) must be verified before reusing those columns under the canonical names (N3 unconfirmed 2, N5 U3). The N3 trunk shell volume source list includes hip circumference although its stated formula does not use it.
7. **Which skinfold sum / shell total / trunk-limb ratio / density denominator** is used in any model. The registry separates all-9, 2-site, and available-site sums; all-5 and available-site shell totals; trunk5/limb4 and trunk3/limb4 ratios; and bilateral, height-proportion, and one-sided density denominators. Choosing among them is a measurement/decision item.
8. **Skinfold-to-circumference correspondence** for trunk sites is an approximation in every unit; both registered mappings (subscapular to chest/waist, abdominal to abdomen/waist) remain candidates.
9. **Compression factor alpha=1** in all pinch shell formulas and **shell fat density 0.90 g/cm3** in `shell_mass_est_kg` are assumptions; fitted values would be different, versioned features.
10. **Classical-formula site mismatch and missing branches.** Navy/Lean/RFM waist sites differ from pooled `waist_circ_cm` site variants and from the KNHANES rib-iliac midpoint site; no site conversion is defined. Tahara women's equation is unverified and not registered; Deurenberg child equation is out of scope. KNHANES waist tape changed in 2019 and arm circumference (`HE_armcir`, 2024) site/side protocol is unstated, so KNHANES computability does not establish measurement equivalence.
11. **Sex-normalized standardization reference**: per-sex vs per-sex-and-age-band training-fold statistics are both stated in `feature-candidates.md`; the 54 variant rows record the per-sex form with the age-band option noted (`age_years` conditional), and no banded form is a separate row. Sparse-cell / unknown-sex fallback (pooled reference vs missing), minimum cell count, and whether reference statistics are estimated per dataset/era panel rather than per training fold pooled across eras are harness decisions, not settled here. Variant coverage is the inherited base-feature count, before any fold split (waist-hip variant n=2,427).
12. **Coverage counts of mixed provenance.** Some `coverage_n_labelled` values are height-proportion-regime counts, derived zeros, or (for variant rows) inherited base-feature counts rather than counts measured on the canonical definition; `coverage_source` identifies each case. `weight_over_trunk_segment_volume_g_cm3` and its variant `z_sex_log_weight_over_trunk_segment_volume_g_cm3` have no measured count.

## Verification performed

- Alias audit: every N2 (167), N3 (179), N4 (163), N5 candidate (157),
  N6 (156), and N9 (104) name maps to a registry row; unmapped names: 0.
- No canonical formula uses a label or calibration field; source variables
  are contract variable names, registered intermediates, or (variant rows)
  a registered canonical base feature plus `sex_recorded`.
- Counts in this document are computed from the CSV rows.
- P1b amendment verification (2026-12-16): the amended CSV parses as
  301 rows with no duplicate `canonical_name`; status counts
  194 / 54 / 14 / 8 / 8 / 16 / 7 (canonical / canonical_sex_normalized /
  canonical_intermediate / legacy_existing / duplicate_merged / unresolved /
  rejected) sum to 301; the 54 variant names match the P8b spec
  `variant_name` set exactly (29 log, 25 raw), each variant's family, panel
  computability, and coverage equal its base row's, and every variant row
  carries `fold_dependent=true`. The pre-amendment CSV hash matched
  `features_v1.metadata.json` before editing; the amended CSV sha256 is
  recorded in the amendment section.
- The original P1 unit modified no existing file (the two P1 files were
  new); the P1b amendment modified only those two registry files. No model
  was trained and no external access was used.
