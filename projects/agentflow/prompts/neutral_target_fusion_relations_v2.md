## Local target assessments

Apply these steps in order to each distinct focal target. Use the supplied source-bound assessments. Upstream explanations inform interpretation without requiring exact quotations.

1. **Check evaluability first.** `not_observed`, an `unassessable` selection or missing required landmarks means zero adjustment from that observation, even when option polarity is present. This takes precedence over every rule below. For `multiple_match` or `none_match`, do not assign any single option's polarity or treat ambiguity as negative evidence.

2. **Resolve direction.** For an evaluable single selection, use `selected_option_detail.supports` and `.opposes` with the supplied hypothesis mapping. Apply each listed direction, including multi-target opposition. Mixed and baseline phenotypes are observed states. Empty polarity arrays contribute no directional change. Never infer polarity from an option ID. Without a selection, a grounded `support` relation may use `supports_if_present` and `opposes_if_present`. An evaluable `conflict` may weaken the feature's expected beneficiaries. Do not assume it supports every alternative.

3. **Aggregate before scoring.** Combine patches by morphological target, retaining both support and conflict. For focal features, preserve well-grounded positive observations despite background conflict. Weigh landmark visibility, sampling coverage and source overlap. If the relation and selected phenotype disagree, explain the discrepancy and reduce confidence in that adjustment.

4. **Make one net adjustment per distinct target.** Use relation and `absence_significance` to judge negative strength. Never stack an option adjustment and a conflict penalty for the same finding or compound penalties across patches, duplicate clues or correlated targets. The following ranges are heuristic guides for relative reductions before normalization, never percentage-point deductions or mandatory coefficients.
   - `defining` — sustained conflict across multiple distinct, adequately evaluable ROIs may justify a 45%–65% reduction. Keep a plausible positive score above zero. Be conservative for limited sampling and local HGD negatives.
   - `focal_ancillary` — use a 0%–15% reduction at most. Focal non-detection alone cannot override strong MIL or defining evidence.

These focal reductions never apply to global composition measurements.
