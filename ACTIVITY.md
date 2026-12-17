# Activity and explanation handoff for Ashwin

These are optional additions to the existing Streamlit UI. The baseline,
experiments and replay APIs still have their original contracts.

## Activity review

Offer two modes, **Synthetic demo** and **Upload CSV**. Use
`services.get_activity_demo()` for a labelled example with `results` plus
`csv` text for a template download. For an upload call
`services.analyze_activity_csv(upload.getvalue())`. It returns a list of
results ordered by time. Show validation failures and stop. Never substitute
the demo after an upload error. Do not store uploads or log private telemetry.

Use a pseudonym per entity, an ISO timestamp with timezone and one row per
aligned 15-minute interval. Use the exact headers in examples/activity_demo.csv.
Leave columns for the other kind blank.

| Kind | Measures per window |
|---|---|
| user | Counts of failed and successful logins and distinct resources accessed |
| system | Average CPU and memory percentages, process start count, outbound megabytes |

For one item, call `services.analyze_activity(event, history)` with dictionaries
containing only kind, entity, start and the fields applicable to that kind.
Supply earlier records for the same entity. The CSV path handles grouping,
ordering and duplicate checks. It takes uploaded bytes or text, never filenames.

Display severity, entity, UTC start time and the list of triggered signals.
An unscored window has score null and severity "Insufficient history".
Exclude those rows from both the flag count and the denominator.
The included synthetic example has 52 windows, 40 warming up, 10 low,
one high and one critical. These are functional examples only.

For each entity, compare the latest values with the preceding 20–96 available
windows. Scale the difference from the median by the larger of 1.4826 times
the median absolute deviation and a per-field minimum in activity.py.
Rises of 3 or more scales add 20 points, or 35 at 6 or more. Cap at 100.
Medium starts at 20, High at 50 and Critical at 80. These are heuristic
priorities, not attack probabilities. Legitimate bursts may trigger alerts.
No seasonality model, live monitoring or automatic blocking is included.

## Explain the experimental circuit

Use `services.explain_record(record)` in the VQC ring panel. Show the returned
score, threshold and prediction. Draw a signed horizontal bar per element of
`contributions`, using feature and contribution. Show reference and value.
Do not attach this plot to the original VQC, forest or hybrid.

The default reference is normal UNSW-NB15 training row 3206, nearest the
four median feature ranks. Exact single-reference Shapley values average
score changes over all feature orders, using 16 subsets. They sum to score
minus reference_score. They depend on the reference. Recombining correlated
features may give unrealistic records and does not identify a cause.

## Export

Pass `services.investigation_html(record, upload.getvalue())` to a Streamlit
download button with MIME type text/html. Omitting the second argument
explicitly selects synthetic activity. The report includes entity identifiers,
so keep real exports private. The network and activity sections are separate.

The included examples/investigation.html uses test row 254 from UNSW-NB15,
a correctly classified Exploits example selected for illustration, and
synthetic activity. It uses the standard circuit, not the family holdout.

Run `python -m unittest test_activity test_services test_experiments` to verify.
