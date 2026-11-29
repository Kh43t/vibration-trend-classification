# Vibration Trend Classification and Onset Estimation

A Python 3.13, stdlib-only classifier for vibration sensor series. It reads
one JSON line `{"timestamps", "values"}` per `.in` file from
`MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"label", "onset_time"}`
per matching `.out` file in `MAKEFUN_OUTPUT_DIR`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

How it works, in order:

1. **Live readings.** A global valley split separates the low inactive
   floor from live readings, then a sliding time-window pass drops readings
   sitting far below their live neighbours.
2. **Glitches.** A Hampel-style check flags isolated readings far above
   time-neighbours that agree with each other. Glitches still count for
   the insufficient-data rules (they are active readings) but are excluded
   from level estimates.
3. **Epochs.** Clean readings are binned into 7-day epoch medians
   (one-reading epochs carry no level estimate).
4. **Spike.** Elevated readings are clustered at the reading level, then
   each cluster is trimmed to its core — the longest run above half of
   its own 90th-percentile peak — so a decaying tail from a partial
   recovery cannot dilute the peak or stretch the cluster to the end of
   the series and hide the return. A cluster must hold its level, not
   decay like a restart transient, must not be a recurring operating
   level, must return below half-height afterwards, and the series must
   end below half-height (a "return" that is only a dip inside a rise
   does not count).
5. **Step.** Every split is scored on the jump size after removing drift
   from both sides; the best few are verified at the reading level (the
   week before the split at the pre level, the week after the post level
   — the post window starts 3 days after the split so a finite ramp has
   finished climbing), which separates a step from a rise or a spike.
6. **Rise.** A steady climb of the end level above the baseline. The
   onset is the median of three estimators — a Theil-Sen line through
   the climb's middle band, a threshold crossing of the epoch levels,
   and the same crossing on 3-epoch smoothed levels — because each is
   biased a different way by the shape of the climb.
7. **Rule C.** A short elevated tail (2-5 readings) with nothing else
   confirmed, and only when the departure is confined to the tail and
   the evidence window is under 7 days, is `insufficient_data`.

All onsets must pass the brief's confirmation guards (enough readings
spanning enough days on both sides) or the series falls through to the
next test. Deterministic: the same input always produces the same bytes.
