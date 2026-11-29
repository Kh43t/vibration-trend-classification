"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps", "values"} per .in file in
MAKEFUN_INPUT_DIR and writes one JSON line {"label", "onset_time"} per
matching .out file in MAKEFUN_OUTPUT_DIR.

Approach: everything is done in log10 amplitude, where the sensor's
multiplicative effects become additive, and levels are compared through
7-day epoch medians, so daily/weekly cycles and weekday operating levels
average out instead of masquerading as trends.

  1. Live/floor split. Inactive periods log a low absolute floor. The
     split is the widest valley between the low cluster and the live
     cluster, then a time-window pass drops any reading sitting far
     below the live readings around it in time.
  2. Hampel pass. A reading is a glitch when it towers over the live
     readings within a couple of days of it while those neighbours agree
     with each other. Glitches still count as timestamps for the
     insufficient-data rules, but never as levels.
  3. Rules A/B on the live timestamps (glitches included).
  4. Epoch table. Live, de-glitched readings are summarised per 7-day
     epoch (median level, median time, count). All shape decisions are
     made on epochs; readings are only used to refine an onset.
  5. Spike scan: the highest epoch, expanded to its half-height run,
     must last several days at reading level and be followed by epochs
     back below half height.
  6. Step scan: the split whose level jump survives after removing the
     drift on both sides, with the jump concentrated in one place.
  7. Rise test: the end sits clearly above the baseline and a steady
     climb explains at least half of that difference; the onset is
     where a line through the clearly risen epochs meets the baseline.
  8. Rule C: a short elevated tail at the very end, with the brief's
     time test, and only when it is not a restart transient, not a
     return to an earlier high regime, and not a lone glitch.
  9. Otherwise no_change.
"""
import json
import math
import os
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
EPOCH_DAYS = 7.0
FLOOR_CEIL = math.log10(0.30)


def theil_sen(xs, ys):
    """Median pairwise slope; 0.0 when fewer than two distinct x."""
    from itertools import combinations
    slopes = sorted(
        (ys[j] - ys[i]) / (xs[j] - xs[i])
        for i, j in combinations(range(len(xs)), 2)
        if xs[j] != xs[i]
    )
    return median(slopes) if slopes else 0.0


def ols_line(xs, ys, ws):
    """Weighted least-squares line; returns (slope, intercept)."""
    sw = sum(ws)
    if sw == 0 or len(xs) < 2:
        return 0.0, median(ys) if ys else 0.0
    sx = sum(w * x for w, x in zip(ws, xs))
    sy = sum(w * yy for w, yy in zip(ws, ys))
    sxx = sum(w * x * x for w, x in zip(ws, xs))
    sxy = sum(w * x * yy for w, x, yy in zip(ws, xs, ys))
    den = sw * sxx - sx * sx
    if den == 0:
        return 0.0, sy / sw
    s = (sw * sxy - sx * sy) / den
    return s, (sy - s * sx) / sw


def _neighbour_stats(tt, yy, half):
    """For each position, (median, min, max, count) of the neighbours
    within +-half days, self excluded. A sliding window with a sorted
    list: O(n log w) instead of a median sort per reading, which is
    what keeps a 30000-reading case inside the time limit."""
    import bisect
    n = len(tt)
    out = []
    lo = hi = 0
    vals = []
    for i in range(n):
        while hi < n and tt[hi] <= tt[i] + half:
            bisect.insort(vals, yy[hi])
            hi += 1
        while lo < n and tt[lo] < tt[i] - half:
            j = bisect.bisect_left(vals, yy[lo])
            del vals[j]
            lo += 1
        j = bisect.bisect_left(vals, yy[i])
        del vals[j]
        m = len(vals)
        if m:
            med = vals[m // 2] if m % 2 else 0.5 * (vals[m // 2 - 1] + vals[m // 2])
            out.append((med, vals[0], vals[-1], m))
        else:
            out.append((None, None, None, 0))
        bisect.insort(vals, yy[i])
    return out


def live_readings(t, y):
    """Split live readings from the low inactive floor.

    Returns a boolean list, True for live. Two passes: a global valley
    between the low cluster and the live cluster, then a sliding
    time-window pass that drops readings far below their live neighbours.
    """
    n = len(y)
    live = [True] * n
    order = sorted(range(n), key=lambda i: y[i])
    vals = [y[i] for i in order]
    best_score, best_gap, best_at = 0.0, 0.0, -1
    for j in range(n - 1):
        if vals[j] > FLOOR_CEIL:
            break
        gap = vals[j + 1] - vals[j]
        score = gap * math.sqrt(min(j + 1, n - j - 1))
        if score > best_score:
            best_score, best_gap, best_at = score, gap, j
    if best_at >= 0 and best_gap >= 0.15:
        low = median(vals[:best_at + 1])
        high = median(vals[best_at + 1:])
        if high - low >= math.log10(2.5):
            cut = 0.5 * (vals[best_at] + vals[best_at + 1])
            for i in range(n):
                if y[i] < cut:
                    live[i] = False
    # Time-window pass: compare each live reading with live readings
    # within three days on either side.
    for _ in range(2):
        idx = [i for i in range(n) if live[i]]
        tt = [t[i] for i in idx]
        yy = [y[i] for i in idx]
        for p, (med, _lo, _hi, cnt) in enumerate(_neighbour_stats(tt, yy, 3.0)):
            if cnt >= 4 and med is not None and y[idx[p]] < med - 0.45:
                live[idx[p]] = False
    return live


def glitch_flags(t, y, live):
    """Flag isolated spikes: far above time-neighbours that agree."""
    n = len(y)
    flag = [False] * n
    idx = [i for i in range(n) if live[i]]
    tt = [t[i] for i in idx]
    yy = [y[i] for i in idx]
    for p, (med, lo_v, hi_v, cnt) in enumerate(_neighbour_stats(tt, yy, 2.5)):
        if cnt < 4 or med is None:
            continue
        if y[idx[p]] > med + 0.5 and hi_v - lo_v < 0.6:
            flag[idx[p]] = True
    return flag


def epoch_table(tx, yx):
    """7-day epoch medians: (epoch time, epoch level, epoch count, bin keys).

    Epochs with no readings are skipped, so the returned lists are
    indexed by position, not by bin number; `keys` maps position back
    to the 7-day bin number for reading-level lookups.
    """
    if not tx:
        return [], [], [], []
    start = tx[0]
    buckets = {}
    for x, v in zip(tx, yx):
        buckets.setdefault(int((x - start) // EPOCH_DAYS), []).append((x, v))
    et, ey, ec, keys = [], [], [], []
    for k in sorted(buckets):
        pts = buckets[k]
        if len(pts) < 2:
            # A one-reading epoch is noise, not a level: its readings
            # still count for onsets and support, but the epoch itself
            # carries no level estimate.
            continue
        keys.append(k)
        et.append(median([p[0] for p in pts]))
        ey.append(median([p[1] for p in pts]))
        ec.append(len(pts))
    return et, ey, ec, keys


def crossing(cx, cy, level, lo_t, hi_t):
    """First confirmed upward crossing of `level` between lo_t and hi_t.

    Returns the midpoint between the crossing reading and the previous
    clean reading, or None when nothing crosses with confirmation.
    """
    for i, x in enumerate(cx):
        if x < lo_t or x > hi_t or cy[i] <= level:
            continue
        nxt = cy[i:i + 3]
        if len(nxt) >= 2 and median(nxt) <= level:
            continue
        if i == 0:
            return cx[i]
        return 0.5 * (cx[i - 1] + cx[i])
    return None


def classify(t, v):
    n = len(t)
    if n < 2:
        return "insufficient_data", None
    y = [math.log10(x) for x in v]
    live = live_readings(t, y)
    glitch = glitch_flags(t, y, live)
    act = [i for i in range(n) if live[i]]
    ta = [t[i] for i in act]
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    cx = [t[i] for i in act if not glitch[i]]
    cy = [y[i] for i in act if not glitch[i]]
    if len(cx) < 15:
        return "insufficient_data", None
    et, ey, ec, ekeys = epoch_table(cx, cy)
    e = len(et)
    if e < 3:
        return "insufficient_data", None
    # Noise scale from readings around their own epoch level.
    pos = {k: i for i, k in enumerate(ekeys)}
    res = []
    start = cx[0]
    for x, vv in zip(cx, cy):
        j = pos.get(int((x - start) // EPOCH_DAYS))
        if j is not None:
            res.append(abs(vv - ey[j]))
    sigma = max(0.015, 1.4826 * median(res))
    # Baseline: the lowest early epochs (one epoch can be lifted by a
    # restart transient, so take the median of the three lowest of the
    # first five); end level: the last three epochs.
    base = median(sorted(ey[:5])[:3])
    end = median(ey[-3:])
    delta = end - base

    def support(lo_t, hi_t):
        """Live readings (glitches included) in [lo_t, hi_t]: (count, span)."""
        inside = [x for x in ta if lo_t <= x <= hi_t]
        if not inside:
            return 0, 0.0
        return len(inside), inside[-1] - inside[0]

    def confirmed(onset):
        """Brief's confirmation guards around an onset."""
        pc, ps = support(onset, 1e18)
        bc, bs = support(-1e18, onset)
        return pc >= 7 and ps >= 14.0 and bc >= 6 and bs >= 10.0

    se_ep = sigma / math.sqrt(max(1, median(ec)))

    # ---- spike: a cluster of elevated readings that holds, then
    # returns. Epoch medians dilute a short plateau, so work at the
    # reading level: group elevated readings (gap <= 7 days), demand
    # several of them spanning days, a held level (not a decaying
    # transient), and a return below half-height afterwards. ----
    elev_th = base + max(0.10, 4.0 * se_ep)
    elev = [(cx[i], cy[i]) for i in range(len(cx)) if cy[i] > elev_th]
    clusters = []
    for pt in elev:
        if clusters and pt[0] - clusters[-1][-1][0] <= 14.0:
            clusters[-1].append(pt)
        else:
            clusters.append([pt])
    best_spike = None
    for cl in clusters:
        if len(cl) < 4 or cl[-1][0] - cl[0][0] < 2.5:
            continue
        peak_med = median([p[1] for p in cl])
        mid_t = 0.5 * (cl[0][0] + cl[-1][0])
        first = [p[1] for p in cl if p[0] <= mid_t]
        second = [p[1] for p in cl if p[0] > mid_t]
        if second and median(second) < base + 0.5 * (peak_med - base):
            continue  # decays: a restart transient, not a plateau
        # A recurring operating level repeats at the same height all
        # series; a spike is a one-off. Reject a cluster whose height
        # recurs in other clusters.
        repeats = 0
        for other in clusters:
            if other is cl or len(other) < 4:
                continue
            if abs(median([p[1] for p in other]) - peak_med) < 0.08:
                repeats += 1
        if repeats >= 2:
            continue
        half = base + 0.5 * (peak_med - base)
        # Recovery and grounding must be levels, not single readings:
        # one noisy dip after a step, or one low day before a rise,
        # must not fake a return. Use the median of the readings in
        # the six weeks on each side of the cluster (all readings on
        # that side when the window is nearly empty, e.g. after a
        # long inactive gap).
        before = [cy[i] for i in range(len(cx))
                  if cl[0][0] - 42.0 <= cx[i] < cl[0][0]]
        if len(before) < 2:
            before = [cy[i] for i in range(len(cx)) if cx[i] < cl[0][0]]
        after = [cy[i] for i in range(len(cx))
                 if cl[-1][0] < cx[i] <= cl[-1][0] + 42.0]
        if len(after) < 2:
            after = [cy[i] for i in range(len(cx)) if cx[i] > cl[-1][0]]
        if len(before) >= 2 and median(before) >= half:
            continue  # was already high before: a step or a rise
        if len(after) < 2 or median(after) >= half:
            continue  # never returns: a step or a rise, not a spike
        if best_spike is None or peak_med > best_spike[0]:
            best_spike = (peak_med, cl)
    if best_spike is not None:
        peak_med, cl = best_spike
        th = base + 0.25 * (peak_med - base)
        onset = crossing(cx, cy, th, cl[0][0] - EPOCH_DAYS,
                         cl[-1][0] + EPOCH_DAYS)
        if onset is None:
            onset = cl[0][0]
        if confirmed(onset):
            return "spike_recovery", round(onset, 4)

    # ---- step: a concentrated jump, drift removed from both sides.
    # Score every split cheaply, then verify the best few at the
    # reading level: the week before the split must sit at the pre
    # level and the week after at the post level. A rise parks both
    # weeks halfway; a spike parks the pre week far above base. ----
    cands = []
    for k in range(2, e - 1):
        if sum(ec[:k]) < 6 or sum(ec[k:]) < 7:
            continue
        pre = median(ey[:k - 1]) if k - 1 >= 2 else median(ey[:k])
        post = median(ey[k + 1:]) if e - (k + 1) >= 2 else median(ey[k:])
        d = post - pre
        if d <= 0:
            continue
        se = sigma * math.sqrt(1.0 / max(1, sum(ec[:k])) +
                               1.0 / max(1, sum(ec[k:]))) * 1.5
        if d <= max(0.05, 4.0 * se):
            continue
        # Drift on each side, skipping the epoch next to the split so a
        # finite ramp cannot count as drift: the level change across a
        # side, from its first two epochs to its last two.
        def side_drift(lo, hi):
            if hi - lo < 4:
                return 0.0
            return abs(median(ey[hi - 2:hi]) - median(ey[lo:lo + 2]))
        drift_pre = side_drift(0, max(1, k - 1))
        drift_post = side_drift(k + 1, e)
        near = [ey[i + 1] - ey[i] for i in range(max(0, k - 2),
                                                 min(e - 1, k + 1))]
        if not near or max(near) < 0.4 * d:
            continue
        net = d - 0.5 * (drift_pre + drift_post)
        if net > max(0.05, 4.0 * se) \
                and drift_pre + drift_post < max(0.5 * d, 4.0 * se_ep):
            score = net / max(se, 1e-9)
            cands.append((score, k, pre, post, d))
    cands.sort(reverse=True)
    for _, k, pre, post, d in cands[:3]:
        split_t = 0.5 * (et[k - 1] + et[k])
        wk_pre = [cy[i] for i in range(len(cx))
                  if split_t - EPOCH_DAYS <= cx[i] < split_t]
        wk_post = [cy[i] for i in range(len(cx))
                   if split_t < cx[i] <= split_t + EPOCH_DAYS]
        if len(wk_pre) >= 2 and abs(median(wk_pre) - pre) >= 0.35 * d:
            continue
        if len(wk_post) >= 2 and abs(median(wk_post) - post) >= 0.35 * d:
            continue
        mid = 0.5 * (pre + post)
        got = crossing(cx, cy, mid, et[k - 1] - EPOCH_DAYS,
                       et[k] + EPOCH_DAYS)
        onset = got if got is not None else split_t
        if confirmed(onset):
            return "step_stable", round(onset, 4)

    # ---- rise: a steady climb explains the end sitting above base.
    # Fit the climb's middle band at the epoch level; the line is
    # crossed at the low level, so a late first high reading does
    # not push the onset out.
    se_delta = sigma * math.sqrt(1.0 / max(1, sum(ec[:3])) +
                                 1.0 / max(1, sum(ec[-3:]))) * 1.5
    if delta > max(0.06, 4.0 * se_delta):
        slope_all, _ = ols_line(et, ey, ec)
        if slope_all > 0 and slope_all * (et[-1] - et[0]) > 0.5 * delta:
            pts = [(et[i], ey[i]) for i in range(e)
                   if base + 0.25 * delta <= ey[i] <= base + 0.80 * delta]
            if len(pts) < 2:
                pts = [(et[i], ey[i]) for i in range(e)
                       if ey[i] > base + 0.10 * delta]
            onset = None
            if len(pts) >= 2:
                s = theil_sen([p[0] for p in pts], [p[1] for p in pts])
                if s > 0:
                    a0 = median([yy - s * xx for xx, yy in pts])
                    onset = (base + 0.10 * delta - a0) / s
            if onset is None:
                first = next((et[i] for i in range(e)
                              if ey[i] > base + 0.25 * delta), et[-1])
                onset = first
            onset = min(max(onset, cx[0]), cx[-1])
            if confirmed(onset):
                return "sustained_rise", round(onset, 4)

    # ---- rule C: a short elevated tail, nothing else confirmed ----
    base_c = median(cy[:-8]) if len(cy) > 16 else median(cy)
    dc = max(0.10, 4.0 * sigma)
    j = len(cy)
    while j > 0 and cy[j - 1] > base_c + dc:
        j -= 1
    tail = len(cy) - j
    if 2 <= tail <= 5:
        tail_med = median(cy[j:])
        earlier = [ey[i] for i in range(e) if et[i] < cx[j] - 1.0]
        # The departure must be confined to the tail: the readings
        # just before it sit at base. A sustained rise's tail is the
        # top of a long climb, not a departure that starts there.
        pre_read = cy[max(0, j - 3):j]
        confined = (not pre_read or
                    median(pre_read) < base_c + max(0.05, 2.0 * sigma))
        if confined and (not earlier or max(earlier) < tail_med - 0.05):
            # A restart transient decays across the tail; a genuine
            # tail departure holds its level. Compare the tail's two
            # halves, so one noisy reading cannot fake a decay.
            h = max(1, tail // 2)
            decaying = median(cy[j:j + h]) - median(cy[j + h:]) > 0.10
            if not decaying:
                pos = len(ta) - 1
                while pos >= 0 and ta[pos] > cx[j]:
                    pos -= 1
                pre_tail = ta[pos] if pos >= 0 else cx[j]
                midp = 0.5 * (pre_tail + cx[j])
                if ta[-1] - midp < 7.0:
                    return "insufficient_data", None

    return "no_change", None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(inp, name), encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        path = os.path.join(outp, name[:-3] + ".out")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
        os.chmod(path, 0o644)


if __name__ == "__main__":
    main()
