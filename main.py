"""Vibration trend classifier, third version.

For each input file the program reads one JSON line with "timestamps"
and "values" (elapsed days and positive amplitudes) and writes one JSON
line with "label" and "onset_time".

The whole decision is made in log10 amplitude, where the sensor's
multiplicative quirks turn into additive shifts, and levels are judged
through 7-day epoch medians, which wash out the daily and weekly
cycles and the weekday operating levels that would otherwise look like
trends. The pipeline is: separate live readings from the low floor
that inactive periods log; drop isolated glitches; check the two
insufficient-data rules on the live timestamps; then test the four
shapes in order — a spike that holds and comes back down, a step to a
new flat level, a steady climb, and finally a short elevated tail that
is too brief to confirm. Anything else is no change.

Onset is always the midpoint between the two clean readings that
bracket the crossing, or the median of three rise estimators when the
shape is a climb, because a single estimator is pulled one way or the
other by the shape of the climb.
"""
import bisect
import json
import math
import os

EPOCH = 7.0
FLOOR_MAX = math.log10(0.30)
LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(xs):
    """Median of a list; 0.0 for an empty one."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pct(xs, q):
    """The q-th quantile by index, clamped to the list."""
    s = sorted(xs)
    if not s:
        return 0.0
    return s[min(len(s) - 1, int(q * len(s)))]


def wls(xs, ys, ws):
    """Weighted least-squares line; returns (slope, intercept)."""
    sw = sum(ws)
    if sw == 0 or len(xs) < 2:
        return 0.0, med(ys) if ys else 0.0
    sx = sum(w * x for w, x in zip(ws, xs))
    sy = sum(w * y for w, y in zip(ws, ys))
    sxx = sum(w * x * x for w, x in zip(ws, xs))
    sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    den = sw * sxx - sx * sx
    if den == 0:
        return 0.0, sy / sw
    s = (sw * sxy - sx * sy) / den
    return s, (sy - s * sx) / sw


def tslope(xs, ys):
    """Theil-Sen slope: the median pairwise slope, 0.0 if undefined."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return med(slopes) if slopes else 0.0


def winstats(tt, yy, half):
    """Per position, (median, min, max, count) of the neighbours within
    +-half days, the reading itself excluded. A sliding window over a
    sorted list keeps this O(n log w), which is what lets a
    30000-reading case finish inside the time limit."""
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
            middle = vals[m // 2] if m % 2 else 0.5 * (vals[m // 2 - 1] + vals[m // 2])
            out.append((middle, vals[0], vals[-1], m))
        else:
            out.append((None, None, None, 0))
        bisect.insort(vals, yy[i])
    return out


def live_mask(t, y):
    """True for live readings, False for the low inactive floor.

    First a global pass: the widest valley between the low cluster and
    the live cluster, scored by gap times the size of the smaller side.
    Then two time-window passes that drop any live reading sitting far
    below the live readings within three days of it.
    """
    n = len(y)
    live = [True] * n
    order = sorted(range(n), key=lambda i: y[i])
    vals = [y[i] for i in order]
    best_score, best_gap, best_at = 0.0, 0.0, -1
    for j in range(n - 1):
        if vals[j] > FLOOR_MAX:
            break
        gap = vals[j + 1] - vals[j]
        score = gap * math.sqrt(min(j + 1, n - j - 1))
        if score > best_score:
            best_score, best_gap, best_at = score, gap, j
    if best_at >= 0 and best_gap >= 0.15:
        low = med(vals[:best_at + 1])
        high = med(vals[best_at + 1:])
        if high - low >= math.log10(2.5):
            cut = 0.5 * (vals[best_at] + vals[best_at + 1])
            for i in range(n):
                if y[i] < cut:
                    live[i] = False
    for _ in range(2):
        idx = [i for i in range(n) if live[i]]
        tt = [t[i] for i in idx]
        yy = [y[i] for i in idx]
        for p, (middle, _lo, _hi, cnt) in enumerate(winstats(tt, yy, 3.0)):
            if cnt >= 4 and middle is not None and y[idx[p]] < middle - 0.45:
                live[idx[p]] = False
    return live


def glitch_mask(t, y, live):
    """True for isolated spikes: far above time-neighbours that agree
    with each other. Glitches still count as timestamps for the
    insufficient-data rules, but never as levels."""
    n = len(y)
    flag = [False] * n
    idx = [i for i in range(n) if live[i]]
    tt = [t[i] for i in idx]
    yy = [y[i] for i in idx]
    for p, (middle, lo_v, hi_v, cnt) in enumerate(winstats(tt, yy, 2.5)):
        if cnt < 4 or middle is None:
            continue
        if y[idx[p]] > middle + 0.5 and hi_v - lo_v < 0.6:
            flag[idx[p]] = True
    return flag


def epochize(tx, yx):
    """Summarise clean readings into 7-day epochs.

    Returns (times, levels, counts, keys): the median time and level
    and the reading count of each epoch, with keys mapping a position
    back to its 7-day bin number. A one-reading epoch carries no level
    estimate, so it is skipped here; its readings still count for
    onsets and support.
    """
    if not tx:
        return [], [], [], []
    start = tx[0]
    buckets = {}
    for x, v in zip(tx, yx):
        buckets.setdefault(int((x - start) // EPOCH), []).append((x, v))
    et, ey, ec, keys = [], [], [], []
    for k in sorted(buckets):
        pts = buckets[k]
        if len(pts) < 2:
            continue
        keys.append(k)
        et.append(med([p[0] for p in pts]))
        ey.append(med([p[1] for p in pts]))
        ec.append(len(pts))
    return et, ey, ec, keys


def first_cross(cx, cy, level, lo, hi):
    """First confirmed upward crossing of `level` between lo and hi.

    Returns the midpoint between the crossing reading and the previous
    clean reading, or None when nothing crosses with confirmation.
    """
    for i, x in enumerate(cx):
        if x < lo or x > hi or cy[i] <= level:
            continue
        nxt = cy[i:i + 3]
        if len(nxt) >= 2 and med(nxt) <= level:
            continue
        if i == 0:
            return cx[i]
        return 0.5 * (cx[i - 1] + cx[i])
    return None


def support(ta, lo, hi):
    """Live readings (glitches included) in [lo, hi]: (count, span)."""
    inside = [x for x in ta if lo <= x <= hi]
    if not inside:
        return 0, 0.0
    return len(inside), inside[-1] - inside[0]


def confirmed(ta, onset):
    """The brief's confirmation guards around an onset: enough live
    readings spanning enough days on both sides of it."""
    pc, ps = support(ta, onset, 1e18)
    bc, bs = support(ta, -1e18, onset)
    return pc >= 7 and ps >= 14.0 and bc >= 6 and bs >= 10.0


def spike_check(P):
    """A cluster of elevated readings that holds, then returns.

    Works at reading level because epoch medians dilute a short
    plateau. Returns the onset, or None.
    """
    cx, cy = P["cx"], P["cy"]
    base, end = P["base"], P["end"]
    se_ep = P["se_ep"]
    ta = P["ta"]
    elev_th = base + max(0.10, 4.0 * se_ep)
    elev = [(cx[i], cy[i]) for i in range(len(cx)) if cy[i] > elev_th]
    groups = []
    for pt in elev:
        if groups and pt[0] - groups[-1][-1][0] <= 14.0:
            groups[-1].append(pt)
        else:
            groups.append([pt])
    # Trim each group to its core: the longest run above half of its
    # own 90th-percentile peak. A decaying tail (a partial recovery)
    # must not dilute the peak or stretch the group to the end of the
    # series, which would hide the return. A restart transient's core
    # is only one or two readings, so it still fails the length check.
    cores = []
    for cl in groups:
        peak = pct([p[1] for p in cl], 0.9)
        half_c = base + 0.5 * (peak - base)
        best, cur = [], []
        for pt in cl:
            if pt[1] > half_c:
                cur.append(pt)
            else:
                if len(cur) > len(best):
                    best = cur
                cur = []
        if len(cur) > len(best):
            best = cur
        cores.append(best)
    best_spike = None
    for cl in cores:
        if len(cl) < 4 or cl[-1][0] - cl[0][0] < 2.5:
            continue
        peak_med = med([p[1] for p in cl])
        mid_t = 0.5 * (cl[0][0] + cl[-1][0])
        second = [p[1] for p in cl if p[0] > mid_t]
        if second and med(second) < base + 0.5 * (peak_med - base):
            continue  # decays: a restart transient, not a plateau
        repeats = 0
        for other in cores:
            if other is cl or len(other) < 4:
                continue
            if abs(med([p[1] for p in other]) - peak_med) < 0.08:
                repeats += 1
        if repeats >= 2:
            continue  # height recurs: a recurring operating level
        half = base + 0.5 * (peak_med - base)
        before = [cy[i] for i in range(len(cx))
                  if cl[0][0] - 42.0 <= cx[i] < cl[0][0]]
        if len(before) < 2:
            before = [cy[i] for i in range(len(cx)) if cx[i] < cl[0][0]]
        after = [(cx[i], cy[i]) for i in range(len(cx))
                 if cl[-1][0] < cx[i] <= cl[-1][0] + 42.0]
        if len(after) < 2:
            after = [(cx[i], cy[i]) for i in range(len(cx))
                     if cx[i] > cl[-1][0]]
        after_y = [p[1] for p in after]
        if len(before) >= 2 and med(before) >= half:
            continue  # was already high before: a step or a rise
        if len(after_y) < 2 or med(after_y) >= half:
            continue  # never returns: a step or a rise, not a spike
        if end > half:
            continue  # still above half-height at the end: the
            # "return" was a dip inside a rise, not a recovery
        if best_spike is None or peak_med > best_spike[0]:
            best_spike = (peak_med, cl)
    if best_spike is None:
        return None
    peak_med, cl = best_spike
    th = base + 0.25 * (peak_med - base)
    onset = first_cross(cx, cy, th, cl[0][0] - EPOCH, cl[-1][0] + EPOCH)
    if onset is None:
        onset = cl[0][0]
    return onset if confirmed(ta, onset) else None


def step_check(P):
    """A concentrated jump with the drift removed from both sides.

    Scores every split cheaply, then verifies the best few at reading
    level: the week before the split must sit at the pre level and the
    week after at the post level. Returns the onset, or None.
    """
    cx, cy = P["cx"], P["cy"]
    et, ey, ec, e = P["et"], P["ey"], P["ec"], P["e"]
    sigma, se_ep = P["sigma"], P["se_ep"]
    ta = P["ta"]

    def side_drift(lo, hi):
        # Level change across a side, from its first two epochs to
        # its last two. Sides shorter than four epochs carry no drift.
        if hi - lo < 4:
            return 0.0
        return abs(med(ey[hi - 2:hi]) - med(ey[lo:lo + 2]))

    cands = []
    for k in range(2, e - 1):
        if sum(ec[:k]) < 6 or sum(ec[k:]) < 7:
            continue
        pre = med(ey[:k - 1]) if k - 1 >= 2 else med(ey[:k])
        post = med(ey[k + 1:]) if e - (k + 1) >= 2 else med(ey[k:])
        d = post - pre
        if d <= 0:
            continue
        se = sigma * math.sqrt(1.0 / max(1, sum(ec[:k])) +
                               1.0 / max(1, sum(ec[k:]))) * 1.5
        if d <= max(0.05, 4.0 * se):
            continue
        drift_pre = side_drift(0, max(1, k - 1))
        drift_post = side_drift(k + 1, e)
        near = [ey[i + 1] - ey[i] for i in range(max(0, k - 2),
                                                 min(e - 1, k + 1))]
        if not near or max(near) < 0.4 * d:
            continue
        net = d - 0.5 * (drift_pre + drift_post)
        if net > max(0.05, 4.0 * se) \
                and drift_pre + drift_post < max(0.5 * d, 4.0 * se_ep):
            cands.append((net / max(se, 1e-9), k, pre, post, d))
    cands.sort(reverse=True)
    for _, k, pre, post, d in cands[:3]:
        split_t = 0.5 * (et[k - 1] + et[k])
        wk_pre = [cy[i] for i in range(len(cx))
                  if split_t - EPOCH <= cx[i] < split_t]
        # The post window starts 3 days after the split, so a finite
        # ramp (2-6 days) has finished climbing before the post level
        # is checked; the first week after a ramped step still reads
        # halfway up and would fake a rejection.
        wk_post = [cy[i] for i in range(len(cx))
                   if split_t + 3.0 < cx[i] <= split_t + 3.0 + EPOCH]
        if len(wk_post) < 2:
            wk_post = [cy[i] for i in range(len(cx))
                       if split_t < cx[i] <= split_t + 2.0 * EPOCH]
        if len(wk_pre) >= 2 and abs(med(wk_pre) - pre) >= 0.35 * d:
            continue
        if len(wk_post) >= 2 and abs(med(wk_post) - post) >= 0.35 * d:
            continue
        mid = 0.5 * (pre + post)
        got = first_cross(cx, cy, mid, et[k - 1] - EPOCH, et[k] + EPOCH)
        onset = got if got is not None else split_t
        if confirmed(ta, onset):
            return onset
    return None


def rise_check(P):
    """A steady climb explains the end sitting above the baseline.

    The onset is the median of three estimators: a line through the
    clearly risen epochs, a threshold crossing of the epoch levels,
    and the same crossing on 3-epoch smoothed levels. Each is biased
    a different way by the shape of the climb, so the median is right
    whenever any two agree. Returns the onset, or None.
    """
    cx, cy = P["cx"], P["cy"]
    et, ey, ec, e = P["et"], P["ey"], P["ec"], P["e"]
    base, delta = P["base"], P["delta"]
    sigma = P["sigma"]
    ta = P["ta"]
    se_delta = sigma * math.sqrt(1.0 / max(1, sum(ec[:3])) +
                                 1.0 / max(1, sum(ec[-3:]))) * 1.5
    if delta <= max(0.06, 4.0 * se_delta):
        return None
    slope_all, _ = wls(et, ey, ec)
    if slope_all <= 0 or slope_all * (et[-1] - et[0]) <= 0.5 * delta:
        return None
    pts = [(et[i], ey[i]) for i in range(e)
           if base + 0.25 * delta <= ey[i] <= base + 0.80 * delta]
    if len(pts) < 2:
        pts = [(et[i], ey[i]) for i in range(e)
               if ey[i] > base + 0.10 * delta]
    ests = []
    if len(pts) >= 2:
        s = tslope([p[0] for p in pts], [p[1] for p in pts])
        if s > 0:
            a0 = med([yy - s * xx for xx, yy in pts])
            ests.append((base + 0.10 * delta - a0) / s)
    thr_hi = base + 0.25 * delta
    thr_lo = base + 0.10 * delta
    cross = None
    for i in range(1, e):
        if ey[i] > thr_hi:
            nxt = ey[i + 1] if i + 1 < e else ey[i]
            if nxt > thr_lo:
                y0, y1 = ey[i - 1], ey[i]
                if y1 > y0:
                    f = (thr_lo - y0) / (y1 - y0)
                    f = min(max(f, 0.0), 1.0)
                    cross = et[i - 1] + f * (et[i] - et[i - 1])
                else:
                    cross = et[i]
                break
    if cross is None:
        cross = next((et[i] for i in range(e)
                      if ey[i] > thr_hi), et[-1])
    ests.append(cross)
    sm = []
    for i in range(e):
        lo = max(0, i - 1)
        hi = min(e, i + 2)
        sm.append(med(ey[lo:hi]))
    thr_sm = base + 0.15 * delta
    smooth = None
    for i in range(1, e):
        if sm[i] > thr_sm and sm[i - 1] <= thr_sm:
            y0, y1 = sm[i - 1], sm[i]
            if y1 > y0:
                f = (thr_lo - y0) / (y1 - y0)
                f = min(max(f, 0.0), 1.0)
                smooth = et[i - 1] + f * (et[i] - et[i - 1])
            else:
                smooth = et[i]
            break
    ests.append(smooth if smooth is not None else cross)
    onset = med(ests)
    onset = min(max(onset, cx[0]), cx[-1])
    return onset if confirmed(ta, onset) else None


def tail_check(P):
    """A short elevated tail at the very end, too brief to confirm.

    Returns True when the tail is a genuine departure confined to its
    last 2-5 readings, not a restart transient, not a return to an
    earlier high regime, and passing the brief's time test.
    """
    cx, cy = P["cx"], P["cy"]
    et, ey, e = P["et"], P["ey"], P["e"]
    sigma = P["sigma"]
    ta = P["ta"]
    base_c = med(cy[:-8]) if len(cy) > 16 else med(cy)
    dc = max(0.10, 4.0 * sigma)
    j = len(cy)
    while j > 0 and cy[j - 1] > base_c + dc:
        j -= 1
    tail = len(cy) - j
    if not 2 <= tail <= 5:
        return False
    tail_med = med(cy[j:])
    earlier = [ey[i] for i in range(e) if et[i] < cx[j] - 1.0]
    pre_read = cy[max(0, j - 3):j]
    confined = (not pre_read or
                med(pre_read) < base_c + max(0.05, 2.0 * sigma))
    if not confined or (earlier and max(earlier) >= tail_med - 0.05):
        return False
    h = max(1, tail // 2)
    if med(cy[j:j + h]) - med(cy[j + h:]) > 0.10:
        return False  # decays across the tail: a restart transient
    pos = len(ta) - 1
    while pos >= 0 and ta[pos] > cx[j]:
        pos -= 1
    pre_tail = ta[pos] if pos >= 0 else cx[j]
    midp = 0.5 * (pre_tail + cx[j])
    return ta[-1] - midp < 7.0


def classify(t, v):
    """Label one series and estimate its onset; the onset is None when
    the label carries none."""
    n = len(t)
    if n < 2:
        return "insufficient_data", None
    y = [math.log10(x) for x in v]
    live = live_mask(t, y)
    glitch = glitch_mask(t, y, live)
    act = [i for i in range(n) if live[i]]
    ta = [t[i] for i in act]
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    cx = [t[i] for i in act if not glitch[i]]
    cy = [y[i] for i in act if not glitch[i]]
    if len(cx) < 15:
        return "insufficient_data", None
    et, ey, ec, ekeys = epochize(cx, cy)
    e = len(et)
    if e < 3:
        return "insufficient_data", None
    pos = {k: i for i, k in enumerate(ekeys)}
    res = []
    start = cx[0]
    for x, vv in zip(cx, cy):
        j = pos.get(int((x - start) // EPOCH))
        if j is not None:
            res.append(abs(vv - ey[j]))
    sigma = max(0.015, 1.4826 * med(res))
    base = med(sorted(ey[:5])[:3])
    end = med(ey[-3:])
    P = {
        "cx": cx, "cy": cy, "ta": ta,
        "et": et, "ey": ey, "ec": ec, "e": e,
        "base": base, "end": end, "delta": end - base,
        "sigma": sigma, "se_ep": sigma / math.sqrt(max(1, med(ec))),
    }
    onset = spike_check(P)
    if onset is not None:
        return "spike_recovery", round(onset, 4)
    onset = step_check(P)
    if onset is not None:
        return "step_stable", round(onset, 4)
    onset = rise_check(P)
    if onset is not None:
        return "sustained_rise", round(onset, 4)
    if tail_check(P):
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
