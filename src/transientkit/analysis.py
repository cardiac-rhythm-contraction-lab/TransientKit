from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, savgol_filter


TROUGH_POLARITY_RULES = ("local_slope", "upward")


def _spike_median_span(dt_ms: float, median_ms: float) -> int:
    """Running-median span for the F2 guard: round(median_ms / dt), odd, at least 3 samples."""
    span = max(3, int(round(median_ms / dt_ms)))
    return span + 1 if span % 2 == 0 else span


def _valley_width_samples(signal: np.ndarray, frame: int, polarity: float = 1.0) -> int:
    """F2 width: full width at half depth of the V at ``frame``, in samples.

    With v = signal[frame] and L = mean(signal[frame-3], signal[frame-2]) (the F2 trigger's own left
    reference), the width is the number of consecutive samples, ``frame`` included, going left and right,
    whose value is at or below v + (L - v) / 2 (mirrored for polarity -1).
    """
    x = np.asarray(signal, dtype=float) if polarity > 0 else -np.asarray(signal, dtype=float)
    level = x[frame] + 0.5 * (float(np.nanmean(x[frame - 3:frame - 1])) - x[frame])
    lo = hi = int(frame)
    while lo - 1 >= 0 and x[lo - 1] <= level:
        lo -= 1
    while hi + 1 < len(x) and x[hi + 1] <= level:
        hi += 1
    return hi - lo + 1


def _diastolic_trough(signal: np.ndarray, peak_frame: int, previous_peak_frame: int, dt_ms: float, direction_window_ms: float = 20.0, *, polarity_rule: str = "local_slope", spike_guard: tuple[float, ...] | None = None, noise: float = 0.0, artefacts: dict[int, int] | None = None) -> tuple[int, float, float] | None:
    """Locate one beat's true diastolic trough and polarity.

    The trough is the true extremum of ``signal`` strictly between the
    *previous* event's own peak (exclusive) and this event's peak
    (inclusive) - never a fixed-duration lookback window. Shared by
    ``event_landmarks``, ``raw_event_amplitudes`` and ``apd_table``, which
    all used to compute their own, mutually inconsistent, version of
    "baseline" (a ``[event-150ms, event-20ms]`` window median in two of the
    three). That fixed window assumes a flat, already-repolarised plateau
    sits there; confirmed false on every real recording checked at 4-5 Hz
    pacing (median true diastolic interval 75-86 ms, 100% of beats below
    150 ms, in both alternating and uniform recordings alike). Whenever the
    preceding beat was large, its decay tail extends further into that fixed
    window than a small beat's would even at the same nominal DI - which is
    exactly why the fixed-window baseline broke hardest on the *large* side
    of an alternans pair: confirmed on a 5 Hz paced recording
    (calcium), where it produced amplitude with an inverted sign (baseline
    computed *above* the small beat's own peak) and, in ``raw_event_amplitudes``,
    a degenerate zero peak-to-valley swing on ~50% of beats (the fixed
    baseline was so far off that ``_locate_own_peak`` found no genuine local
    extremum and fell back to the window edge). The true diastolic trough
    does not have this failure mode: whatever a short DI's trough value
    actually is, that is this beat's real starting point, elevated or not -
    which is exactly what "incomplete repolarisation" *means*, not an
    artefact to correct away.

    Polarity (whether this beat deflects up or down from its trough) is
    judged from the local slope in the last ``direction_window_ms`` before
    the peak, not from comparing to any baseline candidate: a true local
    maximum is, by construction, still rising in the samples immediately
    before it, and a true local minimum still falling, regardless of where
    an external baseline estimate happens to sit - so this stays reliable
    even when a fixed-window baseline would already have picked the wrong
    sign. Ties in the trough search resolve to the occurrence closest to the
    peak (mirrors the convention already used by ``event_landmarks`` and
    ``raw_event_amplitudes``), so a long flat stretch earlier in the window
    is not mistaken for the trough that actually precedes activation.

    ``polarity_rule = "upward"`` (F1) skips the slope test and always
    returns polarity +1 (the trough is the window minimum). The slope test
    reads the 20 ms before the anchor - two samples at 9.35 ms/frame - so an
    event frame 1-2 frames after the AP top was read as a downward beat and
    the trough landed on the AP top. Every stage-4 event is an upward
    deflection by construction (``detect_events`` finds maxima only), so the
    convention is the detector's own. ``"local_slope"`` (default) is the
    legacy behaviour.

    ``spike_guard = (median_ms, amplitude_fraction, noise_sigma)`` (F2;
    ``None`` = off) replaces a trough that is a sharp V - a sampled stimulus
    artefact just before the upstroke - by the minimum of a running median.
    With f the trough frame, the trough is a sharp V when
    ``mean(signal[f-3], signal[f-2]) - signal[f] > max(amplitude_fraction * A,
    noise_sigma * noise)`` (mirrored for polarity -1), where ``A`` is the rise
    from the trough to the highest sample up to the anchor frame and
    ``noise`` the caller's trace high-frequency noise; f-1 is skipped because
    the artefact can be two samples wide at 9.35 ms. The running median is
    centred, spans ``_spike_median_span`` samples and is truncated at the
    window edges; the new trough is the last minimum of it within
    ``[lo, f - 2]`` (so never on the artefact), with the running-median value
    as trough value. Every other trough is untouched. A sampled spike used to
    become the trough, inflating the amplitude and putting the 75 % target
    below the diastolic floor, so the crossing was found on the next beat's
    spike (mechanism a2). An optional fourth element of ``spike_guard``
    (``None`` = no cap) is the maximum width of the V, in
    samples, measured by ``_valley_width_samples``: a wider V is a real
    minimum (confirmed on visual review) and is left alone.
    When F2 replaces a trough and ``artefacts`` is a
    dict, the replaced (artefact) frame is stored in it under ``peak_frame``
    so ``apd_table`` can keep the artefact out of the own-peak window (F2b).

    Returns ``(trough_frame, trough_value, polarity)`` with ``polarity`` in
    ``{1.0, -1.0}``, or ``None`` when the window is too short/entirely
    non-finite to say anything.
    """
    if polarity_rule not in TROUGH_POLARITY_RULES:
        raise ValueError(f"polarity_rule must be one of {TROUGH_POLARITY_RULES}")
    peak_frame = int(peak_frame)
    lo = max(0, int(previous_peak_frame) + 1)
    segment = signal[lo:peak_frame + 1]
    if len(segment) < 2 or not np.isfinite(segment).any():
        return None
    direction_span = max(1, int(round(direction_window_ms / dt_ms)))
    direction_lo = max(lo, peak_frame - direction_span)
    reference = signal[direction_lo]
    polarity = 1.0 if (polarity_rule == "upward" or not np.isfinite(reference) or signal[peak_frame] >= reference) else -1.0
    # "Downward" has to be corroborated by the whole slope window, not by
    # its first sample alone. ``detect_events`` locates peaks on a smoothed
    # trace, so on the raw trace the peak frame need not be a local
    # extremum, and one sample of sensor noise sitting above it
    # ``direction_window_ms`` earlier is enough to invert the verdict. It
    # never once got it right on the development dataset: of 4764 events across the 104
    # reviewed recordings the test returned "downward" 65 times, and those
    # 65 are exactly the 65 whose reported diastolic trough came out at or
    # *above* its own peak - visible in the review figures as a trough
    # marker sitting on top of a peak, which is how it was reported
    # (a 3 Hz paced recording, both channels). Requiring the peak to be
    # the minimum of its own slope window keeps the genuine case (a
    # downward beat's peak is the low point of the samples right around it,
    # shoulder beats included) and rejects the noise case, changing exactly
    # those 65 events - every one from a nonsensical trough to a real one -
    # and leaving the other 4699 byte-for-byte identical.
    if polarity < 0 and not signal[peak_frame] <= np.nanmin(signal[direction_lo:peak_frame + 1]):
        polarity = 1.0
    # The slope test alone is not enough to call a beat downward-going, and
    # it never once got it right on the development dataset: of 4764 events across the
    # 104 reviewed recordings it returned "downward" 65 times, and all 65
    # are the same 65 events whose reported "diastolic trough" came out at
    # or *above* its own peak - visible in the review figures as a trough
    # marker sitting on top of a peak (reported on
    # a 3 Hz paced recording, both channels). The cause is that
    # ``detect_events`` locates peaks on a smoothed trace, so on the raw
    # trace the peak frame need not be a local maximum, and a single
    # sample of sensor noise 20 ms earlier can sit above it.
    #
    extreme = float(np.nanmin(segment)) if polarity > 0 else float(np.nanmax(segment))
    offset = int(np.flatnonzero(np.isclose(segment, extreme, rtol=0, atol=1e-10))[-1])
    frame = lo + offset
    if spike_guard is not None and frame >= 3:
        median_ms, amplitude_fraction, noise_sigma = spike_guard[:3]
        max_width = spike_guard[3] if len(spike_guard) > 3 else None
        top = signal[frame:peak_frame + 1]
        rise = (np.nanmax(top) - extreme) if polarity > 0 else (extreme - np.nanmin(top))
        left = float(np.nanmean(signal[frame - 3:frame - 1]))
        depth = (left - extreme) if polarity > 0 else (extreme - left)
        if (depth > max(amplitude_fraction * rise, noise_sigma * noise)
                and (max_width is None or _valley_width_samples(signal, frame, polarity) <= max_width)):
            median = pd.Series(segment).rolling(_spike_median_span(dt_ms, median_ms), center=True, min_periods=1).median().to_numpy()
            stop = frame - 2 - lo
            region = median[:stop + 1] if stop >= 0 else median
            if np.isfinite(region).any():
                target = np.nanmin(region) if polarity > 0 else np.nanmax(region)
                index = int(np.flatnonzero(np.isclose(region, target, rtol=0, atol=1e-10))[-1])
                if artefacts is not None:
                    artefacts[peak_frame] = frame
                return lo + index, float(region[index]), polarity
    return frame, extreme, polarity


def _locate_own_peak(window: np.ndarray, dt_ms: float, prominence_fraction: float = 0.05, smooth_ms: float = 30.0) -> tuple[int, bool]:
    """Find the offset of "this event's own" extremum within a bounded window.

    ``window`` is expected to already be ``|signal - baseline|`` for a beat
    window that has been tightly bounded around one global event (see
    ``apd_table``/``raw_event_amplitudes``). We want the *first* prominent
    local maximum, not simply the tallest sample in the window, so a taller
    neighbouring beat that only partially enters the window is not mistaken
    for this beat's own peak.

    Peak detection runs on a lightly smoothed copy of the window (a short
    Savitzky-Golay filter): on real, unsmoothed sensor traces,
    ``scipy.signal.find_peaks`` run directly on the raw window treats
    ordinary single-frame sensor noise in the flat baseline as a "prominent"
    local peak, which is worse than not smoothing at all. The smoothing
    removes that without shifting the beat's timing by more than a couple of
    frames. The final offset is then refined by taking the true
    (unsmoothed) maximum in a small neighbourhood around the smoothed peak,
    so the reported value still comes from the real data.

    ``smooth_ms`` is a duration, not a fixed sample count - the previous
    implementation hardcoded a 15-sample window, which is only ~30 ms at
    the development dataset's fine sampling rate (3.6 ms/frame) but ~140 ms at the
    9.35 ms/frame rate most of the development dataset was recorded at. Confirmed on a
    real alternans recording (a 5 Hz paced recording,
    calcium): the small alternating beat is only ~40-50 ms wide, so a 140 ms
    smoothing window flattened it completely and this function reported
    "no turning point" (``resolved=False``) even directly on the beat's own,
    already correctly-baselined window - not a baseline problem, a
    smoothing-too-heavy problem. A 30 ms window (matching the light
    smoothing already validated for the same class of narrow beat in
    ``_paced_events``) comfortably resolves it while still rejecting
    genuine single-frame sensor noise.

    Returns ``(offset, resolved)``. ``resolved`` is ``True`` when a discrete
    local peak was found; when the window is monotonic all the way to its
    edge (no turning point, so we cannot tell this beat's own peak apart
    from whatever lies at the window edge) it is ``False`` and ``offset``
    falls back to the window's plain maximum - callers that must not accept
    an unresolved peak as authoritative (``apd_table``) should check this
    flag; callers that only need a best-effort raw amplitude
    (``raw_event_amplitudes``) can use the fallback directly, since the
    window itself is already bounded away from the neighbouring beats.
    """
    finite = np.nan_to_num(window, nan=-np.inf)
    length = len(finite)
    window_length = max(3, int(round(smooth_ms / dt_ms)))
    if window_length % 2 == 0:
        window_length += 1
    if length >= max(9, window_length):
        window_length = min(window_length, length if length % 2 else length - 1)
        smooth = savgol_filter(np.nan_to_num(window, nan=0.0), window_length, 2)
    else:
        smooth = finite
    finite_smooth_max = float(np.nanmax(smooth)) if np.isfinite(smooth).any() else 0.0
    peaks, _ = find_peaks(smooth, prominence=max(1e-9, prominence_fraction * finite_smooth_max))
    if len(peaks):
        centre = int(peaks[0])
        lo, hi = max(0, centre - 3), min(length, centre + 4)
        return lo + int(np.nanargmax(finite[lo:hi])), True
    return int(np.nanargmax(finite)), False


def _promote_upstroke_peak(window: np.ndarray, offset: int, fraction: float, low_fraction: float) -> tuple[int, str]:
    """M1: move a first prominent peak that sits on the upstroke to the true maximum.

    ``window`` is the same ``|signal - baseline|`` window given to
    ``_locate_own_peak`` and ``offset`` its first prominent peak p. M is the
    maximum of the window at or after p. The duration peak becomes M when
    ``w(M) - w(p) > fraction * w(M)`` and the window between p and M never
    falls to ``low_fraction * w(M)`` or below (the beat does not repolarise
    between them, so p is a notch on the rise, not a beat of its own).
    Otherwise ``offset`` is returned unchanged and the pre-rise rule of
    ``apd_table`` decides as before.

    Edge guard: when M is the window's last
    sample the window is still rising at its edge - the same "monotonic to
    the edge" case ``_locate_own_peak`` refuses - so M is not a resolved
    maximum and the peak is not promoted. Returns ``(frame, rule)`` with
    rule ``"promoted_from_upstroke"``, ``"promotion_refused_at_edge"`` (the
    promotion conditions held but M is the last sample; ``offset`` is
    kept) or ``"first_prominent_peak"``.
    """
    w = np.nan_to_num(np.asarray(window, dtype=float), nan=-np.inf)
    maximum = offset + int(np.argmax(w[offset:]))
    top = w[maximum]
    if (maximum > offset and top > 0 and (top - w[offset]) > fraction * top
            and np.min(w[offset:maximum + 1]) > low_fraction * top):
        if maximum == len(w) - 1:
            return offset, "promotion_refused_at_edge"
        return maximum, "promoted_from_upstroke"
    return offset, "first_prominent_peak"


def trace(video: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        raise ValueError("Cannot extract a trace from an empty mask")
    return np.nanmean(video[:, mask], axis=1)


def _high_frequency_noise(signal: np.ndarray) -> float:
    """Estimate the trace's real sensor noise, uncontaminated by its beats.

    This is deliberately a *different* quantity from the MAD that the
    bottom-up detector below uses as its noise floor. That one is measured
    on the detrended, smoothed ``dynamic`` component, which contains the
    beats themselves - as its own comment admits. At 1 Hz a beat occupies a
    small fraction of the 2000 ms local window and the MAD still mostly
    measures noise, but at 4-5 Hz a beat occupies the entire cycle and the
    MAD ends up measuring the *signal*. Confirmed on a real recording
    (a 5 Hz paced recording, calcium): the MAD-derived
    prominence threshold there is 0.084 while the trace's actual
    high-frequency noise is 0.019 - a threshold 4.5x above the real noise
    floor, which is why a genuine alternating beat at ~3 sigma is discarded.

    The estimate is built on the *second* difference, not the first. A first
    difference is constant along a linear ramp, so it cancels a single
    constant slope - but a beat is not one slope, it is a steep upstroke
    followed by a shallower decay, and where beats fill most of the record
    (which is exactly the 4-5 Hz case this exists for) the MAD of first
    differences ends up measuring the *step between those slopes* rather
    than the noise. Measured on a synthetic 5 Hz train with a known noise
    level of 0.010, the first-difference estimate returns 0.049 - five times
    too high, which would push every genuine weak beat back below threshold
    and reintroduce the false negatives this is meant to fix. A second
    difference is zero along *any* linear ramp whatever its slope, so it
    only responds to curvature; at the development dataset's sampling rates
    (3.6-19 ms/frame) no physiological transient curves appreciably within
    three consecutive frames, so what survives is sensor noise. The
    ``/sqrt(6)`` undoes the variance inflation of the second difference
    (weights 1, -2, 1).
    """
    finite = np.asarray(signal, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 4:
        return float("nan")
    curvature = np.diff(finite, n=2)
    return float(1.4826 * np.median(np.abs(curvature - np.median(curvature))) / np.sqrt(6))


def _paced_events(
    signal: np.ndarray,
    dt_ms: float,
    pulse_times_ms: np.ndarray,
    rise_ms: float = 40.0,
    smooth_ms: float = 30.0,
    phase_fraction: float = 0.20,
    min_sigma: float = 1.0,
    min_response_fraction: float = 0.10,
    min_concentration: float = 0.80,
    min_strong_sigma: float = 3.0,
    shoulder_weight: float = 0.0,
    peak_search_ms: float = 250.0,
    extra_beat_fraction: float = 0.35,
    max_extra_beats_per_cycle: int = 3,
    extra_beat_level_fraction: float = 0.60,
    extra_beat_refractory_ms: float = 250.0,
) -> tuple[np.ndarray, tuple[float, float]] | None:
    """Locate the optical response(s) in each stimulus cycle, or ``None``.

    When the ESTM pulse train is known the detection problem changes type.
    "Find the peaks in this trace" becomes "for each pacing cycle, decide
    whether the tissue responded, and when" - a per-cycle decision with a
    cardinality constraint of one *stimulus-locked* event per cycle. That
    constraint is what the bottom-up path never had, and its absence is the
    direct cause of failures in *both* directions on the same recordings.

    One event per cycle is the right constraint for the stimulus-locked
    response and the wrong one for the recording as a whole, because a
    preparation whose intrinsic rate exceeds the pacing rate genuinely
    beats more than once per cycle - real physiology, not noise, and
    silently halving it is the same class of error as inventing beats.
    Confirmed on a 1 Hz paced recording, a 1 Hz paced recording
    and a 1 Hz paced recording (all six channels): each holds ~20
    full action potentials under 10 pacing cycles, and exactly half of them
    - one per cycle, every cycle - were being dropped. A third pass
    therefore looks in the rest of each cycle, outside a refractory band
    around that cycle's own accepted response, and admits a second beat on
    two conditions, both measured on those recordings:

    - Its upstroke reaches ``extra_beat_fraction`` (35%) of the median
      upstroke of this recording's own accepted responses. The 60 genuine
      missed beats sit at 42-97% of that reference; the decay-tail ripples
      in the same recordings reach at most 18% (e.g.
      a 1 Hz paced recording calcium, 15.0 sigma against a reference of
      84). The gap is wide enough that neither side is near the threshold.
    - Its peak is at least ``extra_beat_refractory_ms`` (250 ms) from the
      cycle's accepted peak. Every genuine extra beat measured is 292-621 ms
      away; the one ripple that cleared the amplitude test in these
      recordings sits 166 ms out and is rejected here.

    - Its summit reaches ``extra_beat_level_fraction`` (60%) of the height
      the recording's own accepted responses reach above its diastolic floor
      (5th percentile of the smoothed trace). This third condition is not
      redundant with the first, and dropping it was measured, not assumed:
      an upstroke test alone admitted 42 extra detections across 12 *other*
      channels of the development dataset, and every one of them sits on baseline
      ripple between beats rather than on a beat - a slow, broad response
      has a modest upstroke rate, so 35% of it is within easy reach of
      noise. By height the two populations do separate: the genuine missed
      beats reach 0.66-1.06 of the accepted level (per-channel medians),
      the ripples 0.19-0.45. Height is doing here what the docstring above
      says amplitude cannot do *inside* the phase window - and the reason
      is that these candidates have no phase evidence at all, so the
      evidence has to come from the beat itself.

    Setting ``extra_beat_fraction`` to 0 restores the strict one-per-cycle
    behaviour.

    The bottom-up path also cannot resolve fast pacing at all, for a
    structural rather than a tuning reason: ``min_distance_ms=250`` is 27
    frames at 9.35 ms/frame while a 5 Hz cycle is 21.4 frames, so
    ``find_peaks`` is arithmetically incapable of returning two consecutive
    beats at 5 Hz. Everything downstream of it (the gap re-search, the
    "systematic" test, the phase and amplitude filters) exists to work
    around that self-imposed limit.

    Acceptance is carried by *phase*, not amplitude. Measured on this
    project's real recordings, a genuine weak beat and a decay-phase noise
    ripple are not separable by amplitude but separate cleanly by when they
    occur relative to their own pulse:

    - a 5 Hz paced recording and a 4 Hz paced recording
      (calcium): the small alternating beat is only ~1.3-1.4 sigma per cycle,
      yet its phase MAD is 6.7-7.4 ms with a worst deviation of 20 ms - as
      tightly locked as the large beats (MAD 7.4-8.9 ms), and reproducible
      in a 20-24 cycle ensemble at 3.4 SEM.
    - a 5 Hz paced recording (calcium): the four
      confirmed false positives (frames 349, 420, 519, 677 - noise on a
      large beat's decay) sit 58-69 ms off the expected phase, 2.5x further
      out than the worst genuine weak beat.
    - a 1 Hz paced recording (both channels): the 12 (calcium) and 4 (voltage)
      spurious decay-tail events are scattered over phases 3-951 ms while
      every real beat lands at 414-491 ms. By amplitude the two overlap
      (spurious reach 11 sigma, real ones start at 13 sigma); by phase they
      do not overlap at all.

    A ``phase_fraction`` window of +-20% of the cycle therefore accepts every
    genuine weak beat measured and rejects every confirmed false positive,
    with margin on both sides, and lets ``min_sigma`` fall to 1.0 without
    admitting ripples - amplitude is no longer doing the discriminating.
    This is also why peak-to-valley swing was never adopted here: it was
    checked directly against these recordings and the ranges of "decay
    ripple" and "real small beat" overlap almost completely.

    Two recording-level gates keep this from being applied to a recording
    that is not actually following the pacing, which is real physiology and
    must not be papered over: the per-cycle responses must be
    phase-concentrated (circular resultant >= ``min_concentration``) and the
    stronger half of them must reach ``min_strong_sigma``. Failing either,
    this returns ``None`` and the caller keeps the bottom-up result. The
    prior only ever decides *where to look* and *how many at most* - never,
    on its own, that a beat occurred. A recording that drops beats keeps
    dropping them here.

    The forward search for that peak is capped at ``peak_search_ms`` after
    the upstroke, because 90% of the pacing period is not a bound at all at
    slow rates - at 1 Hz it is long enough to contain a whole *other* beat,
    and the plain maximum then reports whichever of the two is taller.
    Measured across the 4313 accepted responses of the development dataset's 169 paced
    channels, the upstroke-to-peak jump is 28 ms at the median, 87 ms at the
    95th percentile and 155 ms at the 99th; exactly ten responses exceed
    300 ms, and all ten are in the three 1 Hz channels where this failure
    occurs (a 1 Hz paced recording voltage seven of them, up to 718 ms,
    a 1 Hz paced recording voltage two, a 1 Hz paced recording voltage
    one). A 250 ms cap therefore sits an order of magnitude clear of the
    real distribution on one side and of every stolen beat on the other. The
    two bounds it joins are not substitutes for it: they keep a cycle from
    reaching into the *next cycle's own accepted response*, which is a
    different thing from reaching into an unclaimed beat between the two.

    The response is located by its *upstroke* (the largest rise over
    ``rise_ms``), not by a local maximum: a weak alternating beat is
    sometimes only a shoulder on the previous beat's decay and has no local
    maximum of its own, which is exactly why requiring one fails. The frame
    returned is then the maximum following that upstroke, bounded inside the
    cycle, so the output stays what every downstream consumer
    (``apd_table``, ``event_landmarks``, ``raw_event_amplitudes``) expects: a
    peak frame. Measured against the bottom-up result on the 41 channels
    where both agree on the event count, the median peak displacement is
    0.0 ms, so APD and amplitude measurements are unchanged wherever
    detection was already correct.
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    if n < 5:
        return None
    time_ms = np.arange(n) * dt_ms
    duration_ms = float(time_ms[-1])
    pulses = np.sort(np.asarray(pulse_times_ms, dtype=float))
    pulses = pulses[np.isfinite(pulses)]
    pulses = pulses[(pulses >= 0.0) & (pulses <= duration_ms)]
    if len(pulses) < 3:
        return None
    period_ms = float(np.median(np.diff(pulses)))
    if not np.isfinite(period_ms) or period_ms <= 0:
        return None
    noise = _high_frequency_noise(signal)
    if not np.isfinite(noise) or noise <= 0:
        return None

    window = max(3, int(round(smooth_ms / dt_ms)))
    if window % 2 == 0:
        window += 1
    smooth = savgol_filter(signal, window, 2) if n > window else signal
    span = max(1, int(round(rise_ms / dt_ms)))
    rise = np.full(n, np.nan)
    rise[span:] = smooth[span:] - smooth[:-span]
    # The rise of pure noise over ``span`` samples has standard deviation
    # ``noise * sqrt(2)``, so this expresses every upstroke directly in
    # "sigmas of real noise" and is comparable across recordings.
    sigma = rise / (noise * np.sqrt(2))
    if shoulder_weight > 0:
        # A weak beat riding a steep decay never makes the trace rise at
        # all: it only makes it stop falling so fast. Confirmed on
        # a 4 Hz paced recording (calcium, 4 Hz, 3-6 s window), where the
        # alternating small beat bends the slope from -0.146 to -0.039 and
        # back, without ever crossing zero - so ``rise`` reads -6.8 sigma
        # there and the cycle is scored as no response, while the same beat
        # in voltage (a shallower decay) reads +13.6 and is accepted. What the
        # beat actually contributes is curvature: the second difference of
        # the smoothed trace peaks at +0.101 exactly on the shoulder, an
        # isolated maximum. Taking whichever of the two is larger leaves a
        # normal upstroke untouched (its ``rise`` dwarfs its curvature) and
        # gives a shoulder beat a measure that can see it. The noise scaling
        # differs because the second difference of white noise has standard
        # deviation ``noise * sqrt(6)``, not ``noise * sqrt(2)``, so both
        # stay expressed in sigmas of real noise and remain comparable to
        # the same floor. Off by default (opt-in per recording): it changes the response count on
        # 17 other channels of the development dataset, always toward the pulse count.
        bend = np.full(n, np.nan)
        bend[2 * span:] = rise[2 * span:] - rise[span:-span]
        sigma = np.fmax(sigma, shoulder_weight * bend / (noise * np.sqrt(6)))

    def best_upstroke(low: float, high: float) -> int | None:
        indices = np.flatnonzero((time_ms >= low) & (time_ms <= high))
        if len(indices) < 3 or not np.isfinite(sigma[indices]).any():
            return None
        return int(indices[np.nanargmax(sigma[indices])])

    # Pass 1: estimate this channel's stimulus-to-response latency from the
    # cycles that respond most strongly. It is estimated, never assumed:
    # ``run_metadata.json`` records ``stimulus_video_offset_verified: false``
    # (no channel is shared between the MiCAM and ESTM clocks), and the two
    # optical channels genuinely differ - measured 161 ms (calcium) against
    # 135 ms (voltage) on the same recording.
    seeds = [(index, best_upstroke(pulse, pulse + period_ms)) for index, pulse in enumerate(pulses)]
    seeds = [(index, frame) for index, frame in seeds if frame is not None]
    if len(seeds) < 3:
        return None
    phases = np.array([time_ms[frame] - pulses[index] for index, frame in seeds])
    strengths = np.array([sigma[frame] for _, frame in seeds])
    strong = strengths >= np.median(strengths)
    if int(strong.sum()) < 2:
        return None
    angles = 2 * np.pi * phases[strong] / period_ms
    latency_ms = float(np.angle(np.mean(np.exp(1j * angles))) * period_ms / (2 * np.pi)) % period_ms

    # Pass 2: one window per cycle, centred on that latency and narrow
    # enough that windows never overlap - this is where "at most one event
    # per cycle" is enforced.
    half = phase_fraction * period_ms
    # Each candidate carries its own pulse: ``candidates`` skips any cycle
    # that produced no candidate at all, so zipping it back against
    # ``pulses`` positionally would misalign every entry after the first
    # unanswered cycle.
    candidates: list[tuple[float, int, float, float]] = []
    for pulse in pulses:
        frame = best_upstroke(pulse + latency_ms - half, pulse + latency_ms + half)
        if frame is None:
            continue
        # The next pulse's own window start, computed directly from its
        # timestamp rather than from whichever candidate happens to follow
        # in this list - the two are not the same thing whenever an
        # intervening pulse produced no candidate at all (a real, common
        # case: a genuinely unanswered cycle). Bounding against the next
        # *accepted candidate's frame* instead of this would leave the
        # forward search unbounded across that gap, letting it still reach
        # into and steal a beat one full cycle further on - confirmed on
        # real data (same recording as above): events at 2841/2985 ms, 144 ms
        # apart, arose exactly this way, because the 3000 ms pulse produced
        # no candidate of its own.
        candidates.append((pulse, frame, time_ms[frame] - pulse - latency_ms, pulse + period_ms + latency_ms - half))
    if len(candidates) < 3:
        return None
    deviations = np.array([deviation for _, _, deviation, _ in candidates])
    values = np.array([sigma[frame] for _, frame, _, _ in candidates])
    concentration = float(np.abs(np.mean(np.exp(1j * 2 * np.pi * deviations / period_ms))))
    if concentration < min_concentration:
        return None
    if float(np.median(values[values >= np.median(values)])) < min_strong_sigma:
        return None

    # Acceptance floor: an absolute one in sigmas of real noise, plus a
    # relative one tied to this recording's own response scale. The absolute
    # floor alone is too permissive where the tissue genuinely answers only
    # every other pulse: on a synthetic 2:1 block, 6 of 20 unanswered cycles
    # still produced a noise upstroke above 1 sigma, i.e. the prior started
    # inventing a fraction of the very alternans it exists to measure. The
    # relative floor closes that without touching the real weak beats, which
    # measure 20-30% of their own recording's strong response
    # (a 4 Hz paced recording/``_5Hz``, calcium: 1.3-1.4 sigma against a
    # strong response of 4.4-6.7 sigma) - comfortably clear of 10%.
    floor = max(min_sigma, min_response_fraction * float(np.median(values[values >= np.median(values)])))
    peaks: list[int] = []
    # The forward peak search below - from a cycle's own upstroke out to
    # 90% of the period - is not automatically confined to that cycle: nothing
    # about it stops the search from reaching into the *next* pulse's own
    # response, which begins as early as ``phase_fraction`` (20%) of a
    # period after that next pulse. Confirmed on a real 2 Hz recording
    # (a 2 Hz paced recording, calcium): pulses at 500 ms and 1000 ms
    # produced two accepted peaks at 880.8 ms and 909.7 ms - only 28.9 ms
    # apart, physiologically impossible - because the 500 ms pulse's forward
    # search (up to 500+0.9*500=950 ms) reached straight into the 1000 ms
    # pulse's own beat and reported a second, slightly different point on
    # the same physical upstroke the next candidate had already claimed
    # correctly. Bounding the search at the *next* candidate's own upstroke
    # frame - the same "don't search past the neighbour" pattern already
    # used for the own-peak window in ``apd_table`` - makes that impossible:
    # a cycle's forward search can never credit itself with a beat another
    # cycle already owns.
    accepted: list[int] = []
    for (_pulse, frame, _deviation, next_window_start_ms), value in zip(candidates, values):
        if value < floor:
            continue
        stop = min(n, frame + max(2, int(round(0.9 * period_ms / dt_ms))))
        stop = min(stop, int(round(next_window_start_ms / dt_ms)))
        stop = min(stop, frame + max(2, int(round(peak_search_ms / dt_ms))))
        segment = smooth[frame:stop]
        if not len(segment) or not np.isfinite(segment).any():
            continue
        accepted.append(frame)
        peaks.append(frame + int(np.nanargmax(segment)))
    if not peaks:
        return None

    # Pass 3: the rest of each cycle. Passes 1-2 answer "when did this cycle
    # respond to its pulse"; a preparation beating faster than it is paced
    # also beats *between* pulses, and those beats are invisible to a search
    # confined to one narrow phase window per cycle. See this function's
    # docstring for the two conditions and the measurements behind them.
    if extra_beat_fraction > 0 and len(accepted):
        reference = float(np.median(sigma[np.array(accepted, dtype=int)]))
        extra_floor = max(floor, extra_beat_fraction * reference)
        diastolic_floor = float(np.nanpercentile(smooth, 5))
        reference_level = float(np.median(smooth[np.array(peaks, dtype=int)])) - diastolic_floor
        refractory_frames = max(2, int(round(extra_beat_refractory_ms / dt_ms)))
        # Bounding a candidate's forward peak search against the *next*
        # accepted upstroke, exactly as pass 2 does, so an extra beat can
        # never re-report a peak that a stimulus-locked response already owns.
        accepted_sorted = np.sort(np.array(accepted, dtype=int))
        accepted_set = set(accepted)
        for pulse, upstroke, _deviation, _next_start in candidates:
            if upstroke not in accepted_set:
                continue
            # Repeatedly, not once: "at most one extra beat per cycle" is the
            # same arbitrary cardinality as "at most one beat per cycle", one
            # notch further out. A cycle whose intrinsic rate is well above
            # the pacing rate holds three beats, and stopping after the
            # first extra leaves the third unreported - confirmed on
            # a 1 Hz paced recording (calcium, three beats at 29/390/993 ms
            # inside the first cycle) and a 1 Hz paced recording (calcium).
            # Each accepted beat claims its own refractory band, so the next
            # round searches only what is still free and the loop ends on its
            # own when nothing qualifies.
            claimed = [time_ms[upstroke]]
            for _round in range(max_extra_beats_per_cycle):
                edges = [pulse] + sorted(
                    edge for time in claimed
                    for edge in (time - extra_beat_refractory_ms, time + extra_beat_refractory_ms)
                ) + [pulse + period_ms]
                best: int | None = None
                for low, high in zip(edges[0::2], edges[1::2]):
                    found = best_upstroke(low, high) if high > low else None
                    if found is not None and (best is None or sigma[found] > sigma[best]):
                        best = found
                if best is None or not np.isfinite(sigma[best]) or sigma[best] < extra_floor:
                    break
                claimed.append(time_ms[best])
                following = accepted_sorted[accepted_sorted > best]
                # The window opens one ``span`` *before* the upstroke frame,
                # because ``sigma[f]`` measures the rise over the preceding
                # ``span`` samples: ``best`` is the top of that rise, and on a
                # sharp beat it is the summit itself. Starting the window there
                # would put the summit on the window's own edge, where
                # ``_locate_own_peak`` cannot see a turning point and reports
                # ``resolved=False`` - rejecting the beat for being too clean.
                start = max(0, best - span)
                stop = min(n, best + max(2, int(round(0.9 * period_ms / dt_ms))))
                if len(following):
                    stop = min(stop, int(following[0]))
                segment = smooth[start:stop]
                if not len(segment) or not np.isfinite(segment).any():
                    continue
                # ``_locate_own_peak``, not a plain argmax over the segment: the
                # window runs from this beat's upstroke to the next accepted
                # response's upstroke, and that far edge is already partway up
                # the next beat's rise, which is frequently taller than this
                # beat's own summit. A plain argmax therefore reports the window
                # edge - confirmed on a 1 Hz paced recording (calcium),
                # where every one of the nine genuine extra beats resolved to a
                # frame 17 frames from the cycle's official peak and was then
                # thrown out by the refractory test below, so the pass appeared
                # to do nothing. Requiring a *resolved* turning point is also the
                # right acceptance test in its own right: a real extra beat has
                # its own summit, whereas a shoulder that never turns over is
                # not a separate beat.
                offset, resolved = _locate_own_peak(segment - np.nanmin(segment), dt_ms)
                if not resolved:
                    continue
                peak = start + offset
                if np.min(np.abs(np.array(peaks, dtype=int) - peak)) < refractory_frames:
                    continue
                if reference_level > 0 and (smooth[peak] - diastolic_floor) < extra_beat_level_fraction * reference_level:
                    continue
                peaks.append(peak)

    return np.unique(np.array(peaks, dtype=int)), (float(pulses[0]), float(pulses[-1] + period_ms))


def detect_events(signal: np.ndarray, dt_ms: float, prominence_factor: float = 1.0, min_distance_ms: float = 250.0, smooth_window_ms: float = 112.0, local_window_ms: float = 2000.0, pulse_times_ms: np.ndarray | None = None, shoulder_weight: float = 0.0, min_concentration: float = 0.80) -> np.ndarray:
    """Detect optical events (peaks) in a global or sector trace.

    The pre-smoothing window is expressed in ``smooth_window_ms``, not a
    fixed sample count: the previous implementation used a hardcoded
    ``savgol_filter(signal, 31, 3)``, which is ~112 ms at the 3.61 ms/frame
    sampling rate the development dataset was mostly validated on, but silently became
    ~290 ms at 9.35 ms/frame and ~589 ms at 19 ms/frame acquisitions also
    present in the development dataset. Confirmed on a real 19 ms/frame recording
    (a pair of 4-5 Hz recordings): that much over-smoothing shifted the
    detected peak by ~76 ms from the trace's actual maximum, which then
    made ``apd_table``'s own (correctly bounded) peak-search window miss
    the true peak entirely - 76% of events came back ``unresolved_peak``
    versus 16% for the rest of the batch. ``smooth_window_ms=112`` keeps
    the 3.61 ms/frame case byte-for-byte identical to the original fixed
    window (112/3.61 rounds to exactly 31), while scaling down the sample
    count at coarser sampling rates instead of scaling up the smoothing
    duration.

    The prominence threshold is a *local* (rolling), not a single
    recording-wide, multiple of the MAD (confirmed 2026-08-26 on real data:
    a single global threshold let noise bursts in otherwise-quiet
    spontaneous recordings through as false events - e.g.
    a spontaneous recording, 12 of 16 "events" were noise - while at the
    same time being too strict, in paced recordings with amplitude
    alternans, to keep a genuine small alternating beat that sits between
    two much larger ones - e.g. a 4 Hz paced recording, where a real
    beat of about 1/8th the amplitude of its neighbours was missed
    entirely). A rolling median/MAD over ``local_window_ms`` estimates the
    noise floor of the *quiet* stretches around each candidate peak instead
    of the whole recording: a beat only occupies a small fraction of that
    window, so the median/MAD is not pulled up by the beats themselves, but
    it does rise in a locally noisier stretch and fall in a locally quieter
    one. Edges (and recordings shorter than the window) fall back to the
    previous whole-recording MAD.

    The local threshold is only ever allowed to *raise* the bar relative to
    the previous whole-recording MAD, never lower it (``prominence =
    max(local, global)``): confirmed on a real recording
    (a spontaneous recording, a spontaneous trace with a long,
    irregular RR interval) that a purely local threshold can under-estimate
    the noise floor in a stretch that happens to be unusually quiet even by
    that recording's own standards, letting through baseline noise as low as
    1-2% of the real beat amplitude as new false events - four of them, in
    that case. The whole-recording MAD, coarse as it is, is a reasonable
    floor precisely because it was already validated not to do that.

    All of the above is the *bottom-up* path. When ``pulse_times_ms`` is
    supplied and the recording is genuinely following the pacing, that path's
    result is kept only outside the stimulus train's own span; inside it,
    ``_paced_events`` decides per stimulus cycle (see its docstring for the
    reasoning and the measurements behind it). Recordings with no pulse
    train - every spontaneous recording in the development dataset, 20 of the 112
    audited channels - never reach that path at all.
    """
    window_length = max(5, int(round(smooth_window_ms / dt_ms)))
    if window_length % 2 == 0:
        window_length += 1
    smooth = savgol_filter(signal, window_length, 3) if len(signal) >= window_length else signal
    # Slow bleaching/drift is especially strong in voltage.  Detecting on the
    # detrended trace keeps genuine periodic responses from being hidden by a
    # large recording-wide standard deviation.
    sigma = max(3, int(round(750.0 / dt_ms)))
    baseline = gaussian_filter1d(smooth, sigma=min(sigma, max(3, len(smooth) // 6)), mode="nearest")
    dynamic = smooth - baseline
    finite = dynamic[np.isfinite(dynamic)]
    global_mad = float(np.median(np.abs(finite - np.median(finite)))) if finite.size else 0.0

    local_window = max(11, int(round(local_window_ms / dt_ms)))
    if local_window % 2 == 0:
        local_window += 1
    if len(dynamic) >= local_window:
        min_periods = max(5, local_window // 4)
        series = pd.Series(dynamic)
        rolling_median = series.rolling(local_window, center=True, min_periods=min_periods).median()
        rolling_mad = (series - rolling_median).abs().rolling(local_window, center=True, min_periods=min_periods).median()
        local_mad = rolling_mad.fillna(global_mad).to_numpy()
    else:
        local_mad = np.full(len(dynamic), global_mad)
    # MAD is measured on the dynamic component itself, whose periodic
    # responses contribute to its spread.  A modest fraction retains genuine
    # beats while still rejecting high-frequency noise.
    global_prominence = max(0.003, 0.75 * global_mad * prominence_factor)
    prominence = np.maximum(global_prominence, 0.75 * local_mad * prominence_factor)
    distance = max(1, int(round(min_distance_ms / dt_ms)))
    peaks, peak_props = find_peaks(dynamic, prominence=prominence, distance=distance)
    peak_prominence: dict[int, float] = dict(zip(peaks.tolist(), peak_props["prominences"].tolist()))

    # ``distance`` is a *global* minimum spacing, so it can silently drop a
    # genuine, independently-prominent small beat sitting close to one of
    # its (much taller) neighbours - confirmed on a real paced recording
    # with amplitude alternans (a 4 Hz paced recording, voltage): the
    # missed beat had its own clean local extremum with prominence ~0.18
    # (far above the ~0.07 threshold), it was simply the smaller of a pair
    # only 228 ms apart, below the 250 ms ``distance``. Lowering ``distance``
    # globally is not an option - confirmed on the rest of this same
    # dataset that it instead makes many *single* real beats (with a small
    # notch on their own upstroke/downstroke) get double-counted, nearly
    # doubling event counts on otherwise-clean 4-5 Hz recordings.
    #
    # A missed alternating beat shows up in one of two ways, and they need
    # different handling. When it is only an occasional dropout, the
    # recording's own median interval is still trustworthy, so only the
    # anomalously large gaps (relative to that median) are re-searched.
    # But confirmed on a large fraction of the development dataset's real 4-5 Hz
    # recordings (e.g. a 4 Hz paced recording,
    # a 5 Hz paced recording): the small alternating
    # beat is missed on *almost every* cycle, not just a few, so the median
    # interval itself is already the doubled (halved-rate) one and no gap
    # ever looks "anomalous" relative to it - the recording looks like a
    # perfectly regular rhythm at half its real rate. Every gap is
    # therefore always tentatively re-searched for a candidate midpoint
    # beat; whether those candidates are actually kept depends on how
    # consistently they turn up. If a plausible candidate appears in most
    # gaps (>= 50%), the whole recording is treated as systematically
    # halved and every candidate found is kept. Otherwise only the
    # candidates from gaps that are genuinely anomalous for this
    # recording's own rhythm are kept, as before - a recording that is not
    # missing beats on most cycles should not have new ones invented from
    # a single wide/noisy gap.
    if len(peaks) >= 4:
        # Gap candidates are searched on a *lightly* smoothed copy of the
        # signal (savgol window 5, order 2 - just enough to reject
        # single-frame sensor noise, the same light touch already used by
        # ``_locate_own_peak``), not on ``dynamic``. Confirmed on a real
        # recording with amplitude alternans
        # (a 5 Hz paced recording, voltage): the missed
        # alternating beat is only ~110-120 ms wide, comparable to the 112 ms
        # heavy smoothing window used for ``dynamic``, so that smoothing
        # crushes it - 0 of 24 gaps produced any candidate on ``dynamic``
        # (peak prominence ~0.015 vs a ~0.09 threshold) even though the beat
        # is clearly real (raw peak-to-valley swing ~0.10-0.12). Searching
        # the lightly smoothed trace instead recovers a candidate in most of
        # those gaps, without changing the outcome on recordings where the
        # heavy-smoothing search already worked or correctly found nothing.
        #
        # The candidate threshold is recomputed on ``light_dynamic`` itself
        # (same global-floor/local-MAD recipe as ``prominence`` above),
        # rather than reusing ``prominence`` from the heavily smoothed
        # ``dynamic``. Confirmed necessary on a real noisy, irregular
        # spontaneous recording (a spontaneous recording,
        # calcium): the lighter smoothing leaves more high-frequency noise in
        # ``light_dynamic`` than in ``dynamic``, so ``dynamic``'s threshold is
        # calibrated too low for it - it let a plausible-looking noise
        # candidate through in over half the gaps, which then flipped this
        # non-periodic recording into "systematic" (every candidate kept,
        # bypassing the amplitude-clustering noise filter below via the
        # ``recovered`` exemption). ``light_dynamic``'s own noise floor
        # correctly keeps the found fraction under 50% here.
        light_smooth = savgol_filter(signal, 5, 2) if len(signal) >= 5 else signal
        light_dynamic = light_smooth - baseline
        light_finite = light_dynamic[np.isfinite(light_dynamic)]
        light_global_mad = float(np.median(np.abs(light_finite - np.median(light_finite)))) if light_finite.size else 0.0
        light_global_prominence = max(0.003, 0.75 * light_global_mad * prominence_factor)
        if len(light_dynamic) >= local_window:
            light_series = pd.Series(light_dynamic)
            light_rolling_median = light_series.rolling(local_window, center=True, min_periods=min_periods).median()
            light_rolling_mad = (light_series - light_rolling_median).abs().rolling(local_window, center=True, min_periods=min_periods).median()
            light_local_mad = light_rolling_mad.fillna(light_global_mad).to_numpy()
        else:
            light_local_mad = np.full(len(light_dynamic), light_global_mad)
        light_prominence = np.maximum(light_global_prominence, 0.75 * light_local_mad * prominence_factor)

        gap_times = peaks.astype(float) * dt_ms
        intervals = np.diff(gap_times)
        median_interval = float(np.median(intervals))
        margin = window_length  # keep clear of each neighbour's own smoothed skirt
        # Two independent candidate searches are run per gap: one on
        # ``dynamic`` (as before - feeds only the conservative anomalous-gap
        # fallback below) and one on ``light_dynamic`` (feeds the systematic,
        # unconditional-keep path). Kept separate rather than always using
        # the lighter search everywhere: confirmed on a real, sparse,
        # irregular spontaneous recording (a spontaneous recording, voltage)
        # that reusing the lightly smoothed search for the anomalous-gap
        # fallback too invents new events out of plain baseline noise in the
        # (normal, not double-beat) long quiet stretches between genuinely
        # sparse beats - a risk the original ``dynamic``-based fallback never
        # had, since its heavier smoothing already removes that noise.
        heavy_candidates: list[int | None] = [None] * len(intervals)
        light_candidates: list[int | None] = [None] * len(intervals)
        gap_fractions: list[float] = []
        light_prominences: list[float] = []
        if median_interval > 0:
            for i in range(len(intervals)):
                lo, hi = peaks[i] + margin, peaks[i + 1] - margin
                if hi - lo < 3:
                    continue
                if np.isfinite(dynamic[lo:hi]).any():
                    hp, hprops = find_peaks(dynamic[lo:hi], prominence=prominence[lo:hi])
                    if len(hp):
                        hbest = int(np.argmax(hprops["prominences"]))
                        hpos = lo + int(hp[hbest])
                        heavy_candidates[i] = hpos
                        peak_prominence[hpos] = float(hprops["prominences"][hbest])
                segment = light_dynamic[lo:hi]
                if not np.isfinite(segment).any():
                    continue
                cand_peaks, cand_props = find_peaks(segment, prominence=light_prominence[lo:hi])
                if len(cand_peaks):
                    best = int(np.argmax(cand_props["prominences"]))
                    pos = lo + int(cand_peaks[best])
                    light_candidates[i] = pos
                    gap_fractions.append((pos - peaks[i]) / (peaks[i + 1] - peaks[i]))
                    light_prominences.append(cand_props["prominences"][best])
                    peak_prominence[pos] = float(cand_props["prominences"][best])
        found = [c for c in light_candidates if c is not None]
        # A genuinely halved-rate rhythm recovers its missed beat at a
        # consistent phase of the gap on every cycle (the pacing/refractory
        # timing that produced it does not change cycle to cycle), whereas a
        # decay-phase noise ripple lands wherever the ripple happens to be,
        # with no consistent phase across gaps. Confirmed on a real, cleanly
        # periodic 1 Hz recording (a 1 Hz paced recording, both
        # channels): a candidate appeared in >50% of gaps purely from noise
        # on the slow Ca2+-transient decay tail, at scattered phases
        # (fraction std ~0.12-0.13) - versus <=0.07 (comfortably under the
        # 0.1 cutoff used here) on every confirmed genuine case (real
        # alternans and the reference recordings of both groups).
        #
        # Phase consistency alone is not sufficient, though: a *fixed*
        # sub-feature of every single beat's own decay (e.g. a small
        # dicrotic-like notch) also recurs at a consistent phase every
        # cycle, and is not a second heartbeat. Confirmed on a real,
        # perfectly periodic spontaneous recording
        # (a spontaneous recording, voltage): such a notch passed the phase
        # check (std 0.083) but its own prominence was only ~14% of the
        # recording's real beats (versus >=28% on every confirmed genuine
        # alternans/partial-alternans case). A missed *beat* should be a
        # substantial fraction of a real beat's own scale, not a small
        # ripple on one; requiring the candidates' typical prominence to be
        # at least a fifth of the primary peaks' own typical prominence
        # rejects the notch case with comfortable margin on both sides
        # without weakening recovery on any confirmed genuine case.
        primary_prominence = float(np.median(peak_props["prominences"])) if len(peak_props["prominences"]) else 0.0
        candidate_prominence = float(np.median(light_prominences)) if light_prominences else 0.0
        amplitude_comparable = primary_prominence > 0 and candidate_prominence / primary_prominence >= 0.2
        phase_consistent = len(gap_fractions) >= 2 and float(np.std(gap_fractions)) <= 0.1
        # A missed beat that is genuinely part of the rhythm's own alternans
        # sits closer to the *previous* beat than the midpoint (refractory
        # timing), while a recurring decay-phase artefact of the previous
        # beat's own downstroke sits past the midpoint, in the second half
        # of the gap, simply because the decay itself takes that long.
        # Confirmed on real recordings on both sides: every genuine
        # alternans/partial-alternans case checked has a mean gap-fraction
        # of 0.42-0.46, while every recurring-decay-artefact case checked
        # (a spontaneous recording,
        # a spontaneous recording and its CV2 pair) has a
        # mean of 0.54-0.62 - a clean split either side of the gap's own
        # midpoint (0.5).
        phase_early = len(gap_fractions) >= 2 and float(np.mean(gap_fractions)) < 0.5
        systematic = (
            median_interval > 0
            and len(intervals) > 0
            and len(found) / len(intervals) >= 0.5
            and phase_consistent
            and amplitude_comparable
            and phase_early
        )
        if systematic:
            extra = found
        else:
            extra = [c for c, gap in zip(heavy_candidates, intervals) if c is not None and gap > 1.6 * median_interval]
        recovered = set(extra)
        if extra:
            peaks = np.sort(np.concatenate([peaks, np.array(extra, dtype=peaks.dtype)]))
    else:
        recovered = set()

    # The MAD-based threshold above is measured over the whole recording (or
    # a local window), so on a recording where genuine beats are sparse and
    # irregular it can still admit a noise bump that happens to sit in an
    # unusually quiet stretch - confirmed on a real spontaneous recording
    # (a spontaneous recording, voltage): 6 of 20 detected "events" had a
    # raw amplitude of 15-25% of the recording's real beats (0.035-0.055 vs
    # 0.18-0.24), too small to be a beat, but with enough local prominence to
    # pass anyway. A single fixed amplitude-ratio floor cannot safely reject
    # these without also risking a genuine small alternans beat elsewhere -
    # confirmed real alternans beats in the development recordings can be
    # a similar fraction (~15%) of their neighbours. What distinguishes this
    # noise case is not the ratio in isolation but that these amplitudes form
    # a distinct low cluster, well separated from the real beats' amplitudes
    # (the biggest jump between consecutive sorted amplitudes is >3x here,
    # versus <1.4x between any two neighbouring real beats). Genuine
    # alternans instead spreads amplitudes fairly continuously between the
    # small and large beats, so this only fires on a real, sharp bimodal
    # split.
    #
    # The cluster is measured on each peak's *prominence*
    # (``peak_prominence``, gathered above from every ``find_peaks`` call
    # that produced a kept peak), not on ``abs(dynamic[peak])``. Confirmed
    # necessary on a real, cleanly periodic spontaneous recording
    # (a spontaneous recording, voltage): several of its genuine noise peaks
    # happen to sit almost exactly on ``dynamic``'s own zero-crossing, so
    # their raw amplitude is coincidentally near zero - far smaller than
    # their prominence (how far the peak stands out from its own local
    # valleys, which is always meaningful and is the same quantity already
    # used for detection). Sorting by raw amplitude let a single such
    # near-zero point create a spurious, huge low-end ratio that ``argmax``
    # locked onto instead of the real (smaller, but still >3x) split
    # further up separating 10 noise peaks from 4 genuine beats; sorting by
    # prominence removes the artefact and finds the real split directly, on
    # both this recording and every other reference/target case checked
    # (recovered peaks included on equal footing - their interval-based
    # justification does not, on its own, make a peak that is small on this
    # scale a genuine beat).
    #
    # Prominence alone is not always enough to *accept* the split it finds,
    # though: prominence has a smaller dynamic range than raw amplitude (a
    # peak's prominence is bounded by its own local valleys, not by how far
    # it sits from the recording's baseline), so the same real split can
    # legitimately measure below the 3x cutoff in prominence while still
    # clearing it easily in raw amplitude. Confirmed on a real spontaneous
    # recording (a spontaneous recording, calcium): the
    # correct split location (prominence's own biggest jump) had a
    # prominence ratio of only 2.9x, but a raw-amplitude ratio of 8x at that
    # same location - a real jump prominence alone under-measured, not a
    # false one. The split *location* still comes from prominence (immune to
    # the zero-crossing artefact above); it is only *accepted* using
    # whichever of the two ratios at that location is larger.
    if len(peaks) >= 3:
        prominences = np.array([peak_prominence.get(int(p), 0.0) for p in peaks])
        amplitudes = np.abs(dynamic[peaks])
        order = np.argsort(prominences)
        sorted_prom = prominences[order]
        sorted_amp = amplitudes[order]
        positive_mask = sorted_prom > 1e-12
        if int(positive_mask.sum()) >= 2:
            pos_idx = np.flatnonzero(positive_mask)
            prom_ratios = sorted_prom[pos_idx][1:] / sorted_prom[pos_idx][:-1]
            amp_ratios = sorted_amp[pos_idx][1:] / np.maximum(sorted_amp[pos_idx][:-1], 1e-12)
            split = int(np.argmax(prom_ratios))
            if max(prom_ratios[split], amp_ratios[split]) >= 3.0:
                # ``order`` is sorted by ascending prominence, so its first
                # ``split + 1`` entries (up to and including the low side of
                # the biggest jump) are exactly the low-amplitude cluster.
                low_rank_indices = order[pos_idx][: split + 1]
                keep = np.ones(len(peaks), dtype=bool)
                for i in low_rank_indices:
                    if peaks[i] not in recovered:
                        keep[i] = False
                peaks = peaks[keep]

    # The smoothing above is heavy enough (see docstring) to shift a
    # candidate peak by several to several dozen ms away from the trace's
    # true local extremum, systematically towards the slow-decay side of an
    # asymmetric beat - confirmed on real paced recordings (e.g.
    # a 2 Hz paced recording) where the reported peak landed
    # consistently after the visible maximum. Each accepted peak is
    # therefore snapped onto the nearest true extremum of the (unsmoothed)
    # detrended signal, in a small window bounded so it can never cross into
    # a neighbouring accepted peak.
    if len(peaks):
        raw_detrended = np.asarray(signal, dtype=float) - baseline
        refine_span = max(1, window_length // 2)
        refined = np.empty_like(peaks)
        for i, p in enumerate(peaks):
            lo = max(0, p - refine_span)
            hi = min(len(raw_detrended), p + refine_span + 1)
            if i > 0:
                lo = max(lo, (peaks[i - 1] + p) // 2 + 1)
            if i < len(peaks) - 1:
                hi = min(hi, (p + peaks[i + 1]) // 2 + 1)
            segment = raw_detrended[lo:hi]
            if not np.isfinite(segment).any():
                refined[i] = p
                continue
            sign = 1.0 if dynamic[p] >= 0 else -1.0
            local_idx = int(np.nanargmax(sign * np.nan_to_num(segment, nan=-np.inf)))
            refined[i] = lo + local_idx
        peaks = refined

    # The paced route replaces the result only within the stimulus train's
    # own span. Confirmed necessary on a real recording
    # (a 2 Hz paced recording, both channels): pacing stops at
    # 9500 ms but the video runs to 11982 ms and the tissue keeps beating -
    # three full-amplitude beats at 10393/10907/11402 ms with no pulse to be
    # assigned to. Letting the per-cycle path own the whole recording
    # silently discarded all three.
    if pulse_times_ms is not None and len(np.asarray(pulse_times_ms)) >= 3:
        paced = _paced_events(signal, dt_ms, pulse_times_ms, shoulder_weight=shoulder_weight,
                              min_concentration=min_concentration)
        if paced is not None:
            accepted, (span_start_ms, span_stop_ms) = paced
            times = peaks.astype(float) * dt_ms
            outside = peaks[(times < span_start_ms) | (times > span_stop_ms)]
            peaks = np.unique(np.concatenate([accepted, outside])).astype(peaks.dtype)
    return peaks


def raw_event_amplitudes(signal: np.ndarray, event_frames: np.ndarray, dt_ms: float, pre_event_ms: float = 100.0, post_event_ms: float = 200.0, trough_lookback_ms: float | None = 300.0, trough_skip_leading_ms: float = 0.0) -> pd.DataFrame:
    """Measure absolute event amplitudes on the unnormalised global trace.

    The search window for "this event's own peak" is anchored on the global
    event frame and extends ``pre_event_ms`` back / ``post_event_ms``
    forward, further capped on *both* sides so it never reaches the
    previous or the following event's own peak (only a small gap before
    either). ``pre_event_ms``/``post_event_ms`` are a physiological
    ceiling, not just a proximity gap: they stop the window well before a
    neighbouring beat's rising/falling edge even when that neighbour itself
    is comfortably far away, so a taller neighbouring beat cannot be picked
    up as "this" event's amplitude. Within that bounded window we prefer
    the first prominent local extremum of |signal - baseline| (this event's
    own deflection, located with ``_locate_own_peak`` on a lightly smoothed
    copy of the window so raw sensor noise is not mistaken for the beat)
    over the window's global maximum, and only fall back to the (already
    bounded) window's global maximum when no discrete local extremum can be
    resolved - this metric has no quality column, so unlike ``apd_table`` it
    always reports a best-effort value rather than leaving the row empty;
    ``peak_resolved`` records which of the two happened, so a caller that
    *does* care can filter on it instead of guessing silently.

    ``baseline_raw``/``diastolic_raw`` (the trough immediately preceding
    this beat's own upstroke - "diastolic", as opposed to ``peak_raw``'s
    "systolic") both come from ``_diastolic_trough`` (shared with
    ``event_landmarks``/``apd_table``, see its docstring) - previously
    ``baseline_raw`` was a *different*, independently-computed median over a
    fixed ``[event-150ms, event-20ms]`` window, kept deliberately distinct
    from ``diastolic_raw``. Confirmed on real 4-5 Hz alternans recordings
    that this was a real bug, not a stylistic difference: with the beat
    window bounded tightly around a short diastolic interval, the fixed
    ``baseline_raw`` regularly sat far from any value the beat's own window
    actually reached - even *above* the small beat's own peak - which biased
    ``deviation`` enough that ``_locate_own_peak`` found no genuine local
    extremum on about half of all beats in both alternans recordings
    checked, and silently fell back to the window edge (offset 0), making
    ``diastolic_raw`` collapse onto ``peak_raw`` (a spurious zero
    peak-to-valley swing) purely as an artefact of the wrong reference
    point. The two columns are therefore now equal by construction;
    ``baseline_raw`` is kept only for backward compatibility with existing
    consumers of this table's column names, not as an independent estimate.
    Trough ties (a flat trough) resolve to the occurrence closest to the
    peak, exactly as ``event_landmarks``' own baseline search does.

    ``trough_lookback_ms`` is forwarded to that shared trough search; see
    ``event_landmarks`` for why a recording with unusually slow upstrokes
    needs it widened (``None`` = bounded only by the previous event's own
    peak, no duration cap).
    """
    rows: list[dict[str, float]] = []
    signal = np.asarray(signal, dtype=float)
    dv_dt, d2v_dt2 = _upstroke_derivatives(signal, dt_ms)
    trough_search_frames = None if trough_lookback_ms is None else max(4, int(round(trough_lookback_ms / dt_ms)))
    trough_floor = int(round(trough_skip_leading_ms / dt_ms)) - 1
    gap_frames = max(1, int(round(20.0 / dt_ms)))
    pre_event_frames = max(2, int(round(pre_event_ms / dt_ms)))
    post_event_frames = max(2, int(round(post_event_ms / dt_ms)))
    for index, event in enumerate(event_frames, 1):
        event = int(event)
        previous_event = int(event_frames[index - 2]) if index > 1 else -1
        next_event = int(event_frames[index]) if index < len(event_frames) else len(signal)
        trough_lower_bound = previous_event if trough_search_frames is None else max(previous_event, event - trough_search_frames - 1)
        trough_lower_bound = max(trough_lower_bound, trough_floor)
        found_trough = _diastolic_trough(signal, event, trough_lower_bound, dt_ms)
        beat_start = max(0, event - pre_event_frames, previous_event + gap_frames)
        beat_stop = min(len(signal), next_event - gap_frames, event + post_event_frames)
        beat_stop = max(beat_stop, beat_start + 1)
        beat = signal[beat_start:beat_stop]
        if found_trough is None or not len(beat) or not np.isfinite(beat).any():
            continue
        diastolic_frame, diastolic_raw, _polarity = found_trough
        deviation = beat - diastolic_raw
        peak_offset, resolved = _locate_own_peak(np.abs(deviation), dt_ms)
        peak_raw = float(beat[peak_offset])
        signed = peak_raw - diastolic_raw
        # Second amplitude reference: the signal where this beat's upstroke
        # begins, rather than at its diastolic trough. Located exactly as
        # ``apd_table`` locates it (steepest rise for activation, steepest
        # upward curvature before that for the onset) so the two tables
        # cannot drift apart in what they call an onset.
        peak_frame = beat_start + peak_offset
        onset_raw, onset_frame = diastolic_raw, diastolic_frame
        if peak_frame > diastolic_frame:
            slope_window = np.diff(signal[diastolic_frame:peak_frame + 1])
            if len(slope_window) and np.isfinite(slope_window).any():
                activation_frame = diastolic_frame + (int(np.nanargmax(slope_window)) if signed > 0 else int(np.nanargmin(slope_window)))
                onset_frame, _onset_tangent_time_ms = _upstroke_onsets(
                    signal, dv_dt, d2v_dt2, diastolic_frame, activation_frame, diastolic_raw, dt_ms,
                    polarity=1.0 if signed > 0 else -1.0,
                )
                onset_raw = float(signal[onset_frame])
        signed_onset = peak_raw - onset_raw
        rows.append({
            "event": index, "event_frame": event, "event_time_ms": event * dt_ms,
            "baseline_raw": diastolic_raw, "peak_raw": peak_raw, "amplitude_raw": abs(signed), "signed_amplitude_raw": signed,
            "diastolic_raw": diastolic_raw, "diastolic_frame": diastolic_frame, "diastolic_time_ms": diastolic_frame * dt_ms,
            "peak_to_valley_raw": signed, "peak_resolved": resolved,
            "onset_raw": onset_raw, "onset_frame": onset_frame, "onset_time_ms": onset_frame * dt_ms,
            "amplitude_raw_onset": abs(signed_onset), "signed_amplitude_raw_onset": signed_onset,
        })
    return pd.DataFrame(rows, columns=[
        "event", "event_frame", "event_time_ms", "baseline_raw", "peak_raw", "amplitude_raw", "signed_amplitude_raw",
        "diastolic_raw", "diastolic_frame", "diastolic_time_ms", "peak_to_valley_raw", "peak_resolved",
        "onset_raw", "onset_frame", "onset_time_ms", "amplitude_raw_onset", "signed_amplitude_raw_onset",
    ])


def event_landmarks(signal: np.ndarray, event_frames: np.ndarray, dt_ms: float, trough_lookback_ms: float | None = 300.0, trough_skip_leading_ms: float = 0.0) -> pd.DataFrame:
    """Locate the local baseline and upstroke associated with each peak event.

    The search window is capped at the *previous* event's own peak, not just
    a fixed 300 ms lookback. There is exactly one true valley between two
    consecutive peaks, and a fixed window wider than the gap between fast
    beats reaches straight past it into the previous cycle - confirmed on
    real 4-5 Hz recordings with amplitude alternans
    (a 4 Hz paced recording and a 4 Hz paced recording,
    both calcium): consecutive peaks are as little as ~150-210 ms apart, well
    inside the 300 ms window, and the previous cycle's own (sometimes
    deeper) trough was being reported as this event's baseline - landing
    *before* the previous event's peak, which is nonsensical for "the trough
    that precedes this activation", and simultaneously leaving the real
    valley between the two peaks completely unmarked. Capping the window at
    the previous peak makes that impossible: whatever minimum is found must
    sit strictly between the two peaks, i.e. exactly the one true valley.

    The trough/baseline search itself is ``_diastolic_trough`` (shared with
    ``raw_event_amplitudes`` and ``apd_table``, see its docstring): the same
    "closest occurrence to the peak" tie-break, now also polarity-aware
    (picks a maximum instead of a minimum for a downward-going beat, judged
    from the local slope right before the peak rather than assumed fixed) -
    a strict generalisation that leaves every real (upward-going) recording
    in the development dataset byte-for-byte unchanged.

    ``trough_lookback_ms`` caps how far back that search may reach from each
    peak, *on top of* the previous-peak bound. The 300 ms default suits the
    beat widths the development dataset normally records, but it is a duration, and a
    slow spontaneous beat whose upstroke alone lasts longer than that has
    its real valley outside the window - the search then returns the lowest
    point it can see, which sits partway up the rising edge, not a trough at
    all. Confirmed on a spontaneous recording and
    a spontaneous recording (both channels, cycle ~1.68 s,
    upstroke ~600-800 ms): all six beats reported a "trough" 0.09-0.18 above
    the real valley, halfway up their own rise, in both channels. Passing
    ``None`` drops the duration cap and leaves only the previous-peak bound,
    which is exactly the definition ``_diastolic_trough`` documents. It is
    opt-in per recording rather
    than the default because widening the window also lets the *first*
    event - which has no previous peak to bound it - reach back into the
    recording's leading-frame filter artifact, which is a real regression on
    11 of the 208 channels checked.

    ``trough_skip_leading_ms`` puts a floor under that window's start, in ms
    from the beginning of the recording. It exists for the same recordings
    that need ``trough_lookback_ms=None``: the preprocessing chain's
    temporal Gaussian filter leaves a downward edge artifact on the first
    one or two frames of most calcium traces (|z| > 3 against the rest of the
    trace on 11 of 208 channels checked, and the sample at frame 0 is the
    lowest of the whole recording on 49 of them), so once the duration cap
    is lifted, the *first* event - which has no previous peak to bound it -
    reports frame 0 as its trough. It defaults to 0 (no floor) because with
    the 300 ms cap in place this only ever affects an event sitting within
    300 ms of t=0, and changing it there would move the event-1 baseline on
    those 49 already-validated channels for no benefit.
    """
    signal = np.asarray(signal, dtype=float)
    search_frames = None if trough_lookback_ms is None else max(4, int(round(trough_lookback_ms / dt_ms)))
    trough_floor = int(round(trough_skip_leading_ms / dt_ms)) - 1
    rows: list[dict[str, float]] = []
    previous_peak: int = -1
    for index, peak in enumerate(event_frames, 1):
        peak = int(peak)
        lower_bound = previous_peak if search_frames is None else max(previous_peak, peak - search_frames - 1)
        lower_bound = max(lower_bound, trough_floor)
        found = _diastolic_trough(signal, peak, lower_bound, dt_ms)
        if found is None:
            previous_peak = peak
            continue
        baseline, _value, _polarity = found
        upstroke = baseline
        if peak > baseline + 1:
            upstroke = baseline + int(np.nanargmax(np.diff(signal[baseline:peak + 1])))
        rows.append({"event": index, "peak_frame": peak, "peak_time_ms": peak * dt_ms, "baseline_frame": baseline, "baseline_time_ms": baseline * dt_ms, "activation_frame": upstroke, "activation_time_ms": upstroke * dt_ms})
        previous_peak = peak
    return pd.DataFrame(rows, columns=["event", "peak_frame", "peak_time_ms", "baseline_frame", "baseline_time_ms", "activation_frame", "activation_time_ms"])


def _decay_tau(signal: np.ndarray, dt_ms: float, peak_frame: int, baseline: float, amplitude: float, repol_stop: int, min_points: int = 4) -> tuple[float, float, int]:
    """Single-exponential decay time constant of a beat's repolarisation.

    Fits ``V(t) - baseline = amplitude * exp(-(t - t_peak) / tau)`` over
    ``[peak_frame, repol_stop)`` - the same repolarisation window
    ``apd_table`` already bounds for its own crossing search, reused as-is
    rather than introducing a second, differently-bounded window for the
    same phase of the beat.

    Solved as a log-linear regression (``ln((V-baseline)/amplitude)`` vs
    ``t - t_peak``, slope = ``-1/tau``) rather than a 3-parameter nonlinear
    fit: with the baseline already known (this beat's own diastolic trough,
    the same one ``apd_table`` uses for amplitude), a 2-parameter fit is
    deterministic and cannot fail to converge, matching how every other
    crossing/extremum in this module is resolved without iterative
    optimisation.

    Confirmed on a real large-alternans recording
    (a 5 Hz paced recording, calcium) that this
    produces a real, physiologically coherent contrast rather than noise:
    large beats fit tau=70-140ms on 12-17 points (R²=0.86-0.98), small
    alternating beats fit tau=10-40ms on only 3-8 points (R² down to
    ~0.69-0.72 at the lowest point counts) - faster decay is exactly what a
    much shorter diastolic interval should produce, not an artefact of the
    method. Returns ``(nan, nan, n_points)`` rather than a number when
    ``n_points`` (samples with ``(V-baseline)`` on the correct side of zero,
    excluding a sign flip caused by noise near full repolarisation) is
    below ``min_points``, or when the fitted slope is not negative (no real
    decay to measure) - both confirmed to occur on the shortest-DI beats in
    that same recording, exactly the beats ``apd_table`` already flags
    ``incomplete_repolarization`` for.
    """
    segment = np.asarray(signal[peak_frame:repol_stop], dtype=float)
    if len(segment) < min_points or not np.isfinite(amplitude) or amplitude == 0:
        return float("nan"), float("nan"), 0
    time_ms = np.arange(len(segment)) * dt_ms
    ratio = (segment - baseline) / amplitude
    valid = np.isfinite(ratio) & (ratio > 0)
    n_points = int(np.count_nonzero(valid))
    if n_points < min_points:
        return float("nan"), float("nan"), n_points
    x = time_ms[valid]
    log_ratio = np.log(ratio[valid])
    design = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(design, log_ratio, rcond=None)[0]
    if not np.isfinite(slope) or slope >= 0:
        return float("nan"), float("nan"), n_points
    tau = -1.0 / slope
    predicted = intercept + slope * x
    ss_total = float(np.sum((log_ratio - np.mean(log_ratio)) ** 2))
    r_squared = 1.0 - float(np.sum((log_ratio - predicted) ** 2)) / ss_total if ss_total > 0 else float("nan")
    return float(tau), r_squared, n_points


def _upstroke_derivatives(signal: np.ndarray, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Forward-difference first and second derivatives, index-aligned to ``signal``.

    Both are stored at the index the difference *starts* from, so
    ``dv_dt[i] = (signal[i+1]-signal[i])/dt_ms`` and ``d2v_dt2[i]`` is the
    change in that quantity beginning at the same frame ``i``. This matches
    the convention ``event_landmarks``/``apd_table`` already use to report
    activation (``np.diff`` over ``[baseline, peak]``, whose ``j``-th element
    is reported as frame ``baseline+j``), so an index found in either array
    refers to the same frame those functions would name. A backward
    difference is equally defensible in isolation but would sit one frame
    later than every activation this module reports.
    """
    signal = np.asarray(signal, dtype=float)
    dv_dt = np.full(len(signal), np.nan)
    if len(signal) >= 2:
        dv_dt[:-1] = np.diff(signal) / dt_ms
    d2v_dt2 = np.full(len(signal), np.nan)
    if len(signal) >= 3:
        d2v_dt2[:-2] = np.diff(dv_dt[:-1]) / dt_ms
    return dv_dt, d2v_dt2


def _upstroke_onsets(signal: np.ndarray, dv_dt: np.ndarray, d2v_dt2: np.ndarray, trough_frame: int, activation_frame: int, baseline: float, dt_ms: float, polarity: float = 1.0, search_start: int | None = None) -> tuple[int, float]:
    """Locate where a beat's upstroke begins, by two independent definitions.

    Returns ``(onset_frame, onset_tangent_time_ms)``:

    - ``onset_frame`` = ``argmax(polarity * d2v_dt2)`` over
      ``[trough_frame, activation_frame]``: the point of steepest upward
      curvature on the way up, which necessarily precedes ``dV/dt``'s own
      maximum (activation is where that curvature crosses zero). This is
      the onset APD/Relaxed Time are measured from.
    - ``onset_tangent_time_ms`` = the tangent line at ``activation_frame``'s
      own slope, extrapolated back to ``baseline``, clamped so it can never
      precede the trough. Reported for comparison only; it is a time, not a
      frame, since the extrapolation lands between samples.

    Neither is a threshold crossing, which would need an arbitrary fraction
    of amplitude or of the noise floor; both are turning points of
    quantities already computed for other reasons.

    A caveat measured on real data, load-bearing for how the *amplitude*
    columns are defined: ``onset_frame`` is a well-conditioned *instant* but
    a poorly-conditioned *level*. On beats with a long diastolic interval
    the trace can already be rising from the trough with no distinct knee,
    leaving ``d2v_dt2`` inside the search window as undifferentiated noise -
    confirmed on a 5 Hz paced recording (calcium,
    event 7), where the five candidate frames scored 0.000176/0.000166/
    0.000165/0.000189/-0.000141 and the argmax landed one frame before
    activation, already past half the upstroke. Amplitude measured from
    that point read 0.242 against 0.494 from the trough (-51%). Smoothing
    does not fix it (the same worst case survives a 50 ms Savitzky-Golay
    window), because the cause is a missing feature, not high-frequency
    noise. A timing error of a few frames is bounded; a level error rescales
    a magnitude, which is why ``apd_table`` reports amplitude from the
    trough *and* from the onset in separate columns rather than silently
    replacing one with the other.
    """
    trough_frame, activation_frame = int(trough_frame), int(activation_frame)
    left = trough_frame if search_start is None else max(trough_frame, int(search_start))
    onset_frame = activation_frame
    if activation_frame > left:
        window = polarity * d2v_dt2[left:activation_frame + 1]
        if np.isfinite(window).any():
            onset_frame = left + int(np.nanargmax(window))
    slope = dv_dt[activation_frame] if activation_frame < len(dv_dt) else np.nan
    onset_tangent_time_ms = float(activation_frame * dt_ms)
    if np.isfinite(slope) and slope != 0:
        onset_tangent_time_ms = activation_frame * dt_ms + (baseline - signal[activation_frame]) / slope
    onset_tangent_time_ms = float(min(max(onset_tangent_time_ms, trough_frame * dt_ms), activation_frame * dt_ms))
    return onset_frame, onset_tangent_time_ms


ONSET_RULES = ("curvature", "rise_fraction")
# What ``apd_table`` does when a beat's own peak lands on the start of its own-peak window (see the
# "Window edge" entry of ``apd_table``'s docstring).
PEAK_WINDOW_EDGE_RULES = ("legacy", "trough_start", "trough_start_relabel", "relabel", "edge_retry",
                          "edge_retry_highest")
# ``edge_retry_highest``: the retried peak is kept only when it is within this fraction of the
# highest |signal - trough| of the retried window (the M1 promotion fraction by default).
EDGE_RETRY_HIGHEST_FRACTION = 0.05


def _rise_fraction_time(signal: np.ndarray, trough_frame: int, peak_frame: int, baseline: float, amplitude: float, fraction: float, dt_ms: float) -> float:
    """M2: sub-frame time at which the rise last crosses ``baseline + fraction * amplitude``.

    Searched backwards from the peak to the trough, so the crossing is the last
    one before the peak; linear interpolation between the two samples that
    bracket the level. NaN when no bracketing pair of finite samples exists.
    """
    level = baseline + fraction * amplitude
    for i in range(int(peak_frame), int(trough_frame), -1):
        a, c = signal[i - 1], signal[i]
        if (amplitude > 0 and a <= level <= c) or (amplitude < 0 and a >= level >= c):
            return float((i - 1 + (level - a) / (c - a if c != a else 1)) * dt_ms)
    return float("nan")


def _continuous_rise_start(signal, left, lower, polarity, dt_ms, noise, margin_samples, slope_noise_sigma):
    """Extend an existing left bound without crossing a trough/previous peak."""
    floor = slope_noise_sigma * np.sqrt(2.0) * max(0.0, noise) / dt_ms
    while left > lower and polarity * (signal[left] - signal[left - 1]) / dt_ms > floor:
        left -= 1
    return max(lower, left - margin_samples)


def _principal_rise_start(
    signal: np.ndarray, trough: int, peak: int, previous_peak: int,
    polarity: float, dt_ms: float, noise: float, low_fraction: float,
    margin_samples: int, extend_continuous: bool, slope_noise_sigma: float,
) -> int:
    """Bound the final excursion, optionally following its continuous rise back.

    Differences must exceed one trace-wide difference-noise deviation; the
    margin cannot cross the diastolic trough or the preceding selected peak.
    """
    if not 0 < low_fraction < 1 or margin_samples < 0 or slope_noise_sigma <= 0:
        raise ValueError("Invalid principal-rise parameters")
    lower = max(int(trough), int(previous_peak) + 1)
    amplitude = polarity * (signal[peak] - signal[trough])
    below = np.flatnonzero(polarity * (signal[trough:peak + 1] - signal[trough]) < low_fraction * amplitude)
    left = max(lower, trough + int(below[-1]) if len(below) else trough)
    if extend_continuous:
        return _continuous_rise_start(signal, left, lower, polarity, dt_ms, noise, margin_samples, slope_noise_sigma)
    return max(lower, left - margin_samples)


def apd_table(
    traces: dict[str, np.ndarray],
    event_frames: np.ndarray,
    dt_ms: float,
    pre_event_ms: float = 100.0,
    post_event_ms: float = 200.0,
    max_apd_search_ms: float = 1200.0,
    turning_noise_sigma: float = 20.0,
    trough_lookback_ms: float | None = 300.0,
    trough_skip_leading_ms: float = 0.0,
    principal_low_fraction: float | None = None,
    principal_margin_samples: int = 1,
    principal_extend_continuous: bool = True,
    principal_slope_noise_sigma: float = 1.0,
    principal_boundary_margin_samples: int = 1,
    principal_reject_pre_rise_peak: bool = True,
    excluded_beats: dict[int, str] | None = None,
    peak_promotion_fraction: float | None = None,
    onset_rule: str = "curvature",
    onset_rise_fraction: float = 0.10,
    trough_polarity: str = "local_slope",
    spike_trough_median_ms: float | None = None,
    spike_trough_amplitude_fraction: float = 0.25,
    spike_trough_noise_sigma: float = 5.0,
    crossing_stops_at_next_trough: bool = False,
    spike_trough_max_width_samples: int | None = None,
    peak_window_edge_rule: str = "legacy",
) -> pd.DataFrame:
    """Measure APD50/75/90 for each trace and global event.

    Every event is anchored on the frame of the corresponding *global*
    optical event (``event_frames``); this same global timestamp is reused
    for every sector trace, so a sector's own peak is only ever searched in
    a bounded window around its global beat, wide enough to absorb a
    propagation delay across the ROI but never wide enough to reach the
    following beat:

    - **Peak window**: ``[event - pre_event_ms, event + post_event_ms]``
      (default 100 ms back / 200 ms forward), additionally capped on *both*
      sides so it never crosses into the previous or the next event's own
      peak (it always stops at least ``baseline_gap`` short of either
      neighbour). ``pre_event_ms``/``post_event_ms`` are a physiological
      ceiling on top of those proximity gaps: even when a neighbouring beat
      is comfortably far away, the window still will not extend far enough
      to catch its rising/falling edge - this matters on a fast rhythm,
      where a margin wide enough to absorb a propagation delay would
      otherwise be wide enough to reach the adjacent beat.
    - **Baseline** (``_diastolic_trough``, shared with ``event_landmarks``
      and ``raw_event_amplitudes`` - see its docstring): the true diastolic
      trough between the previous event and this one, not a
      ``[event-150ms, event-20ms]`` window median. Confirmed on real 4-5 Hz
      alternans recordings that the fixed window is a real bug, not a
      simplification: median true diastolic interval is 75-86 ms in every
      recording checked (uniform and alternating alike, always below the
      150 ms window), so that window routinely sampled the *previous*
      beat's still-decaying tail rather than anything resembling a resting
      plateau - producing sign-inverted amplitude and 71%
      ``incomplete_repolarization`` on one real alternans recording. The
      trough can legitimately sit far from a "resting" level when the
      diastolic interval was short; that elevated value *is* this beat's
      real starting point, not an artefact to smooth away. Reported as
      ``trough_time_ms``/``trough_value`` (the same frame and value used as
      ``amplitude``'s baseline, i.e. ``amplitude = signal[peak] -
      trough_value``), so the point the amplitude was measured from does not
      have to be re-derived by a caller.
    - **Peak selection** (``_locate_own_peak``): within the own-peak window
      (below) we take the *first* prominent local extremum of ``|signal -
      baseline|`` - this beat's own deflection - not simply the tallest
      value in the window. Detection runs on a lightly smoothed copy of the
      window so ordinary sensor noise is not mistaken for a genuine local
      peak; the reported offset is then refined back onto the true
      (unsmoothed) signal in a small neighbourhood around it. If no
      discrete local extremum survives (the window is monotonic all the way
      to its edge) the event is marked ``quality="unresolved_peak"`` and no
      peak/APD is reported; a taller-but-later value is never accepted as a
      fallback, since that is exactly how the neighbouring-beat
      contamination happened before this fix.
    - **Peak promotion** (M1, ``peak_promotion_fraction``; ``None``
      keeps the first prominent peak): when that first peak p sits on the
      upstroke - the window maximum M after it is higher by more than
      ``peak_promotion_fraction * w(M)`` and the window never falls to
      ``principal_low_fraction * w(M)`` (0.15 when that is ``None``) between
      them - the duration peak becomes M (``peak_rule =
      promoted_from_upstroke``, ``peak_promotion_ms = (M - p) * dt``).
      When M is the window's last sample the peak is not promoted
      (``peak_rule = promotion_refused_at_edge``; p is kept).
      Every landmark and metric of this table then uses M. The event
      detector and ``raw_event_amplitudes`` keep their own peak.
    - **Activation** (upstroke/downstroke onset): the frame of steepest
      slope between the own-peak window start and the resolved peak.
      ``di_ms`` (the diastolic interval) is the time from the trough to
      this activation - the real gap this beat actually had to recover in,
      which is the number that explains *why* a given APD level failed to
      resolve far better than a bare NaN does.
    - **Repolarisation search**: from the peak forward, up to the first of
      (a) ``baseline_gap`` before the next event frame, (b) ``peak +
      max_apd_search_ms``, or (c) the first local extremum in the *opposite*
      direction after the peak (i.e. the trough that marks the end of this
      beat's recovery and the start of the next beat's upstroke). Crossing
      times for 25/50/75/90% recovery are only ever searched inside that
      truncated window, so a crossing can never fall on the next beat's
      rising edge. If a fraction never crosses before the window ends, the
      corresponding APD is left as NaN and the row is marked
      ``quality="incomplete_repolarization"`` - confirmed on real data that
      this happens far more than a rare edge case (APD90 resolves in only
      ~52% of beats even in a *uniform*, non-alternating recording, simply
      because the cycle is often too short at 4-5 Hz pacing), so silently
      dropping those rows would censor exactly the short-diastolic-interval
      beats that alternans analysis most needs. ``repolarization_at_next_beat_pct``
      is reported for every resolved beat regardless: the fraction of this
      beat's amplitude already recovered by the time the *next* beat's own
      trough is reached - not ``next_event - baseline_gap`` (close to the
      next beat's own peak, not its trough): confirmed that point sits well
      inside the next beat's own rising edge on a short-DI pair, so it
      measured "how far the next beat had already risen" instead of "how
      far this beat had repolarised" and produced nonsensical values outside
      [0, 100] (as low as -580% on real data). The next beat's own trough is
      already computed (needed to bound this beat's own peak search on the
      right, see above), so reusing it here is exact, not an approximation.
      "It never
      finished repolarising" still carries a number - "it got 62% of the
      way there" - instead of only a censored APD.
    - **Onset** (``onset_time_ms``, ``onset_tangent_time_ms``): two
      competing estimates of when the upstroke actually *begins*, as
      distinct from ``activation_time_ms`` (dV/dt-max, unchanged, still the
      reference for ``di_ms``). ``onset_time_ms`` - the one APD/Relaxed
      Time are actually measured from - is ``argmax(d(dV/dt)/dt)`` (the
      forward-difference second derivative) restricted to
      ``[trough_frame, activation_frame]``: the point of steepest
      curvature on the way up, which necessarily precedes dV/dt's own
      maximum (activation is itself where that curvature crosses zero).
      ``onset_tangent_time_ms`` is kept only for comparison: the tangent
      line at ``activation_time_ms``'s own slope, extrapolated back to the
      trough's value, clamped to never precede the trough itself. Neither
      is a threshold crossing (which would depend on an arbitrary fraction
      of amplitude or noise level, see the module's own reasoning against
      that elsewhere) - both are turning points of quantities already being
      computed.
    - **Duration onset rule** (M2, ``onset_rule``): ``curvature``
      keeps the onset above. ``rise_fraction`` makes ``onset_time_ms`` the
      linear-interpolated time at which the signal, going back from the
      peak, last crosses ``trough_value + onset_rise_fraction * amplitude``
      (sub-frame; 0.10 = rise10). The curvature onset is always reported as
      ``onset_curvature_time_ms`` (equal to ``onset_time_ms`` under
      ``curvature``). Activation, ``onset_tangent_time_ms`` and the
      ``*_onset`` amplitudes stay on the curvature frame. A beat whose rise
      has no bracketing pair of finite samples gets ``quality =
      unresolved_onset`` and no APD.
    - **Trough polarity** (F1, ``trough_polarity``): ``"upward"``
      makes this table's trough the minimum of its window for every beat
      (see ``_diastolic_trough``) and treats a resolved amplitude below
      ``min_amplitude`` *in the upward direction* (zero or negative
      included) as ``low_amplitude``, so no beat is measured as a downward
      beat. ``"local_slope"`` keeps the legacy per-beat slope test and the
      ``|amplitude|`` guard. Only this table reads it; ``event_landmarks``
      and ``raw_event_amplitudes`` (QC SNR, event recovery, rhythm) keep
      the legacy trough.
    - **Spike-trough guard** (F2, ``spike_trough_median_ms``; ``None``
      = off): a trough that is a sharp V is replaced by the running-median
      minimum before the artefact (see ``_diastolic_trough``), with this
      sector's own high-frequency noise. Only this table reads it. When it
      fires, the own-peak window starts after the replaced artefact frame
      (F2b): otherwise the artefact, now to the right of the
      trough, was the first prominent |signal - trough| excursion and a real
      AP became ``low_amplitude`` (confirmed on visual review).
    - **Crossing ceiling** (F3, ``crossing_stops_at_next_trough``):
      every APD/CTD crossing is searched only up to and including the next
      beat's trough frame (as this table's troughs define it, F1/F2
      included), on top of the bounds above. A level not reached by then is
      NaN with ``incomplete_repolarization``. The tau window, the turning
      point and ``repolarization_at_next_beat_pct`` are unchanged; the last
      beat has no next trough and is unchanged. Without it a crossing could
      land on the next beat's stimulus spike (mechanism a2).
    - **Window edge** (``peak_window_edge_rule``): what happens when the
      selected peak lands on the window start (offset 0). This occurs at
      coarse frame periods when the beat's top is flat or double-topped
      and the event sits on a later sample of it: the start
      ``event - pre_event`` then falls on the earlier top. ``"legacy"``
      rejects the beat as ``low_amplitude`` whatever its amplitude.
      ``"trough_start"`` drops the ``event - pre_event`` bound for every
      beat (the window starts at the beat's own trough, still bounded by
      the previous event and the F2b artefact). ``"trough_start_relabel"``
      is the same and reports a peak still at the start as
      ``unresolved_peak``. ``"relabel"`` keeps the window and only reports
      that case as ``unresolved_peak``. ``"edge_retry"`` keeps the window
      for every beat and, only when the peak is at a start that
      ``event - pre_event`` set, selects the peak again (own peak and M1
      promotion) on the window ``"trough_start"`` would use; a peak still at
      the start is reported as ``unresolved_peak``. ``"edge_retry_highest"``
      is ``"edge_retry"`` but keeps the retried peak only when it is the
      highest point of the retried window (within
      ``EDGE_RETRY_HIGHEST_FRACTION`` of its amplitude); otherwise the beat
      is ``unresolved_peak``. Without that check the retry can pick a noise
      bump just after the trough, well before a beat's real rise (seen once
      in the main study). A genuinely small amplitude stays
      ``low_amplitude`` under every rule.
    - **APD vs Relaxed Time**: ``apd25/50/75/90_ms`` are measured from
      ``onset_time_ms`` (not ``activation_time_ms`` - a deliberate change
      from an earlier version of this function). ``relaxed_time25/50/75/90_ms``
      use the *same* recovery crossings, just measured from ``peak_time_ms``
      instead - so the two are directly comparable per beat without
      recomputing anything: ``apd_x - relaxed_time_x`` is exactly
      ``peak_time_ms - onset_time_ms`` for every resolved beat.
    - **Amplitudes** (four columns, two references x two directions).
      ``amplitude_1`` is peak minus *this* beat's own preceding trough -
      the same number as ``amplitude``, which is kept as an alias because
      existing consumers already read that name. ``amplitude_2``
      is peak minus the *following* beat's own trough (``next_trough``,
      already computed to bound this beat's own peak search): a second
      estimate that does not depend on how well *this* beat repolarised,
      which matters exactly on the short-DI beats where ``amplitude_1``'s
      own trough is elevated by incomplete recovery from the beat before.
      Measured on a real large-alternans pair
      (a 5 Hz paced recording, calcium, events 1-2),
      the small beat reads ``amplitude_1=0.080`` but ``amplitude_2=0.286``:
      the two are not redundant, and which one answers "how big was this
      beat" is a question about the tissue, not about the code.

      ``amplitude_1_onset``/``amplitude_2_onset`` are the same two
      quantities measured from the signal *at the onset frame* instead of
      at the trough. They are reported alongside, never instead: see
      ``_upstroke_onsets`` for the measurement showing the onset is a
      well-conditioned instant but a poorly-conditioned level (worst case
      -51% against the trough-referenced amplitude on real data, unfixable
      by smoothing). Callers comparing amplitudes across beats should know
      which of the two conventions they are using and why.
    - **Tau** (``tau_ms``, ``tau_r2``, ``tau_n_points``, see
      ``_decay_tau``): a single-exponential decay time constant fit over
      the same repolarisation window as the APD crossing search, reported
      with its own R² and point count so a caller can filter out
      low-confidence fits rather than trust every number silently.

    Both positive and negative optical signal polarity are handled
    automatically (sign of ``amplitude = signal[peak] - baseline``).

    ``trough_lookback_ms`` is forwarded to that shared trough search; see
    ``event_landmarks`` for why a recording with unusually slow upstrokes
    needs it widened (``None`` = bounded only by the previous event's own
    peak, no duration cap).
    """
    if onset_rule not in ONSET_RULES:
        raise ValueError(f"onset_rule must be one of {ONSET_RULES}")
    if not 0 < onset_rise_fraction < 1:
        raise ValueError("onset_rise_fraction must lie in (0, 1)")
    if trough_polarity not in TROUGH_POLARITY_RULES:
        raise ValueError(f"trough_polarity must be one of {TROUGH_POLARITY_RULES}")
    if peak_window_edge_rule not in PEAK_WINDOW_EDGE_RULES:
        raise ValueError(f"peak_window_edge_rule must be one of {PEAK_WINDOW_EDGE_RULES}")
    window_from_trough = peak_window_edge_rule in ("trough_start", "trough_start_relabel")
    edge_retry = peak_window_edge_rule in ("edge_retry", "edge_retry_highest")
    retry_needs_highest = peak_window_edge_rule == "edge_retry_highest"
    edge_relabel = peak_window_edge_rule in ("trough_start_relabel", "relabel", "edge_retry", "edge_retry_highest")
    upward_only = trough_polarity == "upward"
    if spike_trough_median_ms is not None and not (spike_trough_median_ms > 0 and spike_trough_amplitude_fraction >= 0
                                                   and spike_trough_noise_sigma >= 0):
        raise ValueError("Invalid spike-trough parameters")
    if spike_trough_max_width_samples is not None and int(spike_trough_max_width_samples) < 1:
        raise ValueError("spike_trough_max_width_samples must be at least 1")
    spike_guard = None if spike_trough_median_ms is None else (
        float(spike_trough_median_ms), float(spike_trough_amplitude_fraction), float(spike_trough_noise_sigma),
        None if spike_trough_max_width_samples is None else int(spike_trough_max_width_samples))
    columns = [
        "sector", "event", "event_frame", "event_time_ms", "activation_time_ms", "onset_time_ms", "onset_tangent_time_ms",
        "onset_curvature_time_ms",
        "trough_time_ms", "trough_value", "peak_time_ms", "amplitude", "amplitude_1", "amplitude_2", "amplitude_1_onset", "amplitude_2_onset", "di_ms",
        "apd25_ms", "apd50_ms", "apd75_ms", "apd90_ms",
        "relaxed_time25_ms", "relaxed_time50_ms", "relaxed_time75_ms", "relaxed_time90_ms",
        "tau_ms", "tau_r2", "tau_n_points",
        "repolarization_at_next_beat_pct", "quality", "policy_applied",
        "peak_rule", "peak_promotion_ms",
    ]
    promotion_low_fraction = 0.15 if principal_low_fraction is None else float(principal_low_fraction)
    rows: list[dict[str, Any]] = []
    trough_search_frames = None if trough_lookback_ms is None else max(4, int(round(trough_lookback_ms / dt_ms)))
    trough_floor = int(round(trough_skip_leading_ms / dt_ms)) - 1
    baseline_gap = max(1, int(round(20 / dt_ms)))
    pre_event = max(2, int(round(pre_event_ms / dt_ms)))
    post_event = max(2, int(round(post_event_ms / dt_ms)))
    max_apd_search = max(2, int(round(max_apd_search_ms / dt_ms)))
    min_amplitude = 0.01
    for sector, signal in traces.items():
        signal = np.asarray(signal, dtype=float)
        # This sector's own high-frequency noise, measured once: the
        # repolarisation window below is closed at the first "turning point"
        # after the peak, and what counts as a turning point has to be
        # judged against the noise of this trace, not only against the size
        # of the beat. See the comment at ``turning_prominence``.
        sector_noise = _high_frequency_noise(signal)
        if not np.isfinite(sector_noise) or sector_noise <= 0:
            sector_noise = 0.0
        # Computed once per sector, not per beat: every beat's onset search
        # reads the same two arrays, and re-differencing a whole trace per
        # event would be quadratic for no benefit.
        dv_dt, d2v_dt2 = _upstroke_derivatives(signal, dt_ms)
        # Every beat's own diastolic trough is needed twice: once as this
        # beat's own baseline, and once as a boundary for its *previous*
        # neighbour's own-peak search. The second use matters on its own,
        # confirmed on a real alternans recording
        # (a 5 Hz paced recording, calcium): between
        # a small beat and the next (large) event two detections away, the
        # gap can reach ~250 ms - comfortably inside the ``post_event_ms``
        # physiological ceiling (200 ms default) even though it is not this
        # small beat's own cycle, so the own-peak window reached straight
        # into the next beat's rising edge and ``_locate_own_peak`` resolved
        # a "peak" that was really the neighbour's, negative amplitude and
        # all. ``next_event - baseline_gap`` alone does not catch this: it
        # only bounds against the *following detected event*, which after
        # alternans recovery can be a full cycle away. The following beat's
        # own trough is the one boundary that is always correct regardless
        # of how far its own peak sits, so both troughs are computed once
        # per sector, up front, rather than the previous event-by-event
        # search that only ever looked backward.
        previous_frame = -1
        troughs: list[tuple[int, float, float] | None] = []
        artefact_frames: dict[int, int] = {}
        for candidate in event_frames:
            candidate = int(candidate)
            lower_bound = previous_frame if trough_search_frames is None else max(previous_frame, candidate - trough_search_frames - 1)
            lower_bound = max(lower_bound, trough_floor)
            troughs.append(_diastolic_trough(signal, candidate, lower_bound, dt_ms, polarity_rule=trough_polarity,
                                             spike_guard=spike_guard, noise=sector_noise, artefacts=artefact_frames))
            previous_frame = candidate
        # Pass 2: resolve every beat's own peak/activation/onset up front.
        # The metrics loop below needs not only this beat's landmarks but the
        # *next* beat's onset (for ``amplitude_2_onset``), so - exactly as
        # with the troughs above - they are resolved once, in order, rather
        # than re-derived from scratch each time a neighbour is needed.
        def _resolve_beat(event_index: int, previous_peak: int) -> dict[str, Any]:
            event = int(event_frames[event_index - 1])
            previous_event = int(event_frames[event_index - 2]) if event_index > 1 else -1
            next_event = int(event_frames[event_index]) if event_index < len(event_frames) else len(signal)
            found_trough = troughs[event_index - 1]
            if found_trough is None:
                return {"quality": "insufficient_window"}
            trough_frame, baseline, _polarity = found_trough
            # Own-peak window: bounded on both sides by a physiological
            # margin, by a small gap before the neighbouring event's own
            # peak, AND by this beat's own trough on the left / the next
            # beat's own trough on the right - whichever bound is tightest.
            # The troughs matter on their own, not just as a backstop:
            # confirmed on a real alternans recording
            # (a 5 Hz paced recording, calcium) that
            # ``pre_event``/``post_event``/``next_event`` alone let the
            # window start *before* this beat's own trough - still inside
            # the previous beat's decay tail - because the previous beat was
            # large enough that its tail had not reached this beat's trough
            # value yet even 100 ms back. ``_locate_own_peak`` then latched
            # onto that tail (the tallest deviation in the window, but not a
            # real turning point) as a false "resolved" peak. Capping start
            # at this beat's own trough makes that impossible: nothing
            # before the point this beat actually started rising from can
            # ever be mistaken for part of its own deflection.
            # ``trough_start`` bound: the same window without the
            # ``event - pre_event`` ceiling (see "Window edge" above).
            trough_start = max(1, previous_event + baseline_gap, trough_frame)
            if event in artefact_frames:
                trough_start = max(trough_start, artefact_frames[event] + 1)
            start = max(trough_start, event - pre_event) if not window_from_trough else trough_start
            peak_stop = min(len(signal), event + post_event, next_event - baseline_gap)
            next_trough = troughs[event_index] if event_index < len(troughs) else None
            if next_trough is not None:
                peak_stop = min(peak_stop, next_trough[0] + 1)
            if peak_stop <= start + 4:
                return {"quality": "insufficient_window"}
            beat = signal[start:peak_stop]
            if not np.isfinite(beat).any():
                return {"quality": "missing_signal"}

            def _select_peak(window: np.ndarray) -> tuple[int | None, str, float]:
                offset, resolved = _locate_own_peak(np.abs(window - baseline), dt_ms)
                if not resolved:
                    return None, "first_prominent_peak", np.nan
                rule, promotion_ms = "first_prominent_peak", np.nan
                if peak_promotion_fraction is not None:
                    promoted, rule = _promote_upstroke_peak(
                        np.abs(window - baseline), offset, float(peak_promotion_fraction), promotion_low_fraction,
                    )
                    if promoted != offset:
                        promotion_ms = (promoted - offset) * dt_ms
                        offset = promoted
                return offset, rule, promotion_ms

            offset, peak_rule, peak_promotion_ms = _select_peak(beat)
            if offset is None:
                # The window never turns over: we cannot tell this event's
                # own peak apart from whatever lies at the window edge, so
                # we refuse to guess rather than risk attributing a
                # neighbouring beat's rise to this event.
                return {"quality": "unresolved_peak"}
            if edge_retry and offset == 0 and start > trough_start and peak_stop > trough_start + 4:
                # The peak sits on a start that ``event - pre_event`` set:
                # select it again on the window that starts at the trough.
                retry_beat = signal[trough_start:peak_stop]
                retry_offset, retry_rule, retry_promotion_ms = _select_peak(retry_beat)
                if retry_offset is not None and retry_needs_highest:
                    deviation = np.abs(retry_beat - baseline)
                    highest = float(np.nanmax(deviation))
                    if not deviation[retry_offset] >= (1.0 - EDGE_RETRY_HIGHEST_FRACTION) * highest:
                        retry_offset = None
                if retry_offset is not None:
                    start, beat = trough_start, retry_beat
                    offset, peak_rule, peak_promotion_ms = retry_offset, retry_rule, retry_promotion_ms
            peak_fields = {"peak_rule": peak_rule, "peak_promotion_ms": peak_promotion_ms}
            peak = start + offset
            amplitude = float(signal[peak] - baseline)
            too_small = amplitude < min_amplitude if upward_only else abs(amplitude) < min_amplitude
            if not np.isfinite(amplitude) or too_small or peak <= start:
                quality = "low_amplitude"
                if edge_relabel and np.isfinite(amplitude) and not too_small:
                    # Normal amplitude, but the peak is on the window start:
                    # the own peak cannot be told from the window edge.
                    quality = "unresolved_peak"
                return {"quality": quality, "amplitude": amplitude, "trough_frame": trough_frame,
                        "baseline": baseline, **peak_fields}
            derivative = np.diff(signal[start:peak + 1])
            activation = start + (int(np.nanargmax(derivative)) if amplitude > 0 else int(np.nanargmin(derivative)))
            legacy_activation = activation
            polarity = 1.0 if amplitude > 0 else -1.0
            legacy_onset, legacy_tangent = _upstroke_onsets(
                signal, dv_dt, d2v_dt2, trough_frame, activation, baseline, dt_ms, polarity=polarity,
            )
            diagnostic = {"trough_frame": trough_frame, "baseline": baseline, "peak": peak,
                          "legacy_onset_frame": legacy_onset, "policy_applied": True, **peak_fields}
            if event_index in (excluded_beats or {}):
                return {**diagnostic, "quality": excluded_beats[event_index]}
            search_start = start
            if principal_low_fraction is not None:
                dominant = start + int(np.nanargmax(polarity * beat))
                if principal_reject_pre_rise_peak and dominant != peak:
                    dominant_start = _principal_rise_start(
                        signal, trough_frame, dominant, previous_peak, polarity, dt_ms,
                        sector_noise, principal_low_fraction, 0, False, principal_slope_noise_sigma,
                    )
                    if peak < dominant_start:
                        return {**diagnostic, "quality": "selected_peak_before_principal_rise"}
                if principal_extend_continuous and activation <= start + principal_boundary_margin_samples:
                    search_start = _continuous_rise_start(
                        signal, start, max(trough_frame, previous_peak + 1), polarity, dt_ms,
                        sector_noise, principal_margin_samples, principal_slope_noise_sigma,
                    )
            derivative = np.diff(signal[search_start:peak + 1])
            activation = search_start + (int(np.nanargmax(derivative)) if amplitude > 0 else int(np.nanargmin(derivative)))
            onset_frame, onset_tangent_time_ms = _upstroke_onsets(
                signal, dv_dt, d2v_dt2, trough_frame, activation, baseline, dt_ms,
                polarity=1.0 if amplitude > 0 else -1.0,
            )
            return {
                "quality": "ok", "next_event": next_event, "trough_frame": trough_frame,
                "baseline": baseline, "peak": peak, "amplitude": amplitude,
                "activation": activation, "onset_frame": onset_frame,
                "onset_tangent_time_ms": onset_tangent_time_ms, "next_trough": next_trough,
                "legacy_onset_frame": legacy_onset,
                "policy_applied": activation != legacy_activation or onset_frame != legacy_onset or onset_tangent_time_ms != legacy_tangent,
                **peak_fields,
            }

        beats = []
        for index in range(1, len(event_frames) + 1):
            previous_peak = int(beats[-1].get("peak", event_frames[index - 2])) if beats else -1
            beat = _resolve_beat(index, previous_peak)
            if index in (excluded_beats or {}):
                beat["quality"] = excluded_beats[index]
                beat["policy_applied"] = True
                beat.pop("amplitude", None)
            beats.append(beat)

        for event_index, event in enumerate(event_frames, 1):
            event = int(event)
            record: dict[str, Any] = {
                "sector": sector, "event": event_index, "event_frame": event, "event_time_ms": event * dt_ms,
                "activation_time_ms": np.nan, "onset_time_ms": np.nan, "onset_tangent_time_ms": np.nan,
                "onset_curvature_time_ms": np.nan,
                "trough_time_ms": np.nan, "trough_value": np.nan,
                "peak_time_ms": np.nan, "amplitude": np.nan, "amplitude_1": np.nan, "amplitude_2": np.nan,
                "amplitude_1_onset": np.nan, "amplitude_2_onset": np.nan, "di_ms": np.nan,
                "apd25_ms": np.nan, "apd50_ms": np.nan, "apd75_ms": np.nan, "apd90_ms": np.nan,
                "relaxed_time25_ms": np.nan, "relaxed_time50_ms": np.nan, "relaxed_time75_ms": np.nan, "relaxed_time90_ms": np.nan,
                "tau_ms": np.nan, "tau_r2": np.nan, "tau_n_points": 0,
                "repolarization_at_next_beat_pct": np.nan, "quality": "ok",
            }
            resolved_beat = beats[event_index - 1]
            record["policy_applied"] = resolved_beat.get("policy_applied", False)
            record["peak_rule"] = resolved_beat.get("peak_rule", "")
            record["peak_promotion_ms"] = resolved_beat.get("peak_promotion_ms", np.nan)
            if resolved_beat["quality"] != "ok":
                record["quality"] = resolved_beat["quality"]
                if "amplitude" in resolved_beat:
                    record["amplitude"] = record["amplitude_1"] = resolved_beat["amplitude"]
                if "trough_frame" in resolved_beat:
                    record["trough_time_ms"] = resolved_beat["trough_frame"] * dt_ms
                    record["trough_value"] = resolved_beat["baseline"]
                if "peak" in resolved_beat:
                    record["peak_time_ms"] = resolved_beat["peak"] * dt_ms
                rows.append(record); continue
            trough_frame = resolved_beat["trough_frame"]
            baseline = resolved_beat["baseline"]
            peak = resolved_beat["peak"]
            amplitude = resolved_beat["amplitude"]
            activation = resolved_beat["activation"]
            onset_frame = resolved_beat["onset_frame"]
            next_trough = resolved_beat["next_trough"]
            next_event = resolved_beat["next_event"]

            record["amplitude"] = record["amplitude_1"] = amplitude
            record["activation_time_ms"] = activation * dt_ms
            onset_time_ms = onset_frame * dt_ms
            record["onset_curvature_time_ms"] = onset_time_ms
            if onset_rule == "rise_fraction":
                onset_time_ms = _rise_fraction_time(signal, trough_frame, peak, baseline, amplitude, onset_rise_fraction, dt_ms)
            record["onset_time_ms"] = onset_time_ms
            record["onset_tangent_time_ms"] = resolved_beat["onset_tangent_time_ms"]
            record["trough_time_ms"] = trough_frame * dt_ms
            record["trough_value"] = baseline
            record["peak_time_ms"] = peak * dt_ms
            record["di_ms"] = (activation - trough_frame) * dt_ms
            record["amplitude_1_onset"] = float(signal[peak] - signal[onset_frame])
            if next_trough is not None and np.isfinite(next_trough[1]):
                record["amplitude_2"] = float(signal[peak] - next_trough[1])
            next_beat = beats[event_index] if event_index < len(beats) else None
            if next_beat is not None:
                # Unaffected rows retain their original neighbour context,
                # including when the next beat is now withheld.
                next_onset = (next_beat.get("legacy_onset_frame") if not record["policy_applied"]
                              else next_beat.get("onset_frame"))
                if next_onset is not None:
                    record["amplitude_2_onset"] = float(signal[peak] - signal[next_onset])
            # Repolarisation ceiling: never cross into the next event's own
            # peak or beyond the physiological search limit, and stop at the
            # first turning point after the peak (the trough marking the
            # start of the next beat's upstroke), whichever comes first.
            #
            # ``max_apd_search_ms`` is 1200 rather than 600 because 600 ms is
            # a fixed duration in a dataset whose cycle lengths span 200 ms to
            # 1.7 s, and on the slow spontaneous recordings it cut the search
            # before the beat had finished. Confirmed on
            # a spontaneous recording (calcium, cycle 1679 ms): the
            # true 90% crossings sit 477-1079 ms after their peak, so only the
            # one beat at 477 ms resolved and the other four were reported as
            # never repolarising, on a channel where the trace plainly shows
            # them doing so. The bound that carries the physiology is
            # ``next_event - baseline_gap`` - the search can never reach the
            # next beat - and that one is unchanged; this cap only stops the
            # search wandering when the next event is far away. Raising it
            # adds 37 measurements across the 4724 beats and removes none;
            # past ~1200 ms nothing further is found, because the next-event
            # bound has taken over everywhere.
            repol_ceiling = min(len(signal), next_event - baseline_gap, peak + max_apd_search)
            post_peak = signal[peak:repol_ceiling]
            repol_stop = repol_ceiling
            if len(post_peak) > 2:
                turning_source = -post_peak if amplitude > 0 else post_peak
                # Two floors, not one. 5% of the beat's own amplitude keeps
                # the window from closing on a ripple riding a large beat;
                # ``turning_noise_sigma`` times the trace's own
                # high-frequency noise keeps it from closing on the noise
                # itself. The amplitude term alone is blind to how noisy the
                # channel is, and on the development dataset that is what decided
                # whether a beat got an APD at all: on
                # a spontaneous recording (calcium) the beats
                # repolarise cleanly and the true 25% crossing sits 40-126 ms
                # after the peak, but 5% of a 0.41-0.57 amplitude is only
                # 4.4-6.1x that channel's noise, so a noise dip closed the
                # search window after 18-123 ms and 9 of its 10 beats
                # reported no APD25 at all. The same threshold on its voltage
                # partner is 18x the noise and every beat resolves - so what
                # was really being measured was the noise level of the
                # channel.
                #
                # 20 sigma rather than something smaller because the dips are
                # not single samples: measured on that same channel, the first
                # dip after each peak reaches 9-13x the noise, so a 10x floor
                # still closed the window early on 4 of its 10 beats. 20x
                # clears them with margin while staying far below a real
                # beat - in the noisiest channels it is ~0.09 against
                # amplitudes of 0.45, and in clean channels (voltage, noise
                # 0.0012) it lands at 0.024 against the 0.021 the amplitude
                # term already asks for, so it barely binds there. The window
                # cannot run away either way: ``repol_ceiling`` still stops it
                # at the next event, so this threshold only decides how early
                # it closes, never how late.
                #
                # Measured across the 4724 beats of the 104 reviewed
                # recordings: APD25 goes from 90% to 99% resolved, APD50 from
                # 83% to 97%, APD75 from 72% to 88% and APD90 from 62% to
                # 77%, adding 4708 measurements and losing none, with every
                # already-resolved value unchanged and monotonicity, sign and
                # no-overlap-with-the-next-beat all still holding on the full
                # set. The gain lands where it was missing: calcium, whose
                # noisiest group sits at a median SNR of 62 against 143-149 for
                # every other signal/group combination.
                turning_prominence = max(1e-9, 0.05 * abs(amplitude), turning_noise_sigma * sector_noise)
                turning_points, _ = find_peaks(np.nan_to_num(turning_source, nan=-np.inf), prominence=turning_prominence)
                if len(turning_points):
                    repol_stop = peak + int(turning_points[0]) + 1
            # One crossing search, two reported durations: APD is measured
            # from the onset, Relaxed Time from the peak. They share the same
            # crossing by construction, so ``apd_x - relaxed_time_x`` is
            # exactly ``peak_time_ms - onset_time_ms`` on every resolved beat
            # - a difference that stays a property of the beat rather than of
            # two independently-searched windows.
            peak_time_ms = peak * dt_ms
            crossing_stop = repol_stop
            if crossing_stops_at_next_trough and next_trough is not None:
                crossing_stop = min(repol_stop, int(next_trough[0]) + 1)
            targets = {"25": .75, "50": .50, "75": .25, "90": .10}
            for level, fraction in targets.items():
                target = baseline + amplitude * fraction
                values = signal[peak:crossing_stop]
                crossing = None
                for offset in range(len(values) - 1):
                    first, second = values[offset], values[offset + 1]
                    if not np.isfinite(first) or not np.isfinite(second):
                        continue
                    crossed = (first >= target >= second) if amplitude > 0 else (first <= target <= second)
                    if crossed:
                        ratio = 0.0 if second == first else float((target - first) / (second - first))
                        crossing = peak + offset + ratio
                        break
                if crossing is None:
                    record["quality"] = "incomplete_repolarization"
                else:
                    crossing_time_ms = crossing * dt_ms
                    record[f"apd{level}_ms"] = crossing_time_ms - onset_time_ms
                    record[f"relaxed_time{level}_ms"] = crossing_time_ms - peak_time_ms
            tau_ms, tau_r2, tau_n_points = _decay_tau(signal, dt_ms, peak, baseline, amplitude, repol_stop)
            record["tau_ms"], record["tau_r2"], record["tau_n_points"] = tau_ms, tau_r2, tau_n_points
            # Reported regardless of whether every level above resolved -
            # this is what lets a beat that never reached 90% repolarised
            # still contribute a number instead of only a censored NaN.
            if next_trough is not None:
                next_trough_frame, next_trough_value, _next_polarity = next_trough
                if next_trough_frame > peak and np.isfinite(next_trough_value):
                    record["repolarization_at_next_beat_pct"] = float((signal[peak] - next_trough_value) / amplitude * 100.0)
            if not np.isfinite(onset_time_ms) and record["quality"] == "ok":
                record["quality"] = "unresolved_onset"
            rows.append(record)
    return pd.DataFrame(rows, columns=columns)


# Alternans-ratio cut points. Kept at 0.15/0.5 after re-running the full
# batch calibration on the onset-referenced amplitude that
# ``classify_alternans`` now uses (214 traces, 107 experiments).
# Changing the amplitude
# basis does change the ratio these cut points have to separate, so they
# were re-derived rather than assumed - the measurement is what says to keep
# them:
#
#   - Same-quantile equivalents on the new distribution land at 0.143 and
#     0.506. Adopting those instead moves 2 channels out of 214, which is
#     below the precision the quantile estimate itself carries; the round
#     numbers are the honest reading.
#   - The confirmed large-alternans anchor
#     (a 5 Hz paced recording, calcium) stays
#     ``large_alternans``: ALT 0.731 on the trough basis, 0.721 on the onset
#     basis.
#   - Alternans still grows with pacing rate about as strongly as before
#     (Spearman rho +0.573 onset vs +0.616 trough, both p < 1e-15, n=166
#     paced channels), so the new basis preserves the restitution gradient
#     the cut points are placed against.
#
# 15 of 214 channels change class between the two bases, 10 of them
# spontaneous recordings with a median of 3 alternans pairs - the low-
# ``n_pairs`` regime this module already warns is noisy, not a threshold
# problem.
SMALL_ALTERNANS_THRESHOLD = 0.15
LARGE_ALTERNANS_THRESHOLD = 0.5
# A phase reversal is accepted only after this many consecutive beats that
# alternate in the opposite phase (2.5 cycles); shorter runs are noise.
PHASE_REVERSAL_MIN_RUN = 5
ALTERNATION_CONSISTENCY_MIN = 0.80


def _alternans_parity(event_times_ms: np.ndarray, pulse_times_ms: np.ndarray | None) -> tuple[np.ndarray, str]:
    """Assign each event to one of two alternating groups.

    When a stimulus pulse train has one response per cycle, parity is anchored to *pulse*
    index (``round((event_time - first_pulse) / period) % 2``), not to
    plain event order: on a paced recording the physiological phase that
    produces alternans is tied to which pulse a beat answers, not to how
    many events happened to be detected before it. This matters in
    practice, not just in principle - a single missed beat in a partially
    unresolved recording would otherwise silently shift every later event's
    parity, corrupting the odd/even grouping for the rest of the trace.
    With no pulse train (spontaneous recordings), plain alternating event
    order is the only signal available; the return value's second element
    records which convention was actually used, so a caller comparing
    across many channels can tell paced from spontaneous classifications
    apart.
    """
    if pulse_times_ms is not None:
        pulses = np.sort(np.asarray(pulse_times_ms, dtype=float))
        pulses = pulses[np.isfinite(pulses)]
        if len(pulses) >= 3:
            period = float(np.median(np.diff(pulses)))
            if np.isfinite(period) and period > 0:
                # Pulse parity only has physiological meaning for roughly
                # one captured response per pulse.  With two responses per
                # cycle, pulse parity puts both consecutive beats in the
                # same group; with 2:1 capture it puts every surviving beat
                # in one group.  In both cases alternans is explicitly a
                # beat-to-beat pattern, so retain consecutive beat parity.
                duration = pulses[-1] - pulses[0]
                expected_cycles = duration / period + 1.0
                capture_ratio = len(event_times_ms) / expected_cycles if expected_cycles > 0 else np.nan
                if np.isfinite(capture_ratio) and not (0.75 <= capture_ratio <= 1.25):
                    source = "event_order_multi_response" if capture_ratio > 1.25 else "event_order_sparse_capture"
                    return (np.arange(len(event_times_ms)) % 2).astype(int), source
                # The response's own latency is subtracted before the beat
                # is assigned to a cycle. Rounding the raw phase assumes the
                # peak sits near its pulse, and when the latency happens to
                # be near half a period the rounding boundary falls right
                # between the two beats of an alternans pair: the large beat
                # rounds up and the small one rounds down, both land on the
                # same index, and the two groups collapse into one.
                # Confirmed on a 3 Hz paced recording (calcium, 3 Hz,
                # 18 beats alternating cleanly 1:1): the raw phase produced
                # indices -1,0,2,2,4,4,6,6,... - 17 beats in one group, one
                # in the other, zero pairs, and the recording came back
                # ``insufficient_data`` while its voltage partner, whose latency
                # happens to fall elsewhere in the cycle, classified as
                # ``large_alternans`` from the same 18 beats.
                #
                # The latency is the circular mean of the beats' own
                # fractional phase, so subtracting it centres them in their
                # bin and puts the rounding boundary in the gap between
                # cycles where nothing sits. Measured on the 164 channels of
                # the development dataset with 1:1 capture, where parity must alternate
                # beat by beat: the raw phase gets it right on 124, the
                # latency-corrected phase on 150, and it does not break a
                # single channel the raw phase already had right.
                phase = (event_times_ms - pulses[0]) / period
                fraction = phase - np.floor(phase)
                latency = float(np.angle(np.mean(np.exp(2j * np.pi * fraction))) / (2 * np.pi)) % 1.0
                pulse_index = np.round(phase - latency).astype(int)
                return (pulse_index % 2).astype(int), "pulse_phase"
    return (np.arange(len(event_times_ms)) % 2).astype(int), "event_order"


def _reanchor_parity_at_phase_reversals(amplitudes: np.ndarray, parity: np.ndarray, min_run: int) -> tuple[np.ndarray, int]:
    """Flip the parity groups after each sustained phase reversal of the alternation.

    The parity from ``_alternans_parity`` is fixed for the whole window, so
    when the large and the small beat swap places half-way through a
    recording, ``median(A) - median(B)`` cancels and a clear alternans is
    called uniform. Each interior beat gets a phase sign: whether it is above
    or below the mean of its two neighbours, oriented by its parity. Runs of
    at least ``min_run`` beats with the same phase sign define the phase; a
    run of that length in the opposite phase is a reversal, and every beat
    from there on changes group until the next reversal. Shorter runs keep
    the current phase, so noise in a uniform trace, whose phase sign changes
    every one or two beats, re-anchors nothing. Returns the corrected parity
    and the number of reversals.
    """
    n = len(amplitudes)
    if n < 4 or min_run is None or min_run < 2:
        return parity, 0
    phase = np.zeros(n)
    neighbours = (amplitudes[:-2] + amplitudes[2:]) / 2.0
    phase[1:-1] = np.sign(amplitudes[1:-1] - neighbours) * (1 - 2 * parity[1:-1])
    phase[0], phase[-1] = phase[1], phase[-2]
    runs: list[tuple[int, int, float]] = []
    start = 0
    for index in range(1, n + 1):
        if index == n or phase[index] != phase[start]:
            runs.append((start, index, float(phase[start])))
            start = index
    sustained = [run for run in runs if run[1] - run[0] >= min_run and run[2] != 0]
    if not sustained:
        return parity, 0
    reference = current = sustained[0][2]
    reversals = 0
    oriented = np.full(n, reference)
    for begin, end, value in runs:
        if end - begin >= min_run and value != 0 and value != current:
            current = value
            reversals += 1
        oriented[begin:end] = current
    return np.where(oriented != reference, 1 - parity, parity).astype(int), reversals


def classify_alternans(
    signal: np.ndarray,
    event_frames: np.ndarray,
    dt_ms: float,
    pulse_times_ms: np.ndarray | None = None,
    small_threshold: float = SMALL_ALTERNANS_THRESHOLD,
    large_threshold: float = LARGE_ALTERNANS_THRESHOLD,
    amplitude_column: str = "amplitude_raw",
    phase_reversal_min_run: int | None = PHASE_REVERSAL_MIN_RUN,
    alternation_consistency_min: float = ALTERNATION_CONSISTENCY_MIN,
) -> dict[str, Any]:
    """Classify a recording's beat-to-beat amplitude pattern.

    "uniform" / "small alternans" / "large alternans" is decided from a
    standard alternans ratio on the corrected per-beat amplitude
    (``raw_event_amplitudes.amplitude_raw``, now the true diastolic-trough
    swing - see its docstring and ``_diastolic_trough`` for why this had to
    wait until that baseline was fixed)::

        ALT = |median(group A) - median(group B)| / (median(group A) + median(group B))

    Two naive amplitude proxies were tried and rejected before this one, on
    real recordings, for the same underlying reason the APD baseline itself
    was wrong: they do not correctly locate each beat's own starting point.
    "Peak minus a whole-trace rolling median" gave uniform recordings a
    ratio of 0.34-0.49, barely below confirmed small-alternans recordings
    (0.56-0.87) - no clean separation. A per-cycle upstroke-rate statistic
    (``sigma`` in ``_paced_events``, reused here as an amplitude stand-in)
    did better but still overlapped (0.37 for a confirmed uniform
    recording, a 4 Hz paced recording), because it measures
    how *fast* a beat rises, not how *tall* it is - a different quantity.
    Only the corrected true amplitude, grouped by real physiological
    parity (see ``_alternans_parity``), separated the reference cases
    cleanly: a 5 Hz paced recording (calcium,
    confirmed large alternans) and a 4 Hz paced recording/``_5Hz``
    (calcium, confirmed small alternans) against a 4 Hz paced recording,
    a 5 Hz paced recording and the corresponding
    voltage 1:1 channels (confirmed uniform).

    ``small_threshold``/``large_threshold`` (0.15/0.5) are calibrated
    against exactly those reference cases, not derived analytically - see
    the module's real-data measurements above. They are a first pass, not
    a validated boundary for every group/protocol; treat
    a classification near either threshold as provisional.

    Returns a dict with ``classification`` (one of ``"uniform"``,
    ``"small_alternans"``, ``"large_alternans"``, or
    ``"insufficient_data"`` when fewer than 2 events land in either parity
    group), ``alt_ratio``, the two groups' median amplitudes, ``n_events``,
    ``n_pairs`` (the smaller group's size), ``parity_source`` (see
    ``_alternans_parity``) and ``phase_reversals``: the groups are re-anchored
    after each sustained phase reversal (``_reanchor_parity_at_phase_reversals``,
    ``phase_reversal_min_run`` beats; ``None`` disables it).
    """
    event_frames = np.asarray(event_frames, dtype=int)
    result: dict[str, Any] = {
        "classification": "insufficient_data", "alt_ratio": float("nan"),
        "median_amplitude_group_a": float("nan"), "median_amplitude_group_b": float("nan"),
        "n_events": int(len(event_frames)), "n_pairs": 0, "parity_source": None,
        "amplitude_column": amplitude_column, "alternation_consistency": float("nan"),
        "phase_reversals": 0, "rhythm_rule": "insufficient_data",
    }
    if len(event_frames) < 4:
        return result
    amplitudes_table = raw_event_amplitudes(signal, event_frames, dt_ms)
    if len(amplitudes_table) < 4:
        return result
    event_times = amplitudes_table["event_time_ms"].to_numpy(dtype=float)
    amplitudes = amplitudes_table[amplitude_column].to_numpy(dtype=float)
    parity, parity_source = _alternans_parity(event_times, pulse_times_ms)
    result["parity_source"] = parity_source
    if np.all(np.isfinite(amplitudes)):
        parity, result["phase_reversals"] = _reanchor_parity_at_phase_reversals(amplitudes, parity, phase_reversal_min_run)
    group_a, group_b = amplitudes[parity == 0], amplitudes[parity == 1]
    if len(group_a) < 2 or len(group_b) < 2:
        return result
    median_a, median_b = float(np.median(group_a)), float(np.median(group_b))
    denominator = median_a + median_b
    alt_ratio = abs(median_a - median_b) / denominator if denominator > 0 else float("nan")
    # A median difference alone can turn an irregular drift into a false
    # alternans call.  True alternans repeatedly flips direction between
    # adjacent beats.  This is deliberately measured in acquisition order,
    # not in the parity groups used for the robust amplitude medians.
    differences = np.diff(amplitudes)
    signs = np.sign(differences)
    valid_pairs = (signs[:-1] != 0) & (signs[1:] != 0)
    consistency = (
        float(np.mean(signs[:-1][valid_pairs] * signs[1:][valid_pairs] < 0))
        if np.any(valid_pairs) else 0.0
    )
    result.update(
        median_amplitude_group_a=median_a, median_amplitude_group_b=median_b,
        n_pairs=int(min(len(group_a), len(group_b))), alt_ratio=alt_ratio,
        alternation_consistency=consistency,
    )
    # Rule: a window is uniform when
    # ALT < small_threshold OR alternation_consistency < alternation_consistency_min,
    # because a median difference without repeated sign flips is drift, not alternans.
    if not np.isfinite(alt_ratio):
        result["classification"], result["rhythm_rule"] = "insufficient_data", "insufficient_data"
    elif alt_ratio < small_threshold:
        result["classification"], result["rhythm_rule"] = "uniform", "alt_below_small"
    elif consistency < alternation_consistency_min:
        result["classification"], result["rhythm_rule"] = "uniform", "low_alternation_consistency"
    elif alt_ratio < large_threshold:
        result["classification"], result["rhythm_rule"] = "small_alternans", "alt_in_small_range"
    else:
        result["classification"], result["rhythm_rule"] = "large_alternans", "alt_in_large_range"
    return result



def recover_paced_gap_events(
    signal: np.ndarray, dt_ms: float, pulse_times_ms: np.ndarray | None,
    event_frames: np.ndarray, *, min_snr: float, smooth_window_ms: float = 30.0,
    minimum_gap_cycles: float = 1.5, minimum_neighbour_cycles: float = 0.6,
    phase_tolerance_cycles: float = 0.2, prominence_noise_sigma: float = 5.0,
    prominence_amplitude_fraction: float = 0.5, refinement_samples: int = 3,
) -> np.ndarray:
    """Add supported peaks in paced gaps, preserving every existing event.

    Call after independent detection and any channel-reference refinement.
    Pulse times determine a period, never a required response count. The SNR
    gate uses the original final events, before recovery can change amplitudes.
    No-pulse consumers retain their original sequence without further processing.
    """
    from .signal_qc import high_frequency_noise

    base = np.asarray(event_frames, dtype=int)
    if pulse_times_ms is None or len(pulse_times_ms) < 3 or len(base) < 2:
        return base.copy()
    values = np.asarray(signal, dtype=float)
    pulses = np.asarray(pulse_times_ms, dtype=float)
    if (values.ndim != 1 or not np.isfinite(values).all()
            or not np.isfinite(dt_ms) or dt_ms <= 0
            or not np.isfinite(pulses).all() or np.any(np.diff(pulses) <= 0)):
        return base.copy()
    if np.any(base < 0) or np.any(base >= len(values)) or np.any(np.diff(base) <= 0):
        raise ValueError("event_frames must be sorted, unique and inside signal")
    period = float(np.median(np.diff(pulses)))
    amplitudes = raw_event_amplitudes(values, base, dt_ms).amplitude_raw.to_numpy(float)
    finite_amplitudes = np.abs(amplitudes[np.isfinite(amplitudes)])
    noise = high_frequency_noise(values)
    snr = (float(np.median(finite_amplitudes) / noise)
           if len(finite_amplitudes) and np.isfinite(noise) and noise > 0 else np.nan)
    positive = amplitudes[np.isfinite(amplitudes) & (amplitudes > 0)]
    if not np.isfinite(snr) or snr < min_snr or not len(positive):
        return base.copy()
    reference = float(np.median(positive))
    window = max(3, int(round(smooth_window_ms / dt_ms)))
    window += window % 2 == 0
    smooth = savgol_filter(values, window, 2) if len(values) > window else values
    new: list[int] = []
    for left, right in zip(base[:-1], base[1:]):
        if (right - left) * dt_ms < minimum_gap_cycles * period:
            continue
        candidates, _ = find_peaks(
            smooth[left:right + 1],
            prominence=max(prominence_noise_sigma * noise, prominence_amplitude_fraction * reference),
        )
        for candidate in candidates:
            peak = int(left + candidate)
            if min(peak - left, right - peak) * dt_ms < minimum_neighbour_cycles * period:
                continue
            cycles = max(1, int(round((peak - left) * dt_ms / period)))
            error = (peak - left) * dt_ms - cycles * period
            if abs(error) > phase_tolerance_cycles * period:
                continue
            lo, hi = max(left, peak - refinement_samples), min(right + 1, peak + refinement_samples + 1)
            refined = lo + int(np.argmax(values[lo:hi]))
            if np.min(np.abs(base - refined)) <= refinement_samples:
                continue
            new.append(refined)
    return np.unique(np.r_[base, new]).astype(int)
