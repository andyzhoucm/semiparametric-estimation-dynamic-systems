"""Causal lag means in W and their time integral in J."""
import numpy as np

WINDOWS_S = np.array([[0, 60], [60, 120], [120, 300], [300, 600], [600, 1200], [1200, 1800]])


class LagFeatures:
    """Integrate piecewise linear Q, keeping both sides of each input switch."""

    def __init__(self, time_s, q_start_W, q_end_W):
        time = np.asarray(time_s, dtype=float)
        q_start = np.asarray(q_start_W, dtype=float)
        q_end = np.asarray(q_end_W, dtype=float)
        dt = np.diff(time)
        if time.ndim != 1 or len(dt) == 0 or np.any(dt <= 0):
            raise ValueError("Time must be a strictly increasing vector")
        if q_start.shape != dt.shape or q_end.shape != dt.shape:
            raise ValueError("Provide both endpoints for each Q interval")
        if not all(np.isfinite(v).all() for v in (time, q_start, q_end)):
            raise ValueError("Nonfinite time or Q")
        self.time = time - time[0]
        self.origin = time[0]
        self.q_start = q_start
        self.slope = (q_end - q_start) / dt
        self.first = np.r_[0, np.cumsum((q_start + q_end) * dt / 2)]
        self.second = np.r_[0, np.cumsum(self.first[:-1] * dt + (2 * q_start + q_end) * dt**2 / 6)]

    def _primitive(self, s, twice=False):
        t = s - self.origin
        valid = (t >= 0) & (t <= self.time[-1])
        i = np.clip(np.searchsorted(self.time, t, side="right") - 1, 0, len(self.q_start) - 1)
        local = t - self.time[i]
        if twice:
            val = self.second[i] + self.first[i] * local + self.q_start[i] * local**2 / 2 + self.slope[i] * local**3 / 6
        else:
            val = self.first[i] + self.q_start[i] * local + self.slope[i] * local**2 / 2
        return np.where(valid, val, np.nan)

    def means(self, time_s):
        """NaN where a window lacks observed history."""
        a, b = WINDOWS_S.T
        t = np.asarray(time_s)[..., None]
        return (self._primitive(t - a) - self._primitive(t - b)) / (b - a)

    def integrated(self, start_s, stop_s):
        """Exact time integral of the reconstructed lag means over each row."""
        a, b = WINDOWS_S.T
        start = np.asarray(start_s)[..., None]
        stop = np.asarray(stop_s)[..., None]
        if np.any(stop <= start):
            raise ValueError("Fit intervals must have positive length")
        return (self._primitive(stop - a, True) - self._primitive(stop - b, True)
                - self._primitive(start - a, True) + self._primitive(start - b, True)) / (b - a)
