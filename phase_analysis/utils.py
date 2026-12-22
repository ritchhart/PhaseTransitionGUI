"""Small utility functions used across the pipeline."""

import numpy as np


def d_to_two_theta(d_array, wavelength):
    """Convert d-spacings (Å) to 2θ (degrees) via Bragg's law."""
    d_array = np.asarray(d_array, dtype=float)

    if np.any(d_array <= 0):
        raise ValueError(
            f"d-spacings must be positive. Got min = {d_array.min():.4f} Å"
        )

    d_min = wavelength / 2.0
    if np.any(d_array < d_min):
        invalid_d = d_array[d_array < d_min]
        raise ValueError(
            f"Some d-spacings are too small for Bragg's Law at λ={wavelength} Å.\n"
            f"  Minimum measurable d-spacing: {d_min:.4f} Å (= λ/2)\n"
            f"  Problematic d-spacings: {invalid_d}\n"
            f"  Require d >= λ/2 so that sin(θ) <= 1.0"
        )

    sin_theta = wavelength / (2.0 * d_array)
    two_theta = np.rad2deg(2.0 * np.arcsin(sin_theta))
    return two_theta


def filter_reflections(data, max_index=4):
    """
    Remove reflections where any Miller index exceeds threshold.

    data : shape (4, N) — rows 0-2 are h,k,l; row 3 is peak values
    """
    mask = np.all(np.abs(data[:3]) <= max_index, axis=0)
    return data[:, mask]


# ─── Q-space display ──────────────────────────────────────────

def two_theta_to_q(two_theta, wavelength):
    """Q (Å⁻¹) = 4π sin(θ) / λ for 2θ in degrees."""
    return 4.0 * np.pi * np.sin(np.deg2rad(np.asarray(two_theta, float) / 2.0)) / wavelength


class XAxis:
    """The horizontal scattering axis for a plot: 2θ (default) or Q.

    Line plots use ``.x`` directly (exact). Heatmaps drawn with imshow need a
    uniform grid, so they go through ``.resample`` which, for Q, interpolates
    each row onto an evenly spaced Q grid (the 2θ->Q map is non-linear).
    """

    def __init__(self, two_theta, use_q=False, wavelength=None):
        self.two_theta = np.asarray(two_theta, float)
        self.is_q = bool(use_q and wavelength and wavelength > 0)
        self.wavelength = wavelength
        if self.is_q:
            self._q = two_theta_to_q(self.two_theta, wavelength)
            self.x = np.linspace(self._q[0], self._q[-1], len(self._q))
            self.label = 'Q (Å⁻¹)'
            self.suffix = '_Q'
        else:
            self.x = self.two_theta
            self.label = '2θ (°)'
            self.suffix = ''

    @property
    def lo(self):
        return self.x[0]

    @property
    def hi(self):
        return self.x[-1]

    def line(self, y):
        """x/y pair for a line plot of data sampled on the 2θ grid (exact)."""
        return (self._q if self.is_q else self.two_theta), y

    def resample(self, arr):
        """Resample arr (..., n_channels) onto this axis' uniform grid."""
        arr = np.asarray(arr)
        if not self.is_q:
            return arr
        flat = arr.reshape(-1, arr.shape[-1])
        out = np.empty_like(flat, dtype=float)
        for i, row in enumerate(flat):
            out[i] = np.interp(self.x, self._q, row)
        return out.reshape(arr.shape)
