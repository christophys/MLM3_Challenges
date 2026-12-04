"""
GeminiSEM 500 probe-forming column: emtwin ray tracing, rescaled to the SmartSEM calibration of a real instrument.

Geometry and field models come from the emtwin GeminiSEM 500 column (``mlm3/data/geminisem500_sem.yaml``, derived from
emtwin's ``configs/geminisem500_timepix3.yaml``: Schottky source, condenser, aperture strip, beam booster, Gemini
objective). emtwin gives, for every high tension, condenser excitation and aperture, the convergence semi-angle at
the specimen, the demagnification of the source, the spherical and chromatic aberration of the probe and how the
focus moves with the objective excitation.

Those parameters of emtwin's column are estimates. Three numbers are calibrated against the SmartSEM measurements in
EDMORE's ``vendor/sem-twin/instruments/geminisem_500_calibration.yaml`` (GeminiSEM 500-70-26, 3 Dec 2026):

* convergence semi-angle: 7.46 mrad measured with the reference aperture (20 um) at 20 kV and WD 5 mm
  (``response.alpha_scale``, ``checks.alpha_mrad``); emtwin's angles are multiplied by one factor ``k_alpha``;
* probe current against high tension at the reference setting (``response.probe_current``: 3.70 nA at 1 kV ...
  11.36 nA at 30 kV); with the reduced brightness of the profile (1e8 A/m^2/sr/V) and the Lagrange invariant this
  fixes the size of the source image (``k_source``);
* probe size: the geometric source image (about 6 nm at the reference) is close to the measured upper bound of
  5.75 nm FWHM (``checks.probe_fwhm_nm_upper_bound``).

Spherical and chromatic aberration are scaled to the objective figures of EDMORE's GeminiSEM 500 profile (Cs 1.3 mm,
Cc 1.6 mm at WD 5 mm, here at 15 kV); emtwin supplies how they change with high tension, condenser and WD. emtwin's
retarding (booster) field makes the convergence angle grow at low high tension, so the model's resolution at 1-2 kV
is worse than the data-sheet value (1.1 nm at 1 kV): treat low-kV numbers as estimates.

Other parts of the calibration used by the harness (in ``microscope.py``): field width = 1003.4 mm / magnification,
dwell times and line overheads of the 16 scan rates, store resolutions, apertures, detected electrons per incident
electron (InLens 0.00264), WD against stage z (dWD/dz = -1.099, z_top 47.32 mm), stage speed, high-tension change
time, stigmator response and residual astigmatism, drift.
"""
from __future__ import annotations

import copy
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import _emtwin

COLUMN_FILE = Path(__file__).resolve().parents[1] / "data" / "geminisem500_sem.yaml"

# ------------------------------------------------------------------ calibration (SmartSEM, GeminiSEM 500-70-26)
CAL = dict(
    apertures_um=[20.0, 7.0, 10.0, 15.0, 30.0, 60.0, 120.0],      # DP_APERTURE index -> AP_APERTURESIZE
    reference_aperture=0,                                         # 20 um: the aperture of the alpha measurement
    alpha_ref_mrad=7.45607, alpha_ref_kv=20.0, alpha_ref_wd_mm=5.0,
    probe_current_kv=[1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0],
    probe_current_A=[3.69706e-09, 4.0337e-09, 4.37315e-09, 5.06046e-09, 6.82784e-09, 8.66536e-09, 1.0573e-08,
                     1.13557e-08],
    probe_fwhm_upper_nm=5.752,
    brightness_A_m2_sr_V=1.0e8,              # profile (reduced brightness of the Schottky FEG)
    energy_spread_eV=0.6,                    # profile
    high_current_factor=4.0,                 # profile: DP_HIGH_CURRENT on -> current x 4
    booster_kv=8.0, booster_below_kv=20.0,   # profile: Gemini beam booster
    eht_kv=(0.02, 30.0),
)
PROFILE = dict(cs_mm_at_wd5=1.3, cc_mm_at_wd5=1.6)   # EDMORE vendor/sem-twin/instruments/geminisem_500.yaml (objective)
SOURCE_NM = 20.0                              # emtwin virtual source size (FWHM)
COND_REF_T = 0.02                             # condenser peak field at excitation 1.0 and 30 kV (emtwin design value)
ALPHA_MAX = 0.03                              # rad: larger angles are cut by the objective bore
POLE_EXIT_MM = 255.5                          # emtwin: objective pole-piece exit; specimen z = exit + WD


def wavelength(kv):
    E = kv * 1e3
    return 6.62607015e-34 / math.sqrt(2 * 9.1093837e-31 * 1.602176634e-19 * E * (1 + 1.602176634e-19 * E /
                                                                                (2 * 9.1093837e-31 * 299792458.0 ** 2)))


def current_table(kv):
    return float(np.interp(kv, CAL["probe_current_kv"], CAL["probe_current_A"]))


class GeminiColumn:
    """Probe parameters of the GeminiSEM 500 for a high tension, condenser excitation and aperture (cached)."""

    def __init__(self, column_file=None):
        _emtwin.load()
        from emtwin.MicroscopeBuilder import load_tree
        self.tree = load_tree(str(column_file or COLUMN_FILE))
        ref = self._raw(CAL["alpha_ref_kv"], 1.0, CAL["alpha_ref_wd_mm"])
        a_ref = ref["alpha_per_um"] * CAL["apertures_um"][CAL["reference_aperture"]]
        self.k_alpha = CAL["alpha_ref_mrad"] * 1e-3 / a_ref
        self.k_source = None
        self.k_source = self._k_source()
        # aberration scale: Cs and Cc of the EDMORE GeminiSEM 500 profile (1.3 mm, 1.6 mm at WD 5 mm), taken at 15 kV;
        # emtwin keeps their dependence on high tension, condenser and working distance
        r15 = self._raw(15.0, 1.0, 5.0)
        self.k_cs = PROFILE["cs_mm_at_wd5"] * 1e-3 / r15["Cs"]
        self.k_cc = PROFILE["cc_mm_at_wd5"] * 1e-3 / r15["Cc"]

    # ---------------------------------------------------------------- emtwin
    def _build(self, kv):
        from emtwin.MicroscopeBuilder import build
        from emtwin.RaySim import RaySim
        t = copy.deepcopy(self.tree)
        c = t["entry1"]["measurement"]["instrument"]["ebeam_column"]
        c["electron_source"]["voltage"] = {"value": float(kv), "@units": "kV"}
        c["electron_source"]["optics_model"]["start_potential"] = {"value": float(kv) * 1e3, "@units": "V"}
        c["electron_source"]["optics_model"]["energy_spread"] = {"value": CAL["energy_spread_eV"], "@units": "eV"}
        b = CAL["booster_kv"] * 1e3 if kv < CAL["booster_below_kv"] else 0.0
        c["beam_booster"]["optics_model"]["step_potentials"] = {"value": [b, -b], "@units": "V"}
        sc = build(t)
        return sc, RaySim(sc, rtol=1e-8)

    @lru_cache(maxsize=256)
    def _raw(self, kv, cond, wd_mm):
        """emtwin quantities at (kV, condenser excitation, WD the objective focuses on)."""
        kv, cond, wd_mm = float(kv), float(cond), float(wd_mm)
        sc, rs = self._build(kv)
        sc.sample.z = (POLE_EXIT_MM + wd_mm) * 1e-3
        booster = CAL["booster_kv"] if kv < CAL["booster_below_kv"] else 0.0
        # same focal power for the same command: the field scales with the momentum of the electrons in the column
        sc.element("condenser").params["peak_field"] = COND_REF_T * cond * math.sqrt((kv + booster) / 30.0)
        ap = sc.element("aperture")
        ap.params["diameter"] = 10e-6
        rs.refresh()
        rs.solve_design(verbose=False)                         # objective: focus on the specimen
        r = rs.point_source_rays("aperture", n_grid=1, n_rim=8)
        s, _ = rs.trace(r, planes=[(sc.sample.z, "s")], apertures=False).at("s")
        alpha = float(np.mean(np.hypot(s[1:, 2], s[1:, 3])))
        M, _ = rs._paraxial_map(sc.source.z, sc.sample.z)
        demag = math.sqrt(abs(np.linalg.det(M[:2, :2])))
        Ma, _ = rs._paraxial_map(sc.source.z, ap.z)
        src_angle_per_um = (1e-6 / 2) / math.sqrt(abs(np.linalg.det(Ma[:2, 2:])))   # source half-angle per um of aperture
        pa = rs.probe_aberrations("aperture", max_order=3, n_grid=7)
        p1 = rs.probe_aberrations("aperture", max_order=3, n_grid=5, dE=+1.0)
        p2 = rs.probe_aberrations("aperture", max_order=3, n_grid=5, dE=-1.0)
        cc = -(p1["coef"]["C10_a"] - p2["coef"]["C10_a"]) / 2 * kv * 1e3
        obj = sc.element("objective")
        B0 = float(obj.params["peak_field"])
        # focus shift per relative change of the objective excitation (z of the probe crossover)
        zs = []
        for f in (0.999, 1.001):
            obj.params["peak_field"] = B0 * f
            rs.refresh()
            Mo, _ = rs._paraxial_map(sc.source.z, sc.sample.z)
            # crossover position from the rim-ray slope: x(z) = x0 + t (z - z_s), zero at z_s - x0/t
            ro = rs.point_source_rays("aperture", n_grid=1, n_rim=4)
            so, _ = rs.trace(ro, planes=[(sc.sample.z, "s")], apertures=False).at("s")
            zs.append(float(np.mean(-(so[1:, 0] - so[0, 0]) / so[1:, 2])))
        obj.params["peak_field"] = B0
        dz_dexc = (zs[1] - zs[0]) / 0.002                         # m per unit of relative excitation
        return dict(alpha_per_um=alpha / 10.0, demag=demag, src_angle_per_um=src_angle_per_um,
                    Cs=float(pa["coef"]["C30_a"]), Cc=float(cc), B_obj=B0, dz_dexc=float(dz_dexc))

    def _k_source(self):
        """Source-image scale so that the reference setting gives the calibrated current at 20 kV."""
        kv = CAL["alpha_ref_kv"]
        raw = self._raw(kv, 1.0, CAL["alpha_ref_wd_mm"])
        alpha = raw["alpha_per_um"] * CAL["apertures_um"][CAL["reference_aperture"]] * self.k_alpha
        d_needed = self._d_from_current(current_table(kv), alpha, kv)
        return d_needed / (SOURCE_NM * 1e-9 * raw["demag"])

    @staticmethod
    def _d_from_current(I, alpha, kv):
        return math.sqrt(I / (CAL["brightness_A_m2_sr_V"] * kv * 1e3 * math.pi ** 2 / 4 * alpha ** 2))

    # ---------------------------------------------------------------- public
    def probe(self, kv, cond, aperture, high_current, wd_mm, _uncal=False):
        """Probe parameters: alpha (rad), source-image FWHM (m), current (A), Cs, Cc (m), lambda (m), dz_dexc."""
        wd_key = round(float(wd_mm) * 4) / 4                    # aberrations change slowly with WD: 0.25 mm steps
        raw = self._raw(round(float(kv), 3), round(float(cond), 4), wd_key)
        d_ap = CAL["apertures_um"][int(aperture)]
        alpha = raw["alpha_per_um"] * d_ap * (1.0 if _uncal else self.k_alpha)
        d_src = SOURCE_NM * 1e-9 * raw["demag"] * (1.0 if _uncal or self.k_source is None else self.k_source)
        if high_current:
            d_src *= math.sqrt(CAL["high_current_factor"])
        I = CAL["brightness_A_m2_sr_V"] * kv * 1e3 * math.pi ** 2 / 4 * d_src ** 2 * alpha ** 2
        if alpha > ALPHA_MAX:                                   # condenser crossover near the aperture: the objective
            I *= (ALPHA_MAX / alpha) ** 2                       # bore limits the beam
            alpha = ALPHA_MAX
        if not _uncal and self.k_source is not None:
            # the measured current table carries the high-tension dependence of the real gun / booster
            Iref_model = self._ref_current_model(kv)
            I *= current_table(kv) / Iref_model
        kcs = 1.0 if _uncal else getattr(self, "k_cs", 1.0)
        kcc = 1.0 if _uncal else getattr(self, "k_cc", 1.0)
        return dict(alpha=alpha, d_source_m=d_src, current_A=I, Cs=raw["Cs"] * kcs, Cc=raw["Cc"] * kcc, wavelength=wavelength(kv),
                    dz_dexc=raw["dz_dexc"], aperture_um=d_ap, kv=kv, energy_spread_eV=CAL["energy_spread_eV"])

    @lru_cache(maxsize=64)
    def _ref_current_model(self, kv):
        raw = self._raw(round(float(kv), 3), 1.0, CAL["alpha_ref_wd_mm"])
        a = raw["alpha_per_um"] * CAL["apertures_um"][CAL["reference_aperture"]] * self.k_alpha
        d = SOURCE_NM * 1e-9 * raw["demag"] * self.k_source
        return CAL["brightness_A_m2_sr_V"] * kv * 1e3 * math.pi ** 2 / 4 * d ** 2 * a ** 2


# ------------------------------------------------------------------ probe intensity
def probe_kernel(p, defocus_m, dx_m, astig_m=(0.0, 0.0), n_max=1024):
    """2-D probe intensity (sum 1) on a grid of spacing dx_m for a defocus (m) and 2-fold astigmatism (A1 x, y, m).

    Wave optics (aperture, defocus, Cs, astigmatism), chromatic defocus spread (Cc, energy spread) and the Gaussian
    source image. Falls back to geometric optics when the defocused probe is far larger than the diffraction limit."""
    lam, a = p["wavelength"], p["alpha"]
    sig_E = p["energy_spread_eV"] / 2.3548
    dfc = p["Cc"] * sig_E / (p["kv"] * 1e3)                    # rms chromatic defocus
    A = math.hypot(*astig_m)
    geo = 2 * a * (abs(defocus_m) + A) + p["Cs"] * a ** 3 + 2 * a * dfc
    size = max(geo, p["d_source_m"] * 2.5, 1.22 * lam / a) * 2.5
    dx_w = lam / (4 * a)                                       # wave sampling that keeps the aperture inside
    n_w = int(2 ** math.ceil(math.log2(max(64, size / dx_w))))
    if n_w <= n_max:
        n, d = n_w, dx_w
        k = np.fft.fftfreq(n, d)
        kx, ky = np.meshgrid(k, k)
        th = lam * np.hypot(kx, ky)
        ph = np.arctan2(ky, kx)
        ap = th <= a
        I = np.zeros((n, n))
        xs, ws = np.polynomial.hermite_e.hermegauss(5)
        ws = ws / ws.sum()
        A1 = astig_m[0] * np.cos(2 * ph) + astig_m[1] * np.sin(2 * ph)
        for xi, wi in zip(xs, ws):
            C1 = defocus_m + xi * dfc
            chi = 2 * np.pi / lam * (C1 * th ** 2 / 2 + A1 * th ** 2 / 2 + p["Cs"] * th ** 4 / 4)
            psi = np.fft.ifft2(ap * np.exp(-1j * chi))
            I += wi * np.abs(psi) ** 2
        I = np.fft.fftshift(I)
        x = (np.arange(n) - n // 2) * d
    else:                                                       # geometric: disc of radius alpha |defocus|
        n = 512
        d = size / n
        x = (np.arange(n) - n // 2) * d
        X, Y = np.meshgrid(x, x)
        R = max(a * abs(defocus_m), d)
        I = (X ** 2 + Y ** 2 <= R ** 2).astype(float)
    # Gaussian source image
    s = p["d_source_m"] / 2.3548
    k = np.fft.fftfreq(n, d)
    kx, ky = np.meshgrid(k, k)
    I = np.real(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(I)) * np.exp(-2 * np.pi ** 2 * s ** 2 * (kx ** 2 + ky ** 2))))
    I = np.fft.fftshift(np.clip(I, 0, None))
    # resample onto the requested grid by summing intensity into its cells
    m = int(math.ceil(n * d / dx_m)) | 1
    m = min(max(m, 3), 2049)
    X, Y = np.meshgrid(x, x)
    ix = np.floor(X / dx_m + m / 2).astype(int)
    iy = np.floor(Y / dx_m + m / 2).astype(int)
    ok = (ix >= 0) & (ix < m) & (iy >= 0) & (iy < m)
    K = np.bincount((iy[ok] * m + ix[ok]).ravel(), weights=I[ok].ravel(), minlength=m * m).reshape(m, m)
    return K / K.sum()


def probe_diameters(p, defocus_m=0.0, astig_m=(0.0, 0.0)):
    """FWHM-like d50 (diameter containing 50 % of the current) and d59 of the probe, in m."""
    lam, a = p["wavelength"], p["alpha"]
    dx = min(lam / (4 * a), p["d_source_m"] / 8 + 1e-12)
    K = probe_kernel(p, defocus_m, dx, astig_m)
    n = K.shape[0]
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    cx, cy = (K * X).sum(), (K * Y).sum()
    r = np.hypot(X - cx, Y - cy).ravel()
    o = np.argsort(r)
    c = np.cumsum(K.ravel()[o])
    return dict(d50_m=2 * float(r[o][np.searchsorted(c, 0.5)]), d59_m=2 * float(r[o][np.searchsorted(c, 0.59)]))
