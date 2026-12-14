"""Chebyshev rates (Cantera's ChebyshevRate), a kind of cpr.PressureRate.

log10 k is a sum of products of Chebyshev polynomials of a reduced
temperature and a reduced log pressure (see Chebyshev). A reaction's
Chebyshev rate is at the runtime (ideal-gas) pressure, or folded into a
single column at a fixed pressure (Chebyshev.at_pressure); an LMR-R
collider's is at its effective pressure. Either is evaluated by
chebyshev_rate (write_chebyshev_rate_function).
"""

import dataclasses
from math import log, log10

import numpy as np

import ceptr.constants as cc
import ceptr.pressure_rates as cpr
import ceptr.utilities as cu
import ceptr.writer as cw

# Below this pressure (Pa), above the ideal-gas pressure's floor, the
# Chebyshev rates are at the fit's lowest pressure (see chebyshev_rate)
CHEBYSHEV_FLOOR = 1e-29
LOG_FLOOR_CODE = cu.real_literal(log(CHEBYSHEV_FLOOR))


@dataclasses.dataclass
class Chebyshev(cpr.PressureRate):
    """A Chebyshev rate, as Cantera's ChebyshevRate (see chebyshev_params).

    ln k = sum_ij coeffs[i][j] T_i(Tr) T_j(Pr), with the Chebyshev
    polynomials T_i of the reduced temperature Tr = norm[0] + norm[1] / T
    and reduced pressure Pr = norm[2] + norm[3] ln P (Pa), in [-1, 1] over
    the fit's ranges. The coefficients are those of log10 k times ln 10, in
    the units of the generated code.
    """

    coeffs: tuple
    norm: tuple

    @property
    def pressure_dependent(self):
        """Whether the rate depends on the pressure: more than one column."""
        return len(self.coeffs[0]) > 1

    def at_pressure(self, pressure):
        """Return the rate at a fixed pressure (Pa): a single column."""
        pr = self.norm[2] + self.norm[3] * log(pressure)
        return Chebyshev(
            tuple(
                (float(np.polynomial.chebyshev.chebval(pr, row)),)
                for row in self.coeffs
            ),
            (*self.norm[:2], 0.0, 0.0),
        )

    def device_functions(self):
        """Return the device functions the rate calls: chebyshev_rate."""
        return ("chebyshev",)

    def write(self, fstream, log_pressure, target, derivatives):
        """Write target = the rate at log_pressure (see write_chebyshev_rate)."""
        write_chebyshev_rate(fstream, self, derivatives, log_pressure, target)


def chebyshev_params(rate, ctuc):
    """Return the Chebyshev of a Cantera ChebyshevRate, whose data are in SI.

    ctuc: the units of the rate constant in Cantera's SI (see rate_params).
    Like Cantera, the polynomials are extrapolated outside the fit's ranges.
    A fit of a single row (or column) is independent of T (or P), whatever
    its range: its normalization is 0.
    """
    coeffs = [[float(c) for c in row] for row in rate.data]
    coeffs[0][0] += log10((1.0 * ctuc).to_base_units().m)

    def norm(low, high, n, name):
        # x in [-1, 1] = a + b v for v (1/T or ln P) in [low, high]
        if n == 1:
            return (0.0, 0.0)
        if low == high:
            raise ValueError(
                f"Chebyshev fit of {n} polynomials in {name} over an empty range"
            )
        return (-(low + high) / (high - low), 2.0 / (high - low))

    tmin, tmax = rate.temperature_range
    return Chebyshev(
        tuple(tuple(cc.LN10 * c for c in row) for row in coeffs),
        (
            *norm(1.0 / tmin, 1.0 / tmax, len(coeffs), "temperature"),
            *norm(*(log(p) for p in rate.pressure_range), len(coeffs[0]), "pressure"),
        ),
    )


def write_chebyshev_rate_function(fstream):
    """Write chebyshev_rate, which evaluates a Chebyshev rate at ln P."""
    cw.writer(
        fstream,
        cw.comment("The Chebyshev polynomials T_n(x) and their derivatives, n < N"),
    )
    lines = [
        "template <int N>",
        "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void chebyshev_polys("
        "const amrex::Real x, amrex::Real (&t)[N], amrex::Real (&dt)[N])",
        "{",
        "t[0] = 1.0;",
        "dt[0] = 0.0;",
        "if constexpr (N > 1) {",
        "t[1] = x;",
        "dt[1] = 1.0;",
        "}",
        "for (int n = 2; n < N; ++n) {",
        "t[n] = 2.0 * x * t[n - 1] - t[n - 2];",
        "dt[n] = 2.0 * (t[n - 1] + x * dt[n - 1]) - dt[n - 2];",
        "}",
        "}",
        "",
    ]
    for line in lines:
        cw.writer(fstream, line)
    cw.writer(
        fstream,
        cw.comment(
            "A Chebyshev rate at ln P (Pa), as Cantera's ChebyshevRate: ln k ="
            " sum_ij c[i NP + j] T_i(Tr) T_j(Pr), of Tr = norm[0] + norm[1] / T"
            " and Pr = norm[2] + norm[3] ln P. Also d ln k/dT"
            " at fixed P and d ln k/d ln P, for the Jacobian. At the floor of"
            " the pressure (no concentrations), at the fit's lowest pressure:"
            " the polynomials extrapolated that far may overflow."
        ),
    )
    lines = [
        "template <int NT, int NP>",
        "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real chebyshev_rate("
        "const amrex::Real logP, const amrex::Real invT,"
        " const amrex::Real (&c)[NT * NP], const amrex::Real (&norm)[4],"
        " amrex::Real& dlnkdT, amrex::Real& dlnkdlnP)",
        "{",
        f"const bool floored = logP < {LOG_FLOOR_CODE};",
        "amrex::Real tt[NT];",
        "amrex::Real dtt[NT];",
        "amrex::Real tp[NP];",
        "amrex::Real dtp[NP];",
        "chebyshev_polys(norm[0] + norm[1] * invT, tt, dtt);",
        "chebyshev_polys(floored ? -1.0 : norm[2] + norm[3] * logP, tp, dtp);",
        "amrex::Real lnk = 0.0;",
        "amrex::Real dlnkdTr = 0.0;",
        "amrex::Real dlnkdPr = 0.0;",
        "for (int i = 0; i < NT; ++i) {",
        "for (int j = 0; j < NP; ++j) {",
        "const amrex::Real cij = c[i * NP + j];",
        "lnk += tt[i] * cij * tp[j];",
        "dlnkdTr += dtt[i] * cij * tp[j];",
        "dlnkdPr += tt[i] * cij * dtp[j];",
        "}",
        "}",
        "dlnkdlnP = floored ? 0.0 : dlnkdPr * norm[3];",
        "dlnkdT = -dlnkdTr * norm[1] * invT * invT;",
        "return exp(lnk);",
        "}",
    ]
    for line in lines:
        cw.writer(fstream, line)
    cw.writer(fstream)


def write_chebyshev_rate(
    fstream, chebyshev, derivatives=None, log_pressure="logP", target="k_f"
):
    """Write target = chebyshev_rate(...), a Chebyshev rate at ln P.

    log_pressure: the C++ of ln P (Pa), a variable (see write_plog_rate).
    derivatives: the variables (declared by the caller) for
    d ln k/dT and d ln k/d ln P, or None to drop them (both, or one of them).
    """
    n_t, n_p = len(chebyshev.coeffs), len(chebyshev.coeffs[0])
    flat = [c for row in chebyshev.coeffs for c in row]
    cw.writer(fstream, "{")
    cw.writer(
        fstream,
        f"const amrex::Real c[{len(flat)}] ="
        f" {{{', '.join(cu.real_literal(v) for v in flat)}}};",
    )
    cw.writer(
        fstream,
        "const amrex::Real norm[4] ="
        f" {{{', '.join(cu.real_literal(v) for v in chebyshev.norm)}}};",
    )
    dlnkdt, dlnkdlnp = derivatives or (None, None)
    if dlnkdt is None:
        dlnkdt = "dlnkdT_cheb"
        cw.writer(fstream, f"amrex::Real {dlnkdt} = 0.0;")
    if dlnkdlnp is None:
        dlnkdlnp = "dlnkdlnP_cheb"
        cw.writer(fstream, f"amrex::Real {dlnkdlnp} = 0.0;")
    cw.writer(
        fstream,
        f"{target} = chebyshev_rate<{n_t}, {n_p}>({log_pressure}, invT, c, norm,"
        f" {dlnkdt}, {dlnkdlnp});",
    )
    cw.writer(fstream, "}")
