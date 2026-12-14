"""LMR-R rates, the reduced-pressure linear mixture rule (Cantera's linear-Burke).

An LMR-R rate (Lmrr, a cpr.PressureRate) is a weighted sum of its
colliders' rates, each at an effective pressure (see lmrr_params):

    S = sum_k eps_k(T) C_k,  Peff = S R T,
    k = k_M(T, Peff) + sum_i w_i (k_i(T, Peff / eps_i) - k_M(T, Peff)),

with w_i = eps_i C_i / S over the colliders i that have their own rate. The
rates are PressureRates, at ln P: PLOG tables (cu.PlogTables), Chebyshev
fits (chebyshev.Chebyshev) or Troe falloffs at the third-body concentration
Peff / (R T) (LmrrTroe, evaluated by troe_rate, write_troe_rate_function).

The generated variables of LMR-R reaction n are suffixed _lmr{n}: the
Jacobian writes its reactions in one scope and uses them after the rate.
"""

import dataclasses
from math import log

import ceptr.chebyshev as cch
import ceptr.constants as cc
import ceptr.pressure_rates as cpr
import ceptr.utilities as cu
import ceptr.writer as cw


def _name(var, orig_idx, species=None):
    """Return the name of a generated variable of reaction orig_idx.

    That of a collider is suffixed with its species index: species names
    need not be C++ identifiers.
    """
    name = f"{var}_lmr{orig_idx}"
    return name if species is None else f"{name}_{species}"


def _constant(collider):
    """Return whether a collider's efficiency is independent of T."""
    return collider.b == 0 and collider.ea == 0


def _exponent_code(collider):
    """Return the C++ terms b ln T - ea/T of a collider's efficiency."""
    terms = []
    if collider.b != 0:
        terms.append(f"{cu.real_literal(collider.b)} * logT")
    if collider.ea != 0:
        terms.append(f"{cu.real_literal(-collider.ea)} * invT")
    return " + ".join(terms).replace("+ -", "- ")


def _dlneps_code(collider):
    """Return the C++ expression of d ln eps/dT of a collider."""
    terms = []
    if collider.b != 0:
        terms.append(cu.real_literal(collider.b))
    if collider.ea != 0:
        terms.append(f"{cu.real_literal(collider.ea)} * invT")
    return f"({' + '.join(terms)}) * invT".replace("+ -", "- ")


def _colliders(lmrr, species_info):
    """Return the colliders other than M, with their species indices.

    And those of them with their own rate, whose weight is not always 0 (an
    efficiency of 0 takes no part).
    """
    colliders = []
    for collider in lmrr.colliders:
        if collider.symbol not in species_info.ordered_idx_map:
            raise ValueError(f"LMR-R collider {collider.symbol} is not a species")
        colliders.append((collider, species_info.ordered_idx_map[collider.symbol]))
    own = [(c, k) for c, k in colliders if c.rate is not None and c.a > 0]
    return colliders, own


def _write_rate(fstream, lmrr, species_info, orig_idx, derivatives):
    """Write k_f of an LMR-R rate (see the module).

    With derivatives (the Jacobian), also dlnkfdT, d ln k/dT at fixed
    concentrations.

    With derivatives, dlnkfdlnP is the coefficient of d ln S in d ln k:

        d ln k/d C_k = dlnkfdlnP * d ln S/d C_k
                       + (k_k - k_M) eps_k / (S k)  (collider with its rate)
    """
    colliders, own = _colliders(lmrr, species_info)
    own_ids = {k for _, k in own}
    s_var = _name("S", orig_idx)
    log_peff = _name("logPeff", orig_idx)
    inv_s = _name("invS", orig_idx)
    dlnsdt = _name("dlnSdT", orig_idx)

    cw.writer(
        fstream,
        cw.comment(
            "LMR-R: the colliders' efficiencies at T and the effective pressure"
        ),
    )
    terms = ["mixture"]
    for collider, k in colliders:
        eps = _name("eps", orig_idx, k)
        a = cu.real_literal(collider.a)
        exponent = _exponent_code(collider)
        if k in own_ids:
            # its log too, for its pressure Peff / eps
            logeps = _name("logeps", orig_idx, k)
            log_a = cu.real_literal(log(collider.a))
            value = f"{log_a} + {exponent}" if exponent else log_a
            cw.writer(
                fstream,
                f"const amrex::Real {logeps} = {value};".replace("+ -", "- "),
            )
            value = f"exp({logeps})" if exponent else a
        else:
            value = f"{a} * exp({exponent})" if exponent else a
        cw.writer(fstream, f"const amrex::Real {eps} = {value};")
        terms.append(f"({eps} - 1.0) * sc[{k}]")
    cw.writer(fstream, f"const amrex::Real {s_var} = {' + '.join(terms)};")
    cw.writer(
        fstream,
        f"const amrex::Real {log_peff} ="
        # amrex::Real: the literal R would make the product a double, which
        # amrex::max does not take with the float floor in single precision
        f" log(amrex::max(amrex::Real({s_var} * {cc.R_si:.15g} * T),"
        f" {cu.PLOG_PRESSURE_FLOOR_CODE}));",
    )
    if derivatives or own:
        cw.writer(
            fstream,
            f"const amrex::Real {inv_s} = {s_var} > 0.0 ? 1.0 / {s_var} : 0.0;",
        )
    if derivatives:
        # d ln eps/dT, and d ln S/dT, of the efficiencies' dependence on T
        dterms = []
        for collider, k in colliders:
            if _constant(collider):
                continue
            dlneps = _name("dlneps", orig_idx, k)
            cw.writer(
                fstream, f"const amrex::Real {dlneps} = {_dlneps_code(collider)};"
            )
            dterms.append(f"sc[{k}] * {_name('eps', orig_idx, k)} * {dlneps}")
        value = f"{inv_s} * ({' + '.join(dterms)})" if dterms else "0.0"
        cw.writer(fstream, f"const amrex::Real {dlnsdt} = {value};")

    m_derivs = None
    if derivatives:
        m_derivs = (
            (_name("dlnkMdT", orig_idx), _name("dlnkMdlnP", orig_idx))
            if own
            else ("dlnkfdT", "dlnkfdlnP")
        )
        if own:
            for var in m_derivs:
                cw.writer(fstream, f"amrex::Real {var} = 0.0;")
    lmrr.m_rate.write(fstream, log_peff, "k_f", m_derivs)
    if derivatives and not own:
        cw.writer(
            fstream,
            cw.comment("Peff is proportional to S T, and S depends on T"),
        )
        cw.writer(fstream, f"dlnkfdT += dlnkfdlnP * (invT + {dlnsdt});")
    if not own:
        return

    # The colliders with their own rate, each at Peff / eps_i
    cw.writer(fstream, cw.comment("the colliders with their own rate"))
    k_m = _name("kM", orig_idx)
    cw.writer(fstream, f"const amrex::Real {k_m} = k_f;")
    for collider, k in own:
        k_i = _name("k", orig_idx, k)
        cw.writer(fstream, f"amrex::Real {k_i} = 0.0;")
        i_derivs = None
        if derivatives:
            i_derivs = (
                _name("dlnkdT", orig_idx, k),
                _name("dlnkdlnP", orig_idx, k),
            )
            for var in i_derivs:
                cw.writer(fstream, f"amrex::Real {var} = 0.0;")
        cw.writer(
            fstream,
            f"const amrex::Real {_name('w', orig_idx, k)} ="
            f" {_name('eps', orig_idx, k)} * sc[{k}] * {inv_s};",
        )
        log_p = f"{log_peff} - {_name('logeps', orig_idx, k)}"
        if isinstance(collider.rate, cch.Chebyshev):
            # At the floor of Peff (no concentrations), Peff / eps is above
            # chebyshev_rate's floor for eps < 0.1: the polynomials would be
            # extrapolated there, and may overflow. Floor it with Peff.
            log_p = f"({log_peff} < {cch.LOG_FLOOR_CODE} ? {log_peff} : {log_p})"
        collider.rate.write(fstream, log_p, k_i, i_derivs)
        cw.writer(fstream, f"k_f += {_name('w', orig_idx, k)} * ({k_i} - {k_m});")
    if not derivatives:
        return

    # d k/d ln Peff at fixed weights, and d k/dT
    w_m = _name("wM", orig_idx)
    dlnpeffdt = _name("dlnPeffdT", orig_idx)
    cw.writer(
        fstream,
        f"const amrex::Real {w_m} ="
        f" {' - '.join(['1.0'] + [_name('w', orig_idx, k) for _, k in own])};",
    )
    cw.writer(fstream, f"const amrex::Real {dlnpeffdt} = invT + {dlnsdt};")
    dkdlnp = [f"{w_m} * {k_m} * {m_derivs[1]}"]
    dkdt = [f"{w_m} * {k_m} * ({m_derivs[0]} + {m_derivs[1]} * {dlnpeffdt})"]
    for collider, k in own:
        k_i = _name("k", orig_idx, k)
        w_i = _name("w", orig_idx, k)
        dlnkdt_i = _name("dlnkdT", orig_idx, k)
        dlnkdlnp_i = _name("dlnkdlnP", orig_idx, k)
        dkdlnp.append(f"{w_i} * {k_i} * {dlnkdlnp_i}")
        if _constant(collider):
            dkdt.append(f"{w_i} * {k_i} * ({dlnkdt_i} + {dlnkdlnp_i} * {dlnpeffdt})")
            dkdt.append(f"{w_i} * (-{dlnsdt}) * ({k_i} - {k_m})")
        else:
            dlneps = _name("dlneps", orig_idx, k)
            dkdt.append(
                f"{w_i} * {k_i} * ({dlnkdt_i} + {dlnkdlnp_i} *"
                f" ({dlnpeffdt} - {dlneps}))"
            )
            dkdt.append(f"{w_i} * ({dlneps} - {dlnsdt}) * ({k_i} - {k_m})")
    inv_k = _name("invk", orig_idx)
    cw.writer(fstream, f"const amrex::Real {inv_k} = k_f > 0.0 ? 1.0 / k_f : 0.0;")
    cw.writer(fstream, f"dlnkfdT = ({' + '.join(dkdt)}) * {inv_k};")
    # the weights' d w_i/d ln S = -w_i: sum_i w_i (k_i - k_M) = k_f - k_M
    cw.writer(
        fstream,
        f"dlnkfdlnP = ({' + '.join(dkdlnp)} - (k_f - {k_m})) * {inv_k};",
    )


def write_troe_rate_function(fstream):
    """Write troe_rate, a Troe falloff rate at ln P, for the LMR-R rates."""
    cw.writer(
        fstream,
        cw.comment(
            "A Troe falloff rate at ln P (Pa), of third-body concentration"
            " P / (R T), as Cantera's TroeRate: low and high are the Arrhenius"
            " expressions (ln A, b, Ea/R), troe the parameters (1 - A, 1/T3, A,"
            " 1/T1, T2). Also d ln k/dT at fixed P and d ln k/d ln P, for the"
            " Jacobian."
        ),
    )
    ln10 = cu.real_literal(cc.LN10)
    lines = [
        "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real troe_rate("
        "const amrex::Real logP, const amrex::Real T, const amrex::Real logT,"
        " const amrex::Real invT, const amrex::Real (&low)[3],"
        " const amrex::Real (&high)[3], const amrex::Real (&troe)[5],"
        " amrex::Real& dlnkdT, amrex::Real& dlnkdlnP)",
        "{",
        "constexpr amrex::Real tiny = std::numeric_limits<amrex::Real>::min();",
        "const amrex::Real lnTiny = log(tiny);",
        "const amrex::Real lnkinf = high[0] + high[1] * logT - high[2] * invT;",
        cw.comment("ln Pr = ln(k0 [M] / kinf), [M] = P / (R T)"),
        "const amrex::Real lnPr = low[0] - high[0] + (low[1] - high[1]) * logT"
        " - (low[2] - high[2]) * invT + logP - logT"
        f" - {cu.real_literal(log(cc.R_si))};",
        cw.comment("Pr / (1 + Pr), without overflow"),
        "const amrex::Real frac = 1.0 / (1.0 + exp(-lnPr));",
        "const amrex::Real e3 = troe[0] * exp(-T * troe[1]);",
        "const amrex::Real e1 = troe[2] * exp(-T * troe[3]);",
        "const amrex::Real e2 = troe[4] != 0.0 ? exp(-troe[4] * invT) : 0.0;",
        "const amrex::Real Fcent = e3 + e1 + e2;",
        "const amrex::Real dFcentdT ="
        " -troe[1] * e3 - troe[3] * e1 + troe[4] * invT * invT * e2;",
        "const amrex::Real lnFcent = log(amrex::max(Fcent, tiny));",
        f"const amrex::Real L = lnFcent / {ln10};",
        f"const amrex::Real dLdT = Fcent > tiny ? dFcentdT / (Fcent * {ln10}) : 0.0;",
        f"const amrex::Real lpr = amrex::max(lnPr, lnTiny) / {ln10};",
        "const amrex::Real x = lpr - amrex::Real(0.4) - amrex::Real(0.67) * L;",
        "const amrex::Real n = amrex::Real(0.75) - amrex::Real(1.27) * L;",
        "const amrex::Real d = n - amrex::Real(0.14) * x;",
        "const amrex::Real f1 = x / d;",
        "const amrex::Real g = 1.0 / (1.0 + f1 * f1);",
        cw.comment("log10 F = L g, of lpr and L (x, n and d depend on L)"),
        "const amrex::Real dlgFdf1 = -2.0 * L * f1 * g * g;",
        "const amrex::Real df1dL ="
        " (-amrex::Real(0.67) * d + x * (amrex::Real(1.27) -"
        " amrex::Real(0.14) * amrex::Real(0.67))) / (d * d);",
        "const amrex::Real dlgFdlpr = lnPr > lnTiny ? dlgFdf1 * n / (d * d) : 0.0;",
        cw.comment(
            "ln k = ln kinf + ln Pr - ln(1 + Pr) + ln10 log10 F; at fixed P,"
            " d ln [M]/dT = -1/T"
        ),
        "dlnkdlnP = (1.0 - frac) + dlgFdlpr;",
        "const amrex::Real dlnk0dT = (low[1] + low[2] * invT) * invT;",
        "const amrex::Real dlnkinfdT = (high[1] + high[2] * invT) * invT;",
        "dlnkdT = dlnkinfdT + dlnkdlnP * (dlnk0dT - dlnkinfdT - invT)"
        f" + {ln10} * (g + dlgFdf1 * df1dL) * dLdT;",
        "return exp(lnkinf + lnFcent * g) * frac;",
        "}",
    ]
    for line in lines:
        cw.writer(fstream, line)
    cw.writer(fstream)


def _write_jacobian_terms(fstream, lmrr, species_info, orig_idx, all_dict):
    """Write an LMR-R rate's Jacobian terms through the concentrations, after q.

    Their part the same in every concentration column at constant volume,
    with d ln S/d C_k = 1/S, goes into dwdotdC. Also d ln k/d C_k =
    dlnkfdlnP * (eps_k - 1) / S, plus (k_k - k_M) eps_k / (S k) for a
    collider with its own rate (see _write_rate), into the listed colliders'
    columns: at constant pressure too (where the mixture is held fixed), but
    not in the approximation (Precond), which leaves them out, as it does
    the falloffs'.
    """
    rows = [(m, nu) for m, (_, nu) in sorted(all_dict.items()) if nu != 0]
    inv_s = _name("invS", orig_idx)
    for m, nu in rows:
        cpr.accumulate(fstream, f"dwdotdC[{m}]", nu, f"dlnkfdlnP * q * {inv_s}")
    colliders, own = _colliders(lmrr, species_info)
    if not colliders:
        return
    n_species = species_info.n_species
    own_ids = {k for _, k in own}
    cw.writer(fstream, "if (!Precond) {")
    for _, k in colliders:
        eps = _name("eps", orig_idx, k)
        dqdc = f"q * (dlnkfdlnP * ({eps} - 1.0) * {inv_s}"
        if k in own_ids:
            dqdc += (
                f" + ({_name('k', orig_idx, k)} - {_name('kM', orig_idx)})"
                f" * {eps} * {inv_s} * {_name('invk', orig_idx)}"
            )
        cw.writer(fstream, f"dqdci = {dqdc});")
        for m, nu in rows:
            cpr.accumulate(fstream, f"J[{k * (n_species + 1) + m}]", nu, "dqdci")
    cw.writer(fstream, "}")


@dataclasses.dataclass
class LmrrTroe(cpr.PressureRate):
    """A Troe falloff rate of an LMR-R rate (see lmrr_params).

    low and high are the low- and high-pressure Arrhenius expressions, as
    (ln A, b, Ea/R) with A in base units; coeffs are the Troe parameters as
    (1 - A, 1/T3, A, 1/T1, T2), as Cantera evaluates them: a term of
    T3 or T1 = 0 is dropped (its weight 0), as is that of T2 = 0.
    """

    low: tuple
    high: tuple
    coeffs: tuple

    def device_functions(self):
        """Return the device functions the rate calls: troe_rate."""
        return ("troe",)

    def write(self, fstream, log_pressure, target, derivatives):
        """Write target = troe_rate(...) at log_pressure."""
        cw.writer(fstream, "{")
        for name, values in (
            ("low", self.low),
            ("high", self.high),
            ("troe_fc", self.coeffs),
        ):
            cw.writer(
                fstream,
                f"const amrex::Real {name}[{len(values)}] ="
                f" {{{', '.join(cu.real_literal(v) for v in values)}}};",
            )
        if derivatives is None:
            cw.writer(fstream, "amrex::Real dlnkdT_troe = 0.0;")
            cw.writer(fstream, "amrex::Real dlnkdlnP_troe = 0.0;")
            derivatives = ("dlnkdT_troe", "dlnkdlnP_troe")
        cw.writer(
            fstream,
            f"{target} = troe_rate({log_pressure}, T, logT, invT, low, high,"
            f" troe_fc, {derivatives[0]}, {derivatives[1]});",
        )
        cw.writer(fstream, "}")


@dataclasses.dataclass
class LmrrCollider:
    """A collider of an LMR-R rate other than the reference M (see lmrr_params).

    Its efficiency relative to M, A T^b exp(-ea/T) (ea = Ea/R, K), and its
    own rate: a cpr.PressureRate (cu.PlogTables, LmrrTroe), or None if it
    takes M's.
    """

    symbol: str
    a: float
    b: float
    ea: float
    rate: object = None


@dataclasses.dataclass
class Lmrr(cpr.PressureRate):
    """An LMR-R rate (see lmrr_params): M's rate, and the other colliders.

    The rates of M and of the colliders are PressureRates, at the effective
    pressure (write_reaction_rate). An LMR-R rate is a reaction's only: it
    is not a collider's (no write).
    """

    m_rate: object
    colliders: list

    def device_functions(self):
        """Return the device functions of M's and the colliders' rates."""
        rates = [self.m_rate] + [c.rate for c in self.colliders if c.rate]
        return tuple(sorted({f for r in rates for f in r.device_functions()}))

    def write_reaction_rate(self, fstream, species_info, orig_idx, derivatives=False):
        """Write k_f (see _write_rate)."""
        _write_rate(fstream, self, species_info, orig_idx, derivatives)

    def write_jacobian_terms(self, fstream, species_info, orig_idx, all_dict):
        """Write the Jacobian terms through the concentrations (see the module)."""
        _write_jacobian_terms(fstream, self, species_info, orig_idx, all_dict)


def lmrr_params(reaction, dim):
    """Return the RateParams of an LMR-R rate (Cantera's linear-Burke).

    The reduced-pressure linear mixture rule of Burke and coworkers (Lei and
    Burke, JPCA 2018; Singal et al., PROCI 40, 2024), as Cantera evaluates
    it. With the efficiencies eps_k(T) relative to the reference collider M
    (1 for M and for the species not listed), S = sum_k eps_k C_k and the
    effective pressure Peff = S R T,

        k = sum_i w_i k_i(T, Peff / eps_i) + (1 - sum_i w_i) k_M(T, Peff),

    over the colliders i with their own rate, of weights w_i = eps_i C_i / S.
    A collider given by its efficiency alone takes M's rate at Peff, so with
    only those k = k_M(T, Peff). The rates are PLOG tables (plog_tables),
    Chebyshev fits (cch.Chebyshev) or Troe falloffs (LmrrTroe), whose
    third-body concentration is Peff / (R T). The efficiencies are given as
    such (efficiency, M's 1) or as eig0, each relative to M's. The rule is
    always at the runtime pressure: a fixed PLOG pressure does not apply to
    it.
    """
    import cantera as ct

    equation = reaction.equation
    colliders = reaction.input_data["colliders"]
    # Cantera's input data are in SI (Pa, kmol, m, J/kmol)
    ctuc = cu.prefactor_units(cc.ureg("kmol/m**3"), 1 - dim)
    low_ctuc = cu.prefactor_units(cc.ureg("kmol/m**3"), -dim)
    aeuc = cu.activation_energy_units()
    j_kmol_k = cc.R_si * 1e3

    def arrhenius(params, units, name):
        if params["A"] <= 0:
            raise ValueError(f"{equation}: collider {name}: a Troe rate needs A > 0")
        ((pef, beta, ea_r),) = cu.plog_arrhenius(
            [ct.ArrheniusRate(params["A"], params["b"], params["Ea"])], units, aeuc
        )
        return (log(pef), beta, ea_r)

    def rate(collider):
        name = collider["name"]
        kind = collider.get("type")
        if kind == "pressure-dependent-Arrhenius":
            rates = [
                (r["P"], ct.ArrheniusRate(r["A"], r["b"], r["Ea"]))
                for r in collider["rate-constants"]
            ]
            return cu.PlogTables(cu.plog_tables(rates, ctuc, aeuc))
        if kind == "Chebyshev":
            fit = {
                key: collider[key]
                for key in ("type", "temperature-range", "pressure-range", "data")
            }
            return cch.chebyshev_params(ct.ReactionRate.from_dict(fit), ctuc)
        if kind == "falloff" and "Troe" in collider:
            troe = collider["Troe"]

            def weight_rate(weight, t):
                # Cantera drops the term of |T| < SmallNumber
                return (0.0, 0.0) if abs(t) < 1e-300 else (weight, 1.0 / t)

            a = troe["A"]
            return LmrrTroe(
                arrhenius(collider["low-P-rate-constant"], low_ctuc, name),
                arrhenius(collider["high-P-rate-constant"], ctuc, name),
                (
                    *weight_rate(1.0 - a, troe["T3"]),
                    *weight_rate(a, troe["T1"]),
                    troe.get("T2", 0.0),
                ),
            )
        raise NotImplementedError(
            f"{equation}: collider {name}: CEPTR supports LMR-R rates given as"
            " PLOG (pressure-dependent-Arrhenius), Chebyshev or Troe falloff, not"
            f" {kind or 'none'}"
        )

    key = "eig0" if "eig0" in colliders[0] else "efficiency"
    ref = colliders[0][key] if key == "eig0" else {"A": 1.0, "b": 0.0, "Ea": 0.0}
    others = []
    for collider in colliders[1:]:
        eff = collider[key]
        a = eff["A"] / ref["A"]
        if a < 0:
            raise ValueError(f"{equation}: negative efficiency of {collider['name']}")
        others.append(
            LmrrCollider(
                collider["name"],
                a,
                eff["b"] - ref["b"],
                (eff["Ea"] - ref["Ea"]) / j_kmol_k,
                rate(collider) if "type" in collider else None,
            )
        )
    return cu.RateParams(
        dim,
        False,
        False,
        False,
        None,
        pef=None,
        beta=0.0,
        ae=None,
        rate=Lmrr(rate(colliders[0]), others),
    )
