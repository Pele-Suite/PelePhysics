"""Utility functions used across ceptr."""

import dataclasses
from collections import Counter
from itertools import pairwise
from math import exp, isclose, log, log10

import numpy as np
import symengine as sme

import ceptr.constants as cc
import ceptr.reaction_info as cri
import ceptr.writer as cw

# Largest |exponent| allowed for an exp(-g/RT) factor or a partial product of
# such factors in the Kc product form (double overflows at about 709), and
# temperature range on which it is checked (see kc_product_plan). Below
# KC_T_LOW, which is under the validity range of the thermo polynomials, the
# exp of the summed exponent is always used.
KC_PRODUCT_LIMIT = 600.0
KC_T_LOW = 200.0
KC_T_HIGH = 10000.0


def intersection(lst1, lst2):
    """Return the items of lst1 that are in lst2, once each, in lst1's order."""
    in_lst2 = set(lst2)
    return list(dict.fromkeys(x for x in lst1 if x in in_lst2))


def format_number(value):
    """Format a stoichiometric coefficient, order or exponent for C++.

    Integral values keep the fixed format ("2.000000"); others get full
    precision instead of six decimals.
    """
    value = float(value)
    return f"{value:f}" if value.is_integer() else f"{value:.15g}"


def real_literal(value):
    """Format a rate parameter as a C++ floating-point literal.

    Full precision, as .15g, but never an integer literal: 38000000000 is
    not a float exactly, and clang warns when one converts to a
    single-precision amrex::Real (-Wimplicit-const-int-float-conversion).
    """
    text = f"{value:.15g}"
    return text if any(c in text for c in ".eEn") else f"{text}.0"


def sc_cutoff(exponent):
    """Return cutoff for sc when using a fractional exponent.

    As amrex::Real, so that amrex::max takes it with sc in single precision too.
    """
    if exponent < 0:
        return "amrex::Real(1e-16)"
    else:
        return "amrex::Real(0.0)"


def qss_sorted_phase_space(mechanism, species_info, reaction, reagents, syms=None):
    """Get string of phase space."""
    record_symbolic_operations = True
    if syms is None:
        record_symbolic_operations = False

    if bool(reaction.orders):
        list_ord = list(reaction.orders.keys())
        for spec in list_ord:
            if spec not in reagents:
                reagents[spec] = 0.0

    reagents = with_explicit_collider(reaction, reagents)
    phi = []
    if record_symbolic_operations:
        phi_smp = []
    dict_species = {v: i for i, v in enumerate(species_info.all_species_list)}
    sorted_reagents = sorted(reagents.keys(), key=lambda v: dict_species[v])
    n_species = species_info.n_species

    for symbol in sorted_reagents:
        coefficient = reagents[symbol]
        if bool(reaction.orders):
            order = reaction.orders[symbol]
        else:
            order = coefficient
        if symbol in species_info.qssa_species_list:
            if float(order) == 1.0:
                conc = f"sc_qss[{species_info.ordered_idx_map[symbol] - n_species}]"
                if record_symbolic_operations:
                    conc_smp = syms.sc_qss_smp[
                        species_info.ordered_idx_map[symbol] - n_species
                    ]
            else:
                if order.is_integer():
                    conc = "*".join(
                        [f"sc_qss[{species_info.ordered_idx_map[symbol] - n_species}]"]
                        * int(order)
                    )
                elif float(order) == 0.5:
                    conc = (
                        "std::sqrt(amrex::max(sc_qss"
                        f"[{species_info.ordered_idx_map[symbol] - n_species}],"
                        f" {sc_cutoff(0.5)}))"
                    )
                else:
                    conc = (
                        "pow(amrex::max(sc_qss"
                        f"[{species_info.ordered_idx_map[symbol] - n_species}],"
                        f" {sc_cutoff(order)}), {format_number(order)})"
                    )
                if record_symbolic_operations:
                    conc_smp = pow(
                        syms.sc_qss_smp[
                            species_info.ordered_idx_map[symbol] - n_species
                        ],
                        float(order),
                    )
            phi += [conc]
            if record_symbolic_operations:
                phi_smp += [conc_smp]
        else:
            if float(order) == 1.0:
                conc = f"sc[{species_info.ordered_idx_map[symbol]}]"
                if record_symbolic_operations:
                    conc_smp = syms.sc_smp[species_info.ordered_idx_map[symbol]]
            else:
                if float(order) == 2.0:
                    conc = (
                        f"(sc[{species_info.ordered_idx_map[symbol]}] *"
                        f" sc[{species_info.ordered_idx_map[symbol]}])"
                    )
                    if record_symbolic_operations:
                        conc_smp = (
                            syms.sc_smp[species_info.ordered_idx_map[symbol]]
                            * syms.sc_smp[species_info.ordered_idx_map[symbol]]
                        )
                elif order.is_integer():
                    conc = "*".join(
                        [f"sc[{species_info.ordered_idx_map[symbol]}]"] * int(order)
                    )
                    if record_symbolic_operations:
                        conc_smp = syms.sc_smp[
                            species_info.ordered_idx_map[symbol]
                        ] ** int(order)
                elif float(order) == 0.5:
                    conc = (
                        f"std::sqrt(amrex::max(sc[{species_info.ordered_idx_map[symbol]}],"
                        f" {sc_cutoff(0.5)}))"
                    )
                    if record_symbolic_operations:
                        conc_smp = pow(
                            syms.sc_smp[species_info.ordered_idx_map[symbol]],
                            float(order),
                        )
                else:
                    conc = (
                        f"pow(amrex::max(sc[{species_info.ordered_idx_map[symbol]}],"
                        f" {sc_cutoff(order)}), {format_number(order)})"
                    )
                    if record_symbolic_operations:
                        conc_smp = pow(
                            syms.sc_smp[species_info.ordered_idx_map[symbol]],
                            float(order),
                        )
            phi += [conc]
            if record_symbolic_operations:
                phi_smp += [conc_smp]
    if not record_symbolic_operations:
        return "*".join(phi)
    else:
        if syms.remove_1:
            out_smp = 1
        else:
            out_smp = 1.0
        for phi_val_smp in phi_smp:
            out_smp *= phi_val_smp
        out_smp = syms.convert_symb_to_int(out_smp)
        return "*".join(phi), out_smp


def low_pressure_pef(reaction, dim):
    """Return a falloff's low-pressure pre-exponential factor, in base units.

    k_0 is one concentration order above k_inf, whose reaction order (without
    the collider) is dim.
    """
    ctuc = prefactor_units(cc.ureg("kmol/m**3"), -dim)
    return (reaction.rate.low_rate.pre_exponential_factor * ctuc).to_base_units()


def phase_space_units(reagents):
    """Return dimension for phase space."""
    dim = 0.0
    for _, coefficient in reagents.items():
        dim += float(coefficient)
    return dim


def prefactor_units(units, exponent):
    """Return prefactor units."""
    return units**exponent / cc.ureg.second


def activation_energy_units():
    """Return activation energy units."""
    return cc.ureg.cal / cc.ureg.mole


def is_remove_forward(reaction_info, idx):
    """Return if the reaction is in the removed list."""
    return idx in reaction_info.remove_id_list


def mole_change(reaction):
    """Return the moles of products minus the moles of reactants."""
    dim = 0
    for coefficient in reaction.reactants.values():
        dim -= coefficient
    for coefficient in reaction.products.values():
        dim += coefficient
    return dim


def refc_power(power, syms=None):
    """Return refC**power as a C++ expression, and as a symbol with syms.

    Negative powers are written with refCinv, and power 0 gives "".
    """
    base = "refC" if power > 0 else "refCinv"
    n = abs(power)
    is_int = float(n).is_integer()
    if n == 0:
        conversion = ""
    elif n == 1:
        conversion = base
    elif is_int:
        conversion = "(" + " * ".join([base] * int(n)) + ")"
    else:
        conversion = f"pow(amrex::max({base}, {sc_cutoff(n)}), {format_number(n)})"
    if syms is None:
        return conversion

    conversion_smp = 1 if syms.remove_1 else 1.0
    if n != 0:
        base_smp = syms.refC_smp if power > 0 else syms.refCinv_smp
        conversion_smp *= base_smp ** (int(n) if is_int else n)
    return conversion, syms.convert_symb_to_int(conversion_smp)


def fkc_conv_inv(reaction, syms=None):
    """Return the conversion of Kp to 1/Kc, refC**(-mole change)."""
    return refc_power(-mole_change(reaction), syms)


def kc_conv(reaction):
    """Return the conversion of Kp to Kc, refC**(mole change)."""
    return refc_power(mole_change(reaction))


def sorted_kc(mechanism, species_info, reaction):
    """Return sorted kc."""
    conv = kc_conv(reaction)
    expterm = kc_exp(mechanism, species_info, reaction, 1)
    if conv:
        return conv + " * " + expterm
    else:
        return expterm


def kc_net_coefficients(reaction):
    """Return the net stoichiometric coefficient (reactants - products)."""
    net = {}
    for symbol, coefficient in reaction.reactants.items():
        net[symbol] = net.get(symbol, 0.0) + coefficient
    for symbol, coefficient in reaction.products.items():
        net[symbol] = net.get(symbol, 0.0) - coefficient
    return {s: nu for s, nu in net.items() if nu != 0.0}


def gibbs_rt(mechanism, symbol, temperatures):
    """Return g/(RT) of a species at the given temperatures.

    Uses the species thermo polynomials, extrapolated outside their range
    exactly as the generated gibbs() does.
    """
    import cantera as ct

    thermo = mechanism.species(symbol).thermo
    return np.array(
        [
            thermo.h(t) / (ct.gas_constant * t) - thermo.s(t) / ct.gas_constant
            for t in temperatures
        ]
    )


def kc_product_plan(mechanism, species_info):
    """Decide where Kc can be written as a product of exp(-g/RT) factors.

    A product of per-species factors equals exp of the summed exponent, but
    the factors and the partial products can overflow where the sum does
    not (|g/RT| grows like 1/T at low temperature, with either sign). The
    product form is therefore used only on a temperature interval
    [t_low, t_high] on which every factor, and every partial product in the
    chosen factor order, stays below exp(KC_PRODUCT_LIMIT). The interval and
    the orders are checked on a temperature grid here, when the code is
    generated. Outside the interval, and in single precision, the generated
    code falls back to the exp of the summed exponent.

    Returns (t_low, t_high, orders), where orders maps a reaction's net
    coefficients to its ordered factors [(symbol, +-1), ...] for sign = -1
    (+1: inv_ge, -1: ge), or to None if no safe order was found.
    """
    if getattr(species_info, "kc_plan", None) is not None:
        return species_info.kc_plan

    grid = np.concatenate(
        [np.arange(KC_T_LOW, 1000.0, 1.0), np.arange(1000.0, KC_T_HIGH + 1.0, 10.0)]
    )
    species = species_info.nonqssa_species_list + species_info.qssa_species_list
    g = {s: gibbs_rt(mechanism, s, grid) for s in species}

    # Contiguous temperature interval around 1000 K where all |g/RT| are small
    ok = np.max(np.abs(np.array(list(g.values()))), axis=0) <= KC_PRODUCT_LIMIT
    mid = int(np.searchsorted(grid, 1000.0))
    lo = mid
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = mid
    while hi < len(grid) - 1 and ok[hi + 1]:
        hi += 1
    if not ok[mid]:
        species_info.kc_plan = (None, None, {})
        return species_info.kc_plan
    window = slice(lo, hi + 1)

    orders = {}
    for reaction in mechanism.reactions():
        net = kc_net_coefficients(reaction)
        key = tuple(sorted(net.items()))
        if key in orders or not all(float(nu).is_integer() for nu in net.values()):
            continue
        # exp(-sum(nu * g)): nu > 0 -> ge (exponent -g), nu < 0 -> inv_ge (+g)
        factors = []
        for symbol in sorted(net, key=lambda s: species_info.ordered_idx_map[s]):
            nu = int(net[symbol])
            factors += [(symbol, -1 if nu > 0 else 1)] * abs(nu)
        partial = np.zeros(hi + 1 - lo)
        order, worst = [], 0.0
        while factors:
            # greedy: next factor keeping the partial exponent smallest
            best = min(
                range(len(factors)),
                key=lambda k: np.max(
                    np.abs(partial + factors[k][1] * g[factors[k][0]][window])
                ),
            )
            symbol, direction = factors.pop(best)
            partial = partial + direction * g[symbol][window]
            worst = max(worst, float(np.max(np.abs(partial))))
            order.append((symbol, direction))
        orders[key] = order if worst <= KC_PRODUCT_LIMIT else None

    species_info.kc_plan = (float(grid[lo]), float(grid[hi]), orders)
    return species_info.kc_plan


def species_ref(species_info, symbol, array):
    """Return the C++ element of a per-species array: array[i] or array_qss[i]."""
    i = species_info.ordered_idx_map[symbol]
    if symbol in species_info.qssa_species_list:
        return f"{array}_qss[{i - species_info.n_species}]"
    return f"{array}[{i}]"


def only_qss_species(species_info, reaction):
    """Return whether all the species of a reaction are QSS species."""
    return all(
        s in species_info.qssa_species_list
        for s in {**reaction.reactants, **reaction.products}
    )


def kc_exp_parts(mechanism, species_info, reaction, sign):
    """Return (product form or None, exp form) of exp(sign * kc exponent).

    The exponent is sorted_kc_exp_arg: sum(nu * g_RT) over reactants minus
    the same over products. The product form uses ge[i] = exp(-g_RT[i]) and
    inv_ge[i] = 1 / ge[i] (ge_qss / inv_ge_qss for QSS species); it is None
    for reactions with non-integer net coefficients or without a safe factor
    order (see kc_product_plan).
    """
    exparg = sorted_kc_exp_arg(mechanism, species_info, reaction)
    exp_form = f"exp({exparg})" if sign > 0 else f"exp(-({exparg}))"
    _, _, orders = kc_product_plan(mechanism, species_info)
    order = orders.get(tuple(sorted(kc_net_coefficients(reaction).items())))
    if not order:
        return None, exp_form

    def ref(symbol, direction):
        return species_ref(
            species_info, symbol, "inv_ge" if direction * -sign > 0 else "ge"
        )

    return " * ".join(ref(s, d) for s, d in order), exp_form


def kc_exp(mechanism, species_info, reaction, sign):
    """Return exp(sign * kc exponent) as C++ code.

    Uses the product of shared exp(-g/RT) factors when kc_fast (see
    write_gibbs_exp) holds, and the exp of the summed exponent otherwise.
    """
    product, exp_form = kc_exp_parts(mechanism, species_info, reaction, sign)
    if product is None:
        return exp_form
    return f"(kc_fast ? ({product}) : {exp_form})"


def write_gibbs_exp(fstream, mechanism, species_info, g_rt="g_RT", g_rt_qss="g_RT_qss"):
    """Write kc_fast and the per-species exp(-g/RT) factors used by kc_exp."""
    t_low, t_high, _ = kc_product_plan(mechanism, species_info)
    if t_low is None:
        cw.writer(fstream, "constexpr bool kc_fast = false;")
    else:
        cw.writer(
            fstream,
            cw.comment(
                "Kc from shared exp(-g/RT) factors where no factor or partial"
                " product can overflow (checked by CEPTR on this T range);"
                " exp of the sum otherwise and in single precision"
            ),
        )
        cw.writer(
            fstream,
            "const bool kc_fast = sizeof(amrex::Real) == sizeof(double) &&"
            f" T >= {t_low:.1f} && T <= {t_high:.1f};",
        )
    for n, src, sfx in (
        (species_info.n_species, g_rt, ""),
        (species_info.n_qssa_species, g_rt_qss, "_qss"),
    ):
        if n == 0:
            continue
        # Unused when every reaction reading them is irreversible
        cw.writer(
            fstream,
            f"[[maybe_unused]] amrex::Real ge{sfx}[{n}] = {{}}, inv_ge{sfx}[{n}] = {{}};",
        )
        cw.writer(fstream, "if (kc_fast) {")
        cw.writer(fstream, f"for (int i = 0; i < {n}; ++i) {{")
        cw.writer(fstream, f"ge{sfx}[i] = exp(-{src}[i]);")
        cw.writer(fstream, f"inv_ge{sfx}[i] = 1.0 / ge{sfx}[i];")
        cw.writer(fstream, "}")
        cw.writer(fstream, "}")


def sorted_kc_exp_arg(mechanism, species_info, reaction, syms=None):
    """Return the kc exponent argument, sum(nu * g_RT) over the species.

    nu is the net coefficient (reactants minus products, kc_net_coefficients),
    so a species on both sides, such as a catalyst, appears once or not at
    all. The terms are in species order, the non-QSS species first. With syms,
    also return the sympy expression.
    """
    idx = species_info.ordered_idx_map
    dg = ""
    dg_smp = 0
    for symbol, nu in sorted(
        kc_net_coefficients(reaction).items(), key=lambda kv: idx[kv[0]]
    ):
        sign = " + " if nu > 0 else " - "
        coefficient = "" if abs(nu) == 1.0 else f"{format_number(abs(nu))}*"
        dg += f"{sign}{coefficient}{species_ref(species_info, symbol, 'g_RT')}"
        if syms:
            if symbol in species_info.qssa_species_list:
                ref_smp = syms.g_RT_qss_smp[idx[symbol] - species_info.n_species]
            else:
                ref_smp = syms.g_RT_smp[idx[symbol]]
            dg_smp += syms.convert_symb_to_int(nu) * ref_smp

    # A reaction whose terms all cancel has Kc = 1
    exparg = "0.0" if not dg else (dg[3:] if dg[1] == "+" else "-" + dg[3:])
    if syms:
        return exparg, syms.convert_symb_to_int(dg_smp)
    return exparg


# Floor of a falloff collider concentration that can be zero (see
# has_collider_floor), and of any collider whose logarithm enters ln(Pr) (see
# ln_collider), so that the reduced pressure stays finite, as Cantera keeps
# Pr positive. As amrex::Real for amrex::max in single precision.
COLLIDER_FLOOR = 1e-20
COLLIDER_FLOOR_CODE = f"amrex::Real({COLLIDER_FLOOR:g})"


def floored_collider(var):
    """Return the C++ collider concentration var floored at COLLIDER_FLOOR."""
    return f"amrex::max({var}, {COLLIDER_FLOOR_CODE})"


# Temperature range (K) in which a summed PLOG expression must be positive
PLOG_CHECK_TEMPERATURES = (200.0, 10000.0)


def collider_coefficients(reaction):
    """Return the collider concentration of a reaction as coefficients.

    Cantera gives every species the default efficiency d unless the species is
    listed in the efficiencies, so the collider concentration is

        [M] = d * mixture + sum_k (eff_k - d) * [k].

    A falloff reaction with one specific collider, such as
    H + O2 (+N2) <=> HO2 (+N2), is stored as efficiencies {N2: 1} with d = 0,
    which gives [M] = [N2]. Return d and the nonzero eff_k - d by species.
    """
    third_body = reaction.third_body
    default = third_body.default_efficiency
    coefficients = {
        symbol: efficiency - default
        for symbol, efficiency in third_body.efficiencies.items()
        if efficiency != default
    }
    return default, coefficients


def is_explicit_collider(reaction):
    """Return whether a three-body reaction without falloff names its collider.

    A + B + H2O <=> AB + H2O is stored as efficiencies {H2O: 1} with default
    efficiency 0. CEPTR then treats H2O like a reactant in the rates of
    progress instead of computing a collider concentration. This does not
    apply to falloff reactions: there the collider enters the reduced
    pressure, see collider_coefficients.
    """
    third_body = reaction.third_body
    if third_body is None or reaction.rate.type == "falloff":
        return False
    efficiencies = third_body.efficiencies
    return (
        isclose(third_body.default_efficiency, 0.0)
        and len(efficiencies) == 1
        and isclose(next(iter(efficiencies.values())), 1.0)
    )


def with_explicit_collider(reaction, reagents):
    """Return the reagents, with the explicit collider added if there is one.

    For an explicit collider (see is_explicit_collider), the collider enters
    the rate of progress like a reagent.
    """
    if not is_explicit_collider(reaction):
        return reagents
    return dict(Counter(reagents) + Counter(reaction.third_body.efficiencies))


def has_collider_floor(reaction):
    """Return whether the collider concentration of a falloff can be zero.

    With default efficiency 0, as in H + O2 (+N2) <=> HO2 (+N2), the collider
    concentration is zero where the colliders are absent, and log10 of the
    reduced pressure would be -inf. The generated code floors it at
    COLLIDER_FLOOR.
    """
    return reaction.rate.type == "falloff" and isclose(
        reaction.third_body.default_efficiency, 0.0
    )


def write_collider(fstream, lhs, var, alpha, reaction):
    """Write `lhs = alpha;`, the collider concentration alpha into var.

    lhs declares or names var. A falloff whose collider concentration can be
    zero (see has_collider_floor) floors var at COLLIDER_FLOOR.
    """
    cw.writer(fstream, f"{lhs} = {alpha};")
    if has_collider_floor(reaction):
        cw.writer(fstream, f"{var} = {floored_collider(var)};")


def collider_concentration(
    species_info, reaction, syms=None, qss_species=False, int_coefficients=False
):
    """Write the collider concentration of a reaction, see collider_coefficients.

    With qss_species, QSS species enter through sc_qss. Without it, they are
    left out, because their concentrations are not known where this is used
    (QSS coefficients, Jacobian): with the default efficiency 1 their
    efficiency is then ignored, and with any other default efficiency this
    raises an error, since they could be the whole collider. With syms, the
    symbolic expression is returned too, with int_coefficients converting
    integral coefficients to int.
    """
    if reaction.third_body is None:
        raise ValueError(
            f"No collider concentration for reaction without a third body:"
            f" {reaction.equation}"
        )
    default, coefficients = collider_coefficients(reaction)

    def number(value):
        return syms.convert_symb_to_int(value) if int_coefficients else value

    alpha = []
    alpha_smp = []
    if default != 0:
        alpha.append("mixture" if default == 1 else f"({default:.15g})*mixture")
        if syms is not None:
            alpha_smp.append(
                syms.mixture_smp if default == 1 else number(default) * syms.mixture_smp
            )
    dict_species = {v: i for i, v in enumerate(species_info.all_species_list)}
    n_species = species_info.n_species
    for symbol in sorted(coefficients, key=dict_species.get):
        coefficient = coefficients[symbol]
        idx = species_info.ordered_idx_map[symbol]
        if symbol not in species_info.qssa_species_list:
            conc = f"sc[{idx}]"
            conc_smp = syms.sc_smp[idx] if syms is not None else None
        elif qss_species:
            conc = f"sc_qss[{idx - n_species}]"
            conc_smp = syms.sc_qss_smp[idx - n_species] if syms is not None else None
        elif default == 1:
            continue
        else:
            raise NotImplementedError(
                f"Reaction {reaction.equation}: the collider {symbol} is a QSS"
                f" species, which is not supported with default efficiency"
                f" {default:g}"
            )
        alpha.append(conc if coefficient == 1 else f"({coefficient:.15g})*{conc}")
        if syms is not None:
            alpha_smp.append(
                conc_smp if coefficient == 1 else number(coefficient) * conc_smp
            )
    if not alpha:
        alpha = ["0.0"]
    alpha = " + ".join(alpha).replace("+ -", "- ")
    if syms is None:
        return alpha
    enhancement_smp = sum(alpha_smp, 0.0)
    if int_coefficients:
        enhancement_smp = syms.convert_symb_to_int(enhancement_smp)
    return alpha, enhancement_smp


def enhancement_d(mechanism, species_info, reaction, syms=None):
    """Write the collider concentration without QSS species."""
    return collider_concentration(
        species_info, reaction, syms, qss_species=False, int_coefficients=True
    )


def has_enhancement(reaction):
    """Return whether the rate of a reaction has a third-body enhancement."""
    if reaction.rate.type == "falloff":
        return True
    if cri.is_lmrr(reaction):
        # the colliders enter through the effective pressure (see lmrr_params)
        return False
    # An explicit collider is in the phase space (see is_explicit_collider)
    return reaction.third_body is not None and not is_explicit_collider(reaction)


def shared_enhancements(reactions, enhancement):
    """Name the enhancements that more than one of the reactions uses.

    reactions are those a function writes, and enhancement(reaction) gives
    the C++ expression of a reaction's enhancement. Returns a dict from each
    expression used by several reactions to the name of the variable that
    holds it (write it with write_shared_enhancements).
    """
    counts = Counter(enhancement(r) for r in reactions if has_enhancement(r))
    shared = [expr for expr, count in counts.items() if count > 1]
    return {expr: f"tb{i}" for i, expr in enumerate(shared)}


# Temperatures (K) over which Fcent's exponentials are folded when they are
# exactly 0 or 1 in double precision (then also in single precision)
FOLD_TEMPERATURES = (1.0, 1.0e6)


def exp_neg_constant(x_min, x_max):
    """Return exp(-x) when it is exactly 0.0 or 1.0 for all x in [x_min, x_max].

    exp(-x) underflows to 0 beyond 745.2 and rounds to 1 below 2**-54;
    None otherwise.
    """
    if x_min >= 746.0:
        return 0.0
    if 0.0 <= x_min and x_max <= 2.0**-55:
        return 1.0
    return None


def literal(x):
    """Return the value C++ reads from a number printed with %.15g."""
    return float(f"{x:.15g}")


def fcent_folds(troe):
    """Return how Fcent's exponentials fold: 0.0, 1.0, or None where T matters.

    The terms are exp(-T/T3), exp(-T/T1) and exp(-T2/T) of the Troe
    coefficients (a, T3, T1[, T2]). Absent ones (T3 or T1 of 0, no T2) are
    0.0; the others fold when they are exactly 0 or 1 at every temperature
    of FOLD_TEMPERATURES, as sentinel T3, T1 or T2 such as 1e-30 or 1e30
    make them.
    """
    t_min, t_max = FOLD_TEMPERATURES
    folds = [
        0.0 if abs(t) <= 1.0e-100 else exp_neg_constant(t_min / t, t_max / t)
        for t in troe[1:3]
    ]
    if len(troe) == 4:
        folds.append(exp_neg_constant(troe[3] / t_max, troe[3] / t_min))
    else:
        folds.append(0.0)
    return folds


def troe_fcent(troe):
    """Return the C++ Fcent of Troe coefficients (a, T3, T1[, T2]), and its value.

    Exponentials that are exactly 0 or 1 at every temperature are folded
    (see fcent_folds), which leaves the result bit-identical. The value is
    the double Fcent evaluates to when nothing in it depends on T, None
    otherwise.
    """
    e1, e2, e3 = fcent_folds(troe)
    a = troe[0]
    # (coefficient, the term while it depends on T, how it folds)
    terms = [
        (
            1.0 - a,
            lambda: f"{1.0 - a:.15g} * exp(-T * {real_literal(1 / troe[1])})",
            e1,
        ),
        (a, lambda: f"{a:.15g} * exp(-T * {real_literal(1 / troe[2])})", e2),
        (1.0, lambda: f"exp({real_literal(-troe[3])} * invT)", e3),
    ]
    kept = [(c, term, e) for c, term, e in terms if c != 0 and e != 0.0]
    expression = " + ".join(term() if e is None else f"{c:.15g}" for c, term, e in kept)
    if any(e is None for _, _, e in kept):
        return expression, None
    return expression or "0.0", sum(literal(c) for c, _, _ in kept)


def ln_fcent(troe, fcent_names=None):
    """Return the C++ ln(Fcent) of Troe coefficients.

    The name of a shared logarithm (see declare_shared_fcents), or log(Fcent),
    of the folded constant when Fcent does not depend on T: its logarithm
    is left to the target, as before folding, for the same result.
    """
    name = (fcent_names or {}).get(tuple(troe))
    if name:
        return name
    expression, value = troe_fcent(troe)
    if value is not None:
        # log of the folded constant, which the target evaluates as before
        return f"log({value!r})"
    return f"log({expression})"


def declare_shared_fcents(fstream, reactions):
    """Declare ln(Fcent) once for the Troe coefficients several reactions share.

    reactions are those the function writes. Fcent depends only on T and
    the coefficients; those that do not depend on T (see ln_fcent) are
    not declared. Returns a dict from the coefficients to the name.
    """
    counts = Counter(
        tuple(r.rate.falloff_coeffs) for r in reactions if uses_log_reduced_pressure(r)
    )
    names = {}
    lines = []
    for troe, count in counts.items():
        expression, value = troe_fcent(troe)
        if count > 1 and value is None:
            names[troe] = f"lnFcent{len(names)}"
            lines.append(f"const amrex::Real {names[troe]} = log({expression});")
    if lines:
        cw.writer(
            fstream,
            cw.comment("ln(Fcent) of Troe coefficients used by several reactions"),
        )
        for line in lines:
            cw.writer(fstream, line)
        cw.writer(fstream)
    return names


def troe_smp(troe, redp_smp, syms):
    """Return the symbolic F_troe, the Troe broadening factor, of redp_smp."""
    int_smp = 0
    if abs(troe[1]) > 1.0e-100 and 1.0 - troe[0] != 0:
        first_factor = syms.convert_number_to_int(1.0 - troe[0])
        second_factor = syms.convert_number_to_int(-1 / troe[1])
        int_smp += first_factor * sme.exp(syms.T_smp * second_factor)
    if abs(troe[2]) > 1.0e-100 and troe[0] != 0:
        first_factor = syms.convert_number_to_int(troe[0])
        second_factor = syms.convert_number_to_int(-1 / troe[2])
        int_smp += first_factor * sme.exp(syms.T_smp * second_factor)
    if len(troe) == 4:
        first_factor = syms.convert_number_to_int(-troe[3])
        int_smp += sme.exp(first_factor * syms.invT_smp)
    log_pred_smp = sme.log(redp_smp, 10)
    log_fcent_smp = sme.log(int_smp, 10)
    troe_c_smp = -0.4 - 0.67 * log_fcent_smp
    troe_n_smp = 0.75 - 1.27 * log_fcent_smp
    blend_smp = (troe_c_smp + log_pred_smp) / (
        troe_n_smp - 0.14 * (troe_c_smp + log_pred_smp)
    )
    return 10 ** (log_fcent_smp / (1.0 + blend_smp * blend_smp))


def write_troe(fstream, troe, fcent_names=None):
    """Declare F_troe, the Troe broadening factor, from lnPred = ln(redP).

    The blending is written in natural logarithms: with c = -0.4 - 0.67
    log10(Fcent) and n = 0.75 - 1.27 log10(Fcent), multiplying c, n and
    log10(Pr) by ln(10) leaves troe = (c + log10(Pr)) / (n - 0.14 (c +
    log10(Pr))) unchanged and turns 10^(log10(Fcent) / (1 + troe^2)) into
    exp(ln(Fcent) / (1 + troe^2)).
    """
    cw.writer(fstream, f"const amrex::Real lnFcent = {ln_fcent(troe, fcent_names)};")
    cw.writer(
        fstream,
        f"const amrex::Real troe_cp = {-0.4 * cc.LN10!r} - 0.67 * lnFcent + lnPred;",
    )
    cw.writer(
        fstream,
        f"const amrex::Real troe = troe_cp / ({0.75 * cc.LN10!r} - 1.27 * lnFcent"
        " - 0.14 * troe_cp);",
    )
    cw.writer(fstream, "const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));")


def write_falloff(
    fstream, declare, alpha, reaction, rp, k_f, log_names=(), fcent_names=None
):
    """Write Corr, the collider concentration alpha times a falloff's blending.

    Every rate writer's falloff: declare says whether to declare Corr here
    (comp_qfqr declares it once for all reactions). The reduced pressure and
    the blending are const locals of a block of their own. A Troe falloff
    takes ln(Pr) from logarithms (see ln_reduced_pressure), and needs Corr
    only as the collider's logarithm when that is declared (see
    has_log_collider); a Lindemann falloff takes Pr from k_f, the name of
    k_inf (see reduced_pressure_code). rp holds the reaction's rate
    parameters (see rate_params), and fcent_names the shared ln(Fcent) (see
    declare_shared_fcents). CEPTR stops on SRI falloffs before writing.
    """
    if rp.is_troe and has_log_collider(alpha, reaction, log_names):
        if declare:
            cw.writer(fstream, "amrex::Real Corr;")
    else:
        write_collider(
            fstream, "amrex::Real Corr" if declare else "Corr ", "Corr", alpha, reaction
        )
    cw.writer(fstream, "{")
    if rp.is_troe:
        ln_pr = ln_reduced_pressure(
            reaction,
            ln_collider(alpha, reaction, log_names),
            rp.pef,
            rp.beta,
            rp.ae,
            rp.low_pef.m,
            rp.low_beta,
            rp.low_ae,
        )
        cw.writer(fstream, f"const amrex::Real lnPred = {ln_pr};")
        cw.writer(fstream, "const amrex::Real redP = exp(lnPred);")
        cw.writer(fstream, "const amrex::Real F = redP / (1.0 + redP);")
        write_troe(fstream, rp.falloff_coeffs, fcent_names)
        cw.writer(fstream, "Corr = F * F_troe;")
    elif rp.is_lindemann:
        redp = reduced_pressure_code("Corr", k_f, rp)
        cw.writer(fstream, f"const amrex::Real redP = {redp};")
        cw.writer(fstream, "Corr = redP / (1.0 + redP);")
    else:
        raise NotImplementedError(
            f"{rp.falloff_type} falloff is not supported: {reaction.equation}"
        )
    cw.writer(fstream, "}")


def uses_log_reduced_pressure(reaction):
    """Return whether the falloff of a reaction is written from ln(Pr).

    Troe blending needs ln(Pr), so its Pr is computed as exp(ln(Pr)), with
    ln(Pr) from the log of the collider concentration and the Arrhenius
    parameters (see ln_reduced_pressure).
    """
    return reaction.rate.type == "falloff" and reaction.rate.sub_type == "Troe"


def log_enhancements(reactions, enhancement, names):
    """Return the shared enhancements whose logarithm reactions use.

    names is the result of shared_enhancements. These are the shared
    enhancements of the reactions written from ln(Pr) whose collider
    concentration is not floored (see has_collider_floor).
    """
    used = set()
    for reaction in reactions:
        if uses_log_reduced_pressure(reaction) and not has_collider_floor(reaction):
            name = names.get(enhancement(reaction))
            if name is not None:
                used.add(name)
    return used


def declare_shared_enhancements(fstream, reactions, enhancement):
    """Declare the enhancements, and logarithms, that the reactions share.

    reactions are those the function writes: counting others could declare
    variables that nothing reads. Returns the names and the log names.
    """
    reactions = list(reactions)
    names = shared_enhancements(reactions, enhancement)
    log_names = log_enhancements(reactions, enhancement, names)
    write_shared_enhancements(fstream, names, log_names)
    return names, log_names


def write_shared_enhancements(fstream, names, log_names=()):
    """Declare the enhancements that more than one reaction uses.

    For the names in log_names, ln<name>, their logarithm, too.
    """
    if not names:
        return
    cw.writer(fstream, cw.comment("third-body enhancements used by several reactions"))
    for expr, name in names.items():
        cw.writer(fstream, f"const amrex::Real {name} = {expr};")
        if name in log_names:
            cw.writer(
                fstream,
                f"const amrex::Real ln{name} = log({floored_collider(name)});",
            )
    cw.writer(fstream)


def has_log_collider(alpha, reaction, log_names):
    """Return whether the logarithm of a collider concentration is declared.

    alpha is the collider concentration of the reaction: its logarithm is
    declared when it is a name in log_names (see write_shared_enhancements)
    and the reaction does not floor it.
    """
    return alpha in log_names and not has_collider_floor(reaction)


def ln_collider(alpha, reaction, log_names, var="Corr"):
    """Return the C++ logarithm of the collider concentration var.

    alpha is what write_collider set var to (see has_log_collider). The
    collider is floored at COLLIDER_FLOOR: one with zero-efficiency species
    is zero where only they are present, and log(0) would make the rate NaN.
    """
    if has_log_collider(alpha, reaction, log_names):
        return f"ln{alpha}"
    if has_collider_floor(reaction):
        return f"log({var})"
    return f"log({floored_collider(var)})"


def ln_reduced_pressure(reaction, ln_corr, pef, beta, ae, low_pef, low_beta, low_ae):
    """Return the C++ ln(Pr) of a falloff, Pr = Corr * k_0 / k_inf.

    ln_corr is the logarithm of the collider concentration (see
    ln_collider). pef, beta and ae are the Arrhenius parameters of k_inf,
    and low_pef, low_beta and low_ae of k_0, low_pef as a number in base
    units, the others as for forward_rate_code. Writing ln(Pr) as a sum
    saves the division and the logarithm of Pr. That needs the two
    pre-exponential factors to have the same sign, with neither zero:
    otherwise Pr is not positive, and the falloff has no logarithm to blend.
    """
    if not low_pef * pef.m > 0:
        msg = (
            f"Falloff reaction '{reaction.equation}': the low- and high-pressure"
            f" pre-exponential factors ({low_pef:g} and {pef.m:g}) must be"
            " nonzero and have the same sign, as Pr must be positive"
        )
        raise ValueError(msg)
    ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * ae).m
    low_ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * low_ae).m
    expr = f"{ln_corr} + ({log(low_pef / pef.m)!r})"
    d_beta = float(low_beta) - float(beta)
    if d_beta != 0:
        expr += f" + ({d_beta!r}) * logT"
    if low_ae_r != ae_r:
        expr += f" - ({low_ae_r - ae_r!r}) * invT"
    return expr


def reduced_pressure_code(corr, k_f, rp):
    """Return the C++ reduced pressure Pr = Corr * k_0 / k_inf of a falloff.

    corr and k_f name the collider concentration and k_inf, and rp holds the
    reaction's rate parameters (see rate_params). The Troe form takes ln(Pr)
    instead (see ln_reduced_pressure).
    """
    k_0, _, _ = forward_rate_code(rp.low_pef, rp.low_beta, rp.low_ae, beta_parens=False)
    return f"{corr} / {k_f} * {k_0}"


def evaluate_plog(rates, plog_pressure):
    """Evaluate rate constants for a PLOG reaction."""
    if plog_pressure <= rates[0][0]:
        # Case 1: plog_pressure <= lower bound -> take lower bound:
        plog_reaction = rates[0][1]
        pef = plog_reaction.pre_exponential_factor
        beta = plog_reaction.temperature_exponent
        ae = plog_reaction.activation_energy
        return pef, beta, ae
    elif plog_pressure >= rates[-1][0]:
        # Case 2: plog_pressure >= upper bound -> take upper bound:
        plog_reaction = rates[-1][1]
        pef = plog_reaction.pre_exponential_factor
        beta = plog_reaction.temperature_exponent
        ae = plog_reaction.activation_energy
        return pef, beta, ae
    else:
        # Case 3: lower bound < plog_pressure < upper bound -> logarithmic interpolation:
        for plog_p_i in range(len(rates) - 1):
            if rates[plog_p_i][0] <= plog_pressure < rates[plog_p_i + 1][0]:
                rate_low = rates[plog_p_i][1]
                rate_high = rates[plog_p_i + 1][1]
                interp_fac = (log(plog_pressure) - log(rates[plog_p_i][0])) / (
                    log(rates[plog_p_i + 1][0]) - log(rates[plog_p_i][0])
                )
                pef = exp(
                    log(rate_low.pre_exponential_factor) * (1 - interp_fac)
                    + log(rate_high.pre_exponential_factor) * interp_fac
                )
                beta = (
                    rate_low.temperature_exponent * (1 - interp_fac)
                    + rate_high.temperature_exponent * interp_fac
                )
                ae = (
                    rate_low.activation_energy * (1 - interp_fac)
                    + rate_high.activation_energy * interp_fac
                )
                return pef, beta, ae


def plog_pressure_groups(rates):
    """Group the PLOG rate expressions by pressure, keeping their order.

    Cantera sums the expressions given for the same pressure.
    """
    groups = []
    for pressure, rate in rates:
        if groups and pressure == groups[-1][0]:
            groups[-1][1].append(rate)
        else:
            groups.append((pressure, [rate]))
    return groups


def plog_weighted_sums(rates, plog_pressure):
    """Return a PLOG rate at a pressure as weighted sums of Arrhenius rates.

    The rate is k = prod_i (sum_j k_ij)^w_i, with the sums over the expressions
    at one pressure. At or beyond the ends of the pressure range, and at a
    listed pressure, this is one sum with weight 1. In between, log(k) is
    interpolated linearly in log(P), which gives the weights 1 - f and f.
    """
    groups = plog_pressure_groups(rates)
    if plog_pressure <= groups[0][0]:
        return [(1.0, groups[0][1])]
    if plog_pressure >= groups[-1][0]:
        return [(1.0, groups[-1][1])]
    for (p_low, low), (p_high, high) in pairwise(groups):
        if plog_pressure == p_low:
            return [(1.0, low)]
        if p_low < plog_pressure < p_high:
            f = (log(plog_pressure) - log(p_low)) / (log(p_high) - log(p_low))
            return [(1.0 - f, low), (f, high)]
    raise ValueError(f"No PLOG interval for the pressure {plog_pressure}")


def plog_sum_terms(rates, plog_pressure, ctuc, aeuc):
    """Return a PLOG rate with summed expressions as weighted Arrhenius sums.

    Each sum is (weight, [(A, beta, Ea/R)]) in the units of ctuc and aeuc, see
    plog_weighted_sums. Return None if every pressure used has a single
    expression: such a rate is one Arrhenius expression, see evaluate_plog.
    """
    sums = plog_weighted_sums(rates, plog_pressure)
    if all(len(group) == 1 for _, group in sums):
        return None
    return [(weight, plog_arrhenius(group, ctuc, aeuc)) for weight, group in sums]


def plog_arrhenius(group, ctuc, aeuc):
    """Return the expressions of one PLOG pressure as [(A, beta, Ea/R)].

    A and Ea are in the units of ctuc and aeuc. Their sum must be positive,
    for its logarithm and powers: checked from PLOG_CHECK_TEMPERATURES[0] to
    [1] when an A is negative.
    """
    arrhenius = []
    for rate in group:
        pef = (rate.pre_exponential_factor * ctuc).to_base_units().m
        ae = (rate.activation_energy * cc.ureg.joule / cc.ureg.kmol).to(aeuc)
        ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * ae).m
        arrhenius.append((pef, rate.temperature_exponent, ae_r))
    if any(pef <= 0 for pef, _, _ in arrhenius):
        temp = np.geomspace(PLOG_CHECK_TEMPERATURES[0], PLOG_CHECK_TEMPERATURES[1])
        k_sum = sum(
            pef * np.exp(beta * np.log(temp) - ae_r / temp)
            for pef, beta, ae_r in arrhenius
        )
        if np.any(k_sum <= 0):
            raise ValueError(
                "PLOG rate with several expressions at one pressure: the sum"
                f" {arrhenius} is not positive for all temperatures from"
                f" {PLOG_CHECK_TEMPERATURES[0]:g} to"
                f" {PLOG_CHECK_TEMPERATURES[1]:g} K"
            )
    return arrhenius


def plog_tables(rates, ctuc, aeuc):
    """Return a PLOG rate's tables: [(ln P, [(A, beta, Ea/R)])], P ascending.

    For the evaluation at the runtime pressure (write_plog_rate), in the units
    of plog_arrhenius, without the expressions of A = 0, which add nothing.
    """
    return [
        (log(pressure), [t for t in plog_arrhenius(group, ctuc, aeuc) if t[0] != 0])
        for pressure, group in plog_pressure_groups(rates)
    ]


# The ideal-gas pressure (Pa) below which PLOG rates take that of the floor:
# concentrations of 0, or slightly negative in a solve, give no NaN
PLOG_PRESSURE_FLOOR_CODE = "amrex::Real(1e-30)"


def write_plog_rate_function(fstream):
    """Write plog_rate, which evaluates a PLOG rate at the runtime pressure."""
    cw.writer(
        fstream,
        cw.comment(
            "A PLOG rate at ln P: ln k interpolated linearly in ln P between the"
            " tabulated pressures (logp), and the value at the nearer end"
            " outside them, as Cantera's PlogRate. lnk_at(i, dlnkdTi) gives ln k"
            " and d ln k/dT at the tabulated pressure i. Also d ln k/dT at fixed"
            " P and d ln k/d ln P, for the Jacobian."
        ),
    )
    lines = [
        "template <int NP, typename LnK>",
        "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real plog_interp("
        "const amrex::Real logP, const amrex::Real (&logp)[NP], const LnK& lnk_at,"
        " amrex::Real& dlnkdT, amrex::Real& dlnkdlnP)",
        "{",
        "if (logP <= logp[0] || logP >= logp[NP - 1]) {",
        "dlnkdlnP = 0.0;",
        "return exp(lnk_at(logP <= logp[0] ? 0 : NP - 1, dlnkdT));",
        "}",
        "int i = 0;",
        "while (logP >= logp[i + 1]) {",
        "++i;",
        "}",
        "amrex::Real dlnk0dT = 0.0;",
        "amrex::Real dlnk1dT = 0.0;",
        "const amrex::Real lnk0 = lnk_at(i, dlnk0dT);",
        "const amrex::Real lnk1 = lnk_at(i + 1, dlnk1dT);",
        "const amrex::Real dlogp = logp[i + 1] - logp[i];",
        "const amrex::Real f = (logP - logp[i]) / dlogp;",
        "dlnkdlnP = (lnk1 - lnk0) / dlogp;",
        "dlnkdT = dlnk0dT + f * (dlnk1dT - dlnk0dT);",
        "return exp(lnk0 + f * (lnk1 - lnk0));",
        "}",
        "",
        cw.comment(
            "One Arrhenius expression per pressure (A = exp(la), b, ea = Ea/R):"
            " ln k without exp"
        ),
        "template <int NP>",
        "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real plog_rate("
        "const amrex::Real logP, const amrex::Real logT, const amrex::Real invT,"
        " const amrex::Real (&logp)[NP], const amrex::Real (&la)[NP],"
        " const amrex::Real (&b)[NP], const amrex::Real (&ea)[NP],"
        " amrex::Real& dlnkdT, amrex::Real& dlnkdlnP)",
        "{",
        "auto lnk_at = [&](const int i, amrex::Real& dlnkdTi) {",
        "dlnkdTi = (b[i] + ea[i] * invT) * invT;",
        "return la[i] + b[i] * logT - ea[i] * invT;",
        "};",
        "return plog_interp(logP, logp, lnk_at, dlnkdT, dlnkdlnP);",
        "}",
        "",
        cw.comment(
            "The sum of the expressions off[i] to off[i + 1] - 1 at pressure i"
            " (A = sa * exp(la))"
        ),
        "template <int NP, int NT>",
        "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real plog_rate("
        "const amrex::Real logP, const amrex::Real logT, const amrex::Real invT,"
        " const amrex::Real (&logp)[NP], const int (&off)[NP + 1],"
        " const amrex::Real (&la)[NT], const amrex::Real (&sa)[NT],"
        " const amrex::Real (&b)[NT], const amrex::Real (&ea)[NT],"
        " amrex::Real& dlnkdT, amrex::Real& dlnkdlnP)",
        "{",
        "auto lnk_at = [&](const int i, amrex::Real& dlnkdTi) {",
        cw.comment("the sum scaled by its largest exponential, which cannot underflow"),
        "amrex::Real lnmax = la[off[i]] + b[off[i]] * logT - ea[off[i]] * invT;",
        "for (int t = off[i] + 1; t < off[i + 1]; ++t) {",
        "lnmax = amrex::max(lnmax, la[t] + b[t] * logT - ea[t] * invT);",
        "}",
        "amrex::Real k = 0.0;",
        "amrex::Real dkdT = 0.0;",
        "for (int t = off[i]; t < off[i + 1]; ++t) {",
        "const amrex::Real kt ="
        " sa[t] * exp(la[t] + b[t] * logT - ea[t] * invT - lnmax);",
        "k += kt;",
        "dkdT += kt * (b[t] + ea[t] * invT) * invT;",
        "}",
        "dlnkdTi = dkdT / k;",
        "return lnmax + log(k);",
        "};",
        "return plog_interp(logP, logp, lnk_at, dlnkdT, dlnkdlnP);",
        "}",
    ]
    for line in lines:
        cw.writer(fstream, line)
    cw.writer(fstream)


def reaction_rows(mechanism, species_info, predicate):
    """Return the species whose wdot the reactions of predicate change, sorted."""
    return sorted(
        {
            species_info.ordered_idx_map[symbol]
            for reaction in mechanism.reactions()
            if predicate(reaction)
            for symbol in kc_net_coefficients(reaction)
        }
    )


def write_log_pressure(fstream, inverse_mixture=False):
    """Write logP, the ln of the ideal-gas pressure (Pa) for the PLOG rates.

    The pressure of the concentrations (mixture, mol/m^3) and T, so the
    callers pass nothing more; floored at PLOG_PRESSURE_FLOOR_CODE. With
    inverse_mixture, also dlnPdC = d ln P/d C_k, the same for every species
    (0 where floored), for the Jacobian.
    """
    cw.writer(
        fstream,
        cw.comment("ln of the ideal-gas pressure (Pa), for the PLOG rates"),
    )
    cw.writer(fstream, f"const amrex::Real P_plog = mixture * {cc.R_si:.15g} * T;")
    cw.writer(
        fstream,
        "const amrex::Real logP ="
        f" log(amrex::max(P_plog, {PLOG_PRESSURE_FLOOR_CODE}));",
    )
    if inverse_mixture:
        cw.writer(
            fstream,
            "[[maybe_unused]] const amrex::Real dlnPdC ="
            f" P_plog > {PLOG_PRESSURE_FLOOR_CODE} ? 1.0 / mixture : 0.0;",
        )


def runtime_pdep_rows(mechanism, species_info, reaction_info):
    """Return the species whose wdot the runtime PLOG and Chebyshev rates change.

    Sorted. Their rows of the Jacobian (at constant volume) have the
    pressure's terms in every concentration column; none at a fixed
    pressure.
    """
    if not reaction_info.runtime_pdep:
        return []
    return reaction_rows(mechanism, species_info, cri.is_pdep)


def write_plog_rate(
    fstream, tables, derivatives=None, log_pressure="logP", target="k_f"
):
    """Write target = plog_rate(...), a PLOG rate at a pressure of the state.

    tables are the rate's tables (see plog_tables), and log_pressure the
    variable that holds ln P (Pa): logP, the ideal-gas pressure, or an LMR-R
    rate's effective pressure (see cu.lmrr_params). derivatives: the
    variables (declared by the caller) for d ln k/dT and d ln k/d ln P, or
    None to drop them.
    """
    flat = [t for _, ts in tables for t in ts]
    # Sums only where a pressure has several expressions
    single = len(flat) == len(tables)
    offsets = [0]
    for _, ts in tables:
        offsets.append(offsets[-1] + len(ts))

    def join(values):
        return ", ".join(real_literal(v) for v in values)

    cw.writer(fstream, "{")
    cw.writer(
        fstream,
        f"const amrex::Real logp[{len(tables)}] = {{{join(p for p, _ in tables)}}};",
    )
    if not single:
        cw.writer(
            fstream,
            f"const int off[{len(offsets)}] = {{{', '.join(map(str, offsets))}}};",
        )
    # ln|A| and the sign of A: ln k of one expression needs no exp, and A in
    # the units of the generated code may overflow single precision. A single
    # expression is positive (see plog_arrhenius).
    columns = (
        ("la", [log(abs(t[0])) for t in flat]),
        ("sa", None if single else [1.0 if t[0] > 0 else -1.0 for t in flat]),
        ("b", [t[1] for t in flat]),
        ("ea", [t[2] for t in flat]),
    )
    for name, values in columns:
        if values is None:
            continue
        cw.writer(
            fstream, f"const amrex::Real {name}[{len(flat)}] = {{{join(values)}}};"
        )
    if derivatives is None:
        cw.writer(fstream, "amrex::Real dlnkdT_plog = 0.0;")
        cw.writer(fstream, "amrex::Real dlnkdlnP_plog = 0.0;")
        derivatives = ("dlnkdT_plog", "dlnkdlnP_plog")
    dlnkdt, dlnkdlnp = derivatives
    arrays = "la, b, ea" if single else "off, la, sa, b, ea"
    cw.writer(
        fstream,
        f"{target} = plog_rate({log_pressure}, logT, invT, logp, {arrays},"
        f" {dlnkdt}, {dlnkdlnp});",
    )
    cw.writer(fstream, "}")


# Below this pressure (Pa), above the ideal-gas pressure's floor, the
# Chebyshev rates are at the fit's lowest pressure (see chebyshev_rate)
CHEBYSHEV_FLOOR = 1e-29


@dataclasses.dataclass
class Chebyshev:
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
            " and Pr = norm[2] + norm[3] ln P (see cu.Chebyshev). Also d ln k/dT"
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
        f"const bool floored = logP < {real_literal(log(CHEBYSHEV_FLOOR))};",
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
        f" {{{', '.join(real_literal(v) for v in flat)}}};",
    )
    cw.writer(
        fstream,
        "const amrex::Real norm[4] ="
        f" {{{', '.join(real_literal(v) for v in chebyshev.norm)}}};",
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


def plog_sum_code(rates, plog_pressure, ctuc, aeuc):
    """Return C++ for k_f and dln(k_f)/dT of a PLOG rate with summed expressions.

    Return None if every pressure used has a single expression, see
    plog_sum_terms.
    """
    sums = plog_sum_terms(rates, plog_pressure, ctuc, aeuc)
    return None if sums is None else plog_terms_code(sums)


def plog_terms_code(sums):
    """Return C++ for k_f and dln(k_f)/dT of the sums of plog_sum_terms."""
    k_parts = []
    dlnk_parts = []
    for weight, arrhenius in sums:
        terms = []
        dterms = []
        for pef, beta, ae_r in arrhenius:
            term = f"{real_literal(pef)} * exp(({beta:.15g}) * logT - ({ae_r:.15g}) * invT)"
            terms.append(term)
            dterms.append(f"{term} * (({beta:.15g}) * invT + ({ae_r:.15g}) * invT2)")
        k_sum = "(" + " + ".join(terms) + ")"
        dk_sum = "(" + " + ".join(dterms) + ")"
        if weight == 1.0:
            k_parts.append(k_sum)
            dlnk_parts.append(f"{dk_sum} / {k_sum}")
        else:
            k_parts.append(f"pow({k_sum}, {weight:.15g})")
            dlnk_parts.append(f"{weight:.15g} * {dk_sum} / {k_sum}")
    return " * ".join(k_parts), " + ".join(dlnk_parts)


def plog_terms_smp(sums, syms):
    """Return the symbolic k_f of the sums of plog_sum_terms."""
    k_smp = 1.0
    for weight, arrhenius in sums:
        k_sum = 0.0
        for pef, beta, ae_r in arrhenius:
            k_sum += pef * sme.exp(beta * syms.logT_smp - ae_r * syms.invT_smp)
        k_smp *= k_sum if weight == 1.0 else k_sum**weight
    return k_smp


def plog_rate(rates, plog_pressure, ctuc, aeuc):
    """Return a PLOG rate at a pressure as (pef, beta, ae, sums).

    pef, beta and ae are the Arrhenius parameters from evaluate_plog, pef and
    ae as pint quantities in the units of ctuc and aeuc. sums is None, or, if
    a pressure used has several expressions, their sums (see plog_sum_terms),
    which replace the Arrhenius expression in forward_rate_code.
    """
    sums = plog_sum_terms(rates, plog_pressure, ctuc, aeuc)
    if sums is None:
        plog_pef, beta, plog_ae = evaluate_plog(rates, plog_pressure)
    else:
        # The sums replace the Arrhenius expression, which evaluate_plog cannot
        # interpolate when an expression has a negative A: pef, beta and ae
        # are then those of the largest expression of the first pressure used
        _, group = plog_weighted_sums(rates, plog_pressure)[0]
        rate = max(group, key=lambda r: r.pre_exponential_factor)
        plog_pef = rate.pre_exponential_factor
        beta = rate.temperature_exponent
        plog_ae = rate.activation_energy
    pef = (plog_pef * ctuc).to_base_units()
    ae = (plog_ae * cc.ureg.joule / cc.ureg.kmol).to(aeuc)
    return pef, beta, ae, sums


@dataclasses.dataclass
class RateParams:
    """A reaction's rate parameters in CEPTR's units (see rate_params)."""

    dim: float
    third_body: bool
    falloff: bool
    plog: bool
    # "Troe", "Sri" or "Lindemann" for a falloff, else None
    falloff_type: str | None
    pef: object
    beta: float
    ae: object
    plog_sums: list | None = None
    # A PLOG rate at the runtime pressure: its tables (see plog_tables)
    plog_tables: list | None = None
    # An LMR-R rate (see lmrr_params)
    lmrr: object = None
    # A Chebyshev rate (see chebyshev_params), at the runtime pressure, or a
    # single column at a fixed pressure (Chebyshev.at_pressure)
    chebyshev: object = None
    low_pef: object = None
    low_beta: float | None = None
    low_ae: object = None
    falloff_coeffs: object = None

    @property
    def runtime_pressure(self):
        """Whether the rate is evaluated at a pressure of the state.

        A PLOG or Chebyshev rate at the runtime pressure, or an LMR-R rate
        (see lmrr.write_runtime_rate).
        """
        return (
            self.plog_tables is not None
            or self.lmrr is not None
            or (self.chebyshev is not None and self.chebyshev.pressure_dependent)
        )

    @property
    def rate_function(self):
        """Whether k_f is a function call, not an Arrhenius expression.

        A rate at a pressure of the state, or a Chebyshev rate (see
        lmrr.write_runtime_rate).
        """
        return self.runtime_pressure or self.chebyshev is not None

    @property
    def is_troe(self):
        """Return if the reaction is a Troe falloff."""
        return self.falloff_type == "Troe"

    @property
    def is_sri(self):
        """Return if the reaction is an SRI falloff."""
        return self.falloff_type == "Sri"

    @property
    def is_lindemann(self):
        """Return if the reaction is a Lindemann falloff."""
        return self.falloff_type == "Lindemann"


def rate_params(reaction, allow_plog=True, plog_pressure=None):
    """Return a reaction's rate parameters, as a RateParams.

    The pre-exponential factors are pint quantities in base units: pef in
    those of the reaction's phase space, with the third body's concentration
    for a third-body reaction, and a falloff's low_pef in its own (see
    low_pressure_pef). The activation energies (ae, low_ae) are in
    activation_energy_units. A PLOG rate is evaluated at plog_pressure (Pa,
    see plog_rate) if given, else at the runtime pressure: then pef and ae are
    None and its tables are in plog_tables (see write_plog_rate). A Chebyshev
    rate is in chebyshev (pef and ae None), at plog_pressure if given. An
    LMR-R rate is returned by lmrr_params. The emitters that don't support
    PLOG refuse PLOG, Chebyshev and LMR-R (allow_plog).
    """
    dim = phase_space_units(reaction.orders or reaction.reactants)
    if cri.is_lmrr(reaction):
        if not allow_plog:
            raise NotImplementedError(
                f"LMR-R reaction not supported: {reaction.equation}"
            )
        return lmrr_params(reaction, dim)
    third_body = reaction.third_body is not None
    plog = cri.is_plog(reaction)
    if reaction.reaction_type == "three-body-pressure-dependent-Arrhenius" and (
        not third_body
    ):
        raise ValueError(f"Inconsistent reaction type in reaction {reaction.equation}")
    if plog and not allow_plog:
        raise NotImplementedError(f"PLOG reaction not supported: {reaction.equation}")
    falloff = reaction.rate.type == "falloff"
    aeuc = activation_energy_units()

    def energy(rate):
        return (rate.activation_energy * cc.ureg.joule / cc.ureg.kmol).to(aeuc)

    if falloff:
        if reaction.rate.sub_type not in ("Troe", "Sri", "Lindemann"):
            raise ValueError(
                f"Unrecognized reaction rate type {reaction.rate.type},"
                f" {reaction.rate.sub_type} for reaction: {reaction.equation}"
            )
        ctuc = prefactor_units(cc.ureg("kmol/m**3"), 1 - dim)
        high, low = reaction.rate.high_rate, reaction.rate.low_rate
        return RateParams(
            dim,
            third_body,
            falloff,
            plog,
            reaction.rate.sub_type,
            (high.pre_exponential_factor * ctuc).to_base_units(),
            high.temperature_exponent,
            energy(high),
            low_pef=low_pressure_pef(reaction, dim),
            low_beta=low.temperature_exponent,
            low_ae=energy(low),
            falloff_coeffs=reaction.rate.falloff_coeffs,
        )
    ctuc = prefactor_units(cc.ureg("kmol/m**3"), -dim if third_body else 1 - dim)
    if cri.is_chebyshev(reaction):
        chebyshev = chebyshev_params(reaction.rate, ctuc)
        if not allow_plog:
            raise NotImplementedError(
                f"Chebyshev reaction not supported: {reaction.equation}"
            )
        return RateParams(
            dim,
            third_body,
            falloff,
            plog,
            None,
            pef=None,
            beta=0.0,
            ae=None,
            chebyshev=chebyshev
            if plog_pressure is None
            else chebyshev.at_pressure(plog_pressure),
        )
    if plog:
        if plog_pressure is None:
            return RateParams(
                dim,
                third_body,
                falloff,
                plog,
                None,
                pef=None,
                beta=0.0,
                ae=None,
                plog_tables=plog_tables(reaction.rate.rates, ctuc, aeuc),
            )
        pef, beta, ae, plog_sums = plog_rate(
            reaction.rate.rates, plog_pressure, ctuc, aeuc
        )
        return RateParams(
            dim, third_body, falloff, plog, None, pef, beta, ae, plog_sums
        )
    rate = reaction.rate
    return RateParams(
        dim,
        third_body,
        falloff,
        plog,
        None,
        (rate.pre_exponential_factor * ctuc).to_base_units(),
        rate.temperature_exponent,
        energy(rate),
    )


@dataclasses.dataclass
class LmrrTroe:
    """A Troe falloff rate of an LMR-R rate (see lmrr_params).

    low and high are the low- and high-pressure Arrhenius expressions, as
    (ln A, b, Ea/R) with A in base units; coeffs are the Troe parameters as
    (1 - A, 1/T3, A, 1/T1, T2), as Cantera evaluates them: a term of
    T3 or T1 = 0 is dropped (its weight 0), as is that of T2 = 0.
    """

    low: tuple
    high: tuple
    coeffs: tuple


@dataclasses.dataclass
class LmrrCollider:
    """A collider of an LMR-R rate other than the reference M (see lmrr_params).

    Its efficiency relative to M, A T^b exp(-ea/T) (ea = Ea/R, K), and its
    own rate: PLOG tables (see plog_tables), an LmrrTroe, or None if it takes
    M's.
    """

    symbol: str
    a: float
    b: float
    ea: float
    rate: object = None


@dataclasses.dataclass
class Lmrr:
    """An LMR-R rate (see lmrr_params): M's rate, and the other colliders."""

    m_rate: object
    colliders: list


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
    Chebyshev fits (Chebyshev) or Troe falloffs (LmrrTroe), whose
    third-body concentration is Peff / (R T). The efficiencies are given as
    such (efficiency, M's 1) or as eig0, each relative to M's. The rule is
    always at the runtime pressure: a fixed PLOG pressure does not apply to
    it.
    """
    import cantera as ct

    equation = reaction.equation
    colliders = reaction.input_data["colliders"]
    # Cantera's input data are in SI (Pa, kmol, m, J/kmol)
    ctuc = prefactor_units(cc.ureg("kmol/m**3"), 1 - dim)
    low_ctuc = prefactor_units(cc.ureg("kmol/m**3"), -dim)
    aeuc = activation_energy_units()
    j_kmol_k = cc.R_si * 1e3

    def arrhenius(params, units, name):
        if params["A"] <= 0:
            raise ValueError(f"{equation}: collider {name}: a Troe rate needs A > 0")
        ((pef, beta, ea_r),) = plog_arrhenius(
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
            return plog_tables(rates, ctuc, aeuc)
        if kind == "Chebyshev":
            fit = {
                key: collider[key]
                for key in ("type", "temperature-range", "pressure-range", "data")
            }
            return chebyshev_params(ct.ReactionRate.from_dict(fit), ctuc)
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
    return RateParams(
        dim,
        False,
        False,
        False,
        None,
        pef=None,
        beta=0.0,
        ae=None,
        lmrr=Lmrr(rate(colliders[0]), others),
    )


def integer_power_of_t(beta, max_power=3):
    """Return T^beta as a C++ product of T or invT, or None.

    For a nonzero integral beta up to max_power in magnitude, T^beta is a
    product, which needs no exp(beta * logT).
    """
    if beta == 0 or beta != int(beta) or abs(beta) > max_power:
        return None
    factor = "T" if beta > 0 else "invT"
    return "(" + " * ".join([factor] * abs(int(beta))) + ")"


def forward_rate_code(pef, beta, ae, plog_sums=None, syms=None, beta_parens=True):
    """Return k_f and dln(k_f)/dT as C++, and k_f as symengine if syms is given.

    pef, beta and ae are the Arrhenius parameters, pef and ae as pint
    quantities. plog_sums, the summed expressions of a PLOG rate (see
    plog_rate), replace the Arrhenius expression. beta_parens writes beta in
    parentheses in k_f.
    """
    if plog_sums is not None:
        k_f, dlnkfdt = plog_terms_code(plog_sums)
        k_smp = None if syms is None else plog_terms_smp(plog_sums, syms)
        return k_f, dlnkfdt, k_smp
    pef = pef.m
    ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * ae).m
    beta_s = f"({beta:.15g})" if beta_parens else f"{beta:.15g}"
    k_f = real_literal(pef)
    k_smp = pef
    t_power = integer_power_of_t(beta)
    if beta == 0 and ae_r == 0:
        dlnkfdt = "0.0"
    elif ae_r == 0:
        k_f += f" * {t_power}" if t_power else f" * exp({beta_s} * logT)"
        dlnkfdt = f"{beta:.15g} * invT"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp)
    elif beta == 0:
        k_f += f" * exp(-({ae_r:.15g}) * invT)"
        dlnkfdt = f"({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(-ae_r * syms.invT_smp)
    elif t_power:
        k_f += f" * {t_power} * exp(-({ae_r:.15g}) * invT)"
        dlnkfdt = f"{beta:.15g} * invT + ({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp - ae_r * syms.invT_smp)
    else:
        k_f += f" * exp({beta_s} * logT - ({ae_r:.15g}) * invT)"
        dlnkfdt = f"{beta:.15g} * invT + ({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp - ae_r * syms.invT_smp)
    return k_f, dlnkfdt, (k_smp if syms is not None else None)
