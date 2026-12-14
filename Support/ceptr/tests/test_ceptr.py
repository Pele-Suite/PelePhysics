"""Tests for cepter."""

import concurrent.futures
import io
import math
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import types
from itertools import pairwise

import cantera as ct
import pytest
import symengine
import sympy
import yaml

import ceptr.ceptr as ceptr_cli
import ceptr.chebyshev as cch
import ceptr.constants as cc
import ceptr.converter as converter
import ceptr.jacobian as cj
import ceptr.reaction_info as cri
import ceptr.utilities as cu
from ceptr import __version__
from ceptr.ceptr import parse_lst_file, parse_qss_lst_file
from ceptr.check_mechanisms import compare as compare_mechanism
from ceptr.symbolic_math import SymbolicMath, symbol_counts


def mechanism_path(mname):
    """Determine mechanism path."""
    this_file_dir = pathlib.Path(__file__).parent.resolve()
    model_path = "Mechanisms"
    return this_file_dir.parents[2] / model_path / mname


def test_version():
    """Test the version."""
    assert __version__ == "0.1.0"


def lidryer_with_reactions(tmp_path, reactions):
    """Return a Cantera solution of the LiDryer species with these reactions."""
    with open(mechanism_path("LiDryer") / "mechanism.yaml") as f:
        data = yaml.safe_load(f)
    data["reactions"] = reactions
    fname = tmp_path / "mechanism.yaml"
    with open(fname, "w") as f:
        yaml.safe_dump(data, f)
    return ct.Solution(fname)


def single_collider_mechanism(tmp_path):
    """Build a mechanism of the LiDryer species and two forms of H + O2 <=> HO2.

    As in C3MechLite and NUIG2023: a (+M) form with N2 efficiency 0 and the
    (+N2) form for the specific collider N2, in this order.
    """
    reactions = [
        {
            "equation": "H + O2 (+M) <=> HO2 (+M)",
            "type": "falloff",
            "low-P-rate-constant": {"A": 4.0662e19, "b": -1.4, "Ea": -180.537},
            "high-P-rate-constant": {"A": 4.66e12, "b": 0.44, "Ea": 0.0},
            "Troe": {"A": 0.5, "T3": 1.0, "T1": 1.0e10, "T2": 1.0e30},
            "efficiencies": {"N2": 0.0, "H2": 2.0, "H2O": 17.6},
        },
        {
            "equation": "H + O2 (+N2) <=> HO2 (+N2)",
            "type": "falloff",
            "low-P-rate-constant": {"A": 1.91e20, "b": -1.5568, "Ea": 253.86},
            "high-P-rate-constant": {"A": 4.66e12, "b": 0.44, "Ea": 0.0},
            "Troe": {"A": 0.5, "T3": 1.0, "T1": 1.0e10, "T2": 1.0e30},
        },
    ]
    return lidryer_with_reactions(tmp_path, reactions)


def reaction_blocks(text, equation):
    """Return the generated code blocks that start with the reaction's comment."""
    blocks = text.split("// reaction ")
    return [
        b for b in blocks[1:] if b.split("\n")[0].split(":", 1)[-1].strip() == equation
    ]


def test_single_collider_falloff(tmp_path):
    """Falloff with a specific collider: [N2] is the collider, not a reactant.

    Regression test: CEPTR used the total concentration as the collider of
    H + O2 (+N2) <=> HO2 (+N2) and multiplied the rates of progress by [N2].
    """
    mechanism = single_collider_mechanism(tmp_path)
    conv = converter.Converter(mechanism, None, "homogeneous")
    conv.writer()
    i_n2 = conv.species_info.ordered_idx_map["N2"]
    reaction = mechanism.reaction(1)
    assert cu.enhancement_d(mechanism, conv.species_info, reaction) == f"sc[{i_n2}]"

    text = (tmp_path / "mechanism.H").read_text()
    blocks = reaction_blocks(text, "H + O2 (+N2) <=> HO2 (+N2)")
    assert blocks
    for block in blocks:
        for line in block.split("\n"):
            if re.match(r"\s*(amrex::Real )?(Corr|alpha)\s*=", line):
                assert "mixture" not in line, line
            if line.lstrip().startswith(("qf", "qr", "const amrex::Real q", "phi_")):
                assert f"sc[{i_n2}]" not in line, line


def test_jacobian_dqdc_complete(tmp_path):
    """Every reaction writes all dqdc entries before the Jacobian loop uses them.

    Regression test: the constant-volume branch of aJacobian left the zero
    entries of dqdc unwritten, so they kept the previous reaction's values.
    """
    mechanism = single_collider_mechanism(tmp_path)
    conv = converter.Converter(mechanism, None, "homogeneous")
    conv.writer()
    n_species = conv.species_info.n_species
    text = (tmp_path / "mechanism.H").read_text()
    loop = f"for (int k=0; k<{n_species}; k++) {{"
    chunks = text.split(loop)
    # only the loops that add dqdc to the Jacobian
    checked = [c for c, body in pairwise(chunks) if "dqdc[k]" in body.split("}")[0]]
    assert checked
    for chunk in checked:
        last = chunk.split("// reaction ")[-1]
        written = {int(i) for i in re.findall(r"dqdc\[(\d+)\] =", last)}
        missing = sorted(set(range(n_species)) - written)
        assert not missing, f"{last.splitlines()[0]}: dqdc{missing} not written"


def collider_forms_mechanism(tmp_path):
    """Build a mechanism of the LiDryer species with every collider form."""
    low = {"A": 4.0662e19, "b": -1.4, "Ea": -180.537}
    high = {"A": 4.66e12, "b": 0.44, "Ea": 0.0}
    troe = {"A": 0.5, "T3": 1.0, "T1": 1.0e10, "T2": 1.0e30}
    arrhenius = {"A": 1.0e18, "b": -1.0, "Ea": 0.0}
    reactions = [
        # default efficiency 1
        {
            "equation": "H + O2 (+M) <=> HO2 (+M)",
            "type": "falloff",
            "low-P-rate-constant": low,
            "high-P-rate-constant": high,
            "Troe": troe,
            "efficiencies": {"H2O": 12.0, "N2": 1.0, "O2": 0.78},
            "duplicate": True,
        },
        # one specific collider
        {
            "equation": "H + O2 (+N2) <=> HO2 (+N2)",
            "type": "falloff",
            "low-P-rate-constant": low,
            "high-P-rate-constant": high,
            "Troe": troe,
            "duplicate": True,
        },
        # default efficiency 0, several colliders
        {
            "equation": "H + O2 (+M) <=> HO2 (+M)",
            "type": "falloff",
            "low-P-rate-constant": low,
            "high-P-rate-constant": high,
            "efficiencies": {"N2": 1.0, "H2O": 2.5},
            "default-efficiency": 0.0,
            "duplicate": True,
        },
        # explicit collider without falloff
        {
            "equation": "H + OH + M <=> H2O + M",
            "type": "three-body",
            "rate-constant": arrhenius,
            "efficiencies": {"H2O": 1.0},
            "default-efficiency": 0.0,
        },
        # default efficiency 0, one collider with efficiency 2
        {
            "equation": "2 O + M <=> O2 + M",
            "type": "three-body",
            "rate-constant": arrhenius,
            "efficiencies": {"H2O": 2.0},
            "default-efficiency": 0.0,
        },
        # other default efficiency
        {
            "equation": "H + O + M <=> OH + M",
            "type": "three-body",
            "rate-constant": arrhenius,
            "efficiencies": {"H2O": 2.0},
            "default-efficiency": 0.5,
        },
    ]
    return lidryer_with_reactions(tmp_path, reactions)


def test_collider_concentrations(tmp_path):
    """The collider concentration and its derivatives agree with Cantera."""
    mechanism = collider_forms_mechanism(tmp_path)
    conv = converter.Converter(mechanism, None, "homogeneous")
    species_info = conv.species_info
    mechanism.TPX = 1000.0, 101325.0, "H2:0.1, O2:0.2, H2O:0.3, N2:0.3, H:0.1"
    sc = list(mechanism.concentrations)
    env = {"sc": sc, "mixture": sum(sc)}
    explicit = [cu.is_explicit_collider(r) for r in mechanism.reactions()]
    assert explicit == [False, False, False, True, False, False]
    for i, reaction in enumerate(mechanism.reactions()):
        if explicit[i]:
            continue
        alpha = cu.enhancement_d(mechanism, species_info, reaction)
        assert math.isclose(
            eval(alpha, env), mechanism.third_body_concentrations[i], rel_tol=1e-14
        ), (reaction.equation, alpha)
        assert cu.has_collider_floor(reaction) == (i in (1, 2))
        third_body = reaction.third_body
        default = third_body.default_efficiency
        for symbol in species_info.nonqssa_species_list:
            k = species_info.ordered_idx_map[symbol]
            eff = third_body.efficiencies.get(symbol, default)
            dv = eval(cj.denhancement_d(mechanism, species_info, reaction, k, False))
            dp = eval(cj.denhancement_d(mechanism, species_info, reaction, k, True))
            assert math.isclose(dv, eff) and math.isclose(dp, eff - default)
            # [M] is linear: a difference quotient of the expression is exact up
            # to rounding. Constant volume: mixture is the sum of sc. Constant
            # pressure: mixture is held fixed.
            h = 1.0
            sc_h = list(sc)
            sc_h[k] += h
            m_v = eval(alpha, {"sc": sc_h, "mixture": sum(sc_h)})
            m_p = eval(alpha, {"sc": sc_h, "mixture": sum(sc)})
            m_0 = eval(alpha, env)
            assert math.isclose(dv, (m_v - m_0) / h, abs_tol=1e-9), (symbol, alpha)
            assert math.isclose(dp, (m_p - m_0) / h, abs_tol=1e-9), (symbol, alpha)


def test_collider_floor_everywhere(tmp_path):
    """Every falloff with default efficiency 0 floors its collider."""
    mechanism = single_collider_mechanism(tmp_path)
    conv = converter.Converter(mechanism, None, "homogeneous")
    conv.writer()
    text = (tmp_path / "mechanism.H").read_text()
    found = 0
    for block in reaction_blocks(text, "H + O2 (+N2) <=> HO2 (+N2)"):
        corr = [
            line.split("=")[0].split()[-1]
            for line in block.split("\n")
            if re.match(r"\s*(amrex::Real )?(Corr|alpha)\s*=\s*sc\[", line)
        ]
        found += len(corr)
        for var in corr:
            assert f"{var} = amrex::max({var}, amrex::Real(1e-20));" in block
    # The collider lines were found, so the checks above ran
    assert found


def test_lindemann_only_declarations(tmp_path):
    """comp_qfqr declares only the falloff intermediates that Lindemann uses.

    Regression test: with Lindemann falloffs only, redP was used undeclared,
    then F was declared and never used. Each falloff now declares its redP in
    a block of its own (see cu.write_falloff).
    """
    single_collider_mechanism(tmp_path)
    fname = tmp_path / "mechanism.yaml"
    with open(fname) as f:
        data = yaml.safe_load(f)
    # without Troe coefficients, a falloff is Lindemann
    for reaction in data["reactions"]:
        del reaction["Troe"]
    with open(fname, "w") as f:
        yaml.safe_dump(data, f)
    mechanism = ct.Solution(fname)
    assert {r.rate.sub_type for r in mechanism.reactions()} == {"Lindemann"}
    conv = converter.Converter(mechanism, None, "homogeneous")
    conv.writer()
    text = (tmp_path / "mechanism.H").read_text()
    # up to the next function, as written before clang-format
    body = text.split("comp_qfqr(", 1)[1].split("productionRate(", 1)[0]
    declared = [
        name.strip()
        for names in re.findall(r"^\s*amrex::Real ([\w, ]+);", body, re.MULTILINE)
        for name in names.split(",")
    ]
    falloffs = len(mechanism.reactions())
    assert body.count("const amrex::Real redP = ") == falloffs
    assert len(re.findall(r"\bF\b", body)) == 0
    for name in declared:
        assert len(re.findall(rf"\b{name}\b", body)) > 1, f"{name} is never used"


def test_qss_collider_not_supported():
    """A QSS collider with default efficiency 0 raises a clear error."""
    reaction = ct.Reaction(
        equation="H + O2 (+CH2) <=> HO2 (+CH2)",
        rate=ct.TroeRate(
            low=ct.ArrheniusRate(1.0, 0.0, 0.0),
            high=ct.ArrheniusRate(1.0, 0.0, 0.0),
            falloff_coeffs=[0.5, 1.0, 1.0e10],
        ),
    )
    species_info = types.SimpleNamespace(
        qssa_species_list=["CH2"],
        all_species_list=["H", "O2", "HO2", "CH2"],
        ordered_idx_map={"H": 0, "O2": 1, "HO2": 2, "CH2": 3},
        n_species=3,
    )
    with pytest.raises(NotImplementedError, match="QSS"):
        cu.enhancement_d(None, species_info, reaction)


def test_shared_enhancements_of_written_reactions():
    """Only the reactions a function writes count towards a shared enhancement.

    Regression test: productionRate skips the reactions of QSS species only,
    but counted them, so it could declare a tb<N> or lntb<N> nothing read.
    """
    gas = ct.Solution("h2o2.yaml")
    third_body = [
        r for r in gas.reactions() if r.reaction_type.startswith("three-body")
    ]
    enhancement = {r.equation: "mixture" for r in third_body}

    def expression(reaction):
        return enhancement[reaction.equation]

    stream = io.StringIO()
    names, _ = cu.declare_shared_enhancements(stream, third_body[:2], expression)
    assert names == {"mixture": "tb0"}
    assert "const amrex::Real tb0 = mixture;" in stream.getvalue()
    stream = io.StringIO()
    names, _ = cu.declare_shared_enhancements(stream, third_body[:1], expression)
    assert names == {}
    assert stream.getvalue() == ""


def test_troe_fcent_folding():
    """Fcent's exponentials that are exactly 0 or 1 at every temperature fold.

    Sentinel T3, T1 and T2 make them so: then ln(Fcent) is a literal, equal
    to the logarithm of the value Fcent would evaluate to.
    """
    # LiDryer's H + O2 (+M): T3 = 1e-30, T1 = 1e30
    expression, value = cu.troe_fcent([0.8, 1.0e-30, 1.0e30])
    assert expression == "0.8"
    assert value == 0.8
    assert cu.ln_fcent([0.8, 1.0e-30, 1.0e30]) == "log(0.8)"
    # A large T2 makes exp(-T2/T) 0; a small one would not fold
    assert cu.troe_fcent([0.5, 1.0e-30, 1.0e30, 1.0e30])[1] == 0.5
    assert cu.troe_fcent([0.5, 1.0e-30, 1.0e30, 1.0])[1] is None
    # Ordinary coefficients stay as they are
    expression, value = cu.troe_fcent([0.7, 100.0, 2000.0, 5000.0])
    assert value is None
    assert cu.ln_fcent([0.7, 100.0, 2000.0, 5000.0]) == f"log({expression})"
    # the thresholds: exp(-x) is 0 from 746, 1 up to 2**-55
    assert cu.exp_neg_constant(746.0, 1.0e30) == 0.0
    assert cu.exp_neg_constant(0.0, 2.0**-55) == 1.0
    assert cu.exp_neg_constant(745.0, 746.0) is None
    assert math.exp(-746.0) == 0.0
    assert math.exp(-(2.0**-55)) == 1.0


def test_shared_fcents():
    """ln(Fcent) is declared once for Troe coefficients several reactions use."""
    gas = ct.Solution("gri30.yaml")
    troe = [r for r in gas.reactions() if cu.uses_log_reduced_pressure(r)]
    duplicate = troe[0]
    stream = io.StringIO()
    names = cu.declare_shared_fcents(stream, [duplicate, duplicate, troe[1]])
    key = tuple(duplicate.rate.falloff_coeffs)
    assert names == {key: "lnFcent0"}
    assert f"const amrex::Real lnFcent0 = {cu.ln_fcent(key)};" in stream.getvalue()
    assert cu.ln_fcent(key, names) == "lnFcent0"
    stream = io.StringIO()
    assert cu.declare_shared_fcents(stream, troe[:1]) == {}
    assert stream.getvalue() == ""


PLOG_SUM = {
    "equation": "H + HO2 <=> H2 + O2",
    "type": "pressure-dependent-Arrhenius",
    "rate-constants": [
        {"P": "0.01 atm", "A": 1.54e09, "b": 1.35, "Ea": 2542.0},
        {"P": "0.01 atm", "A": 1.0e-10, "b": 0.0, "Ea": 0.0},
        {"P": "1.0 atm", "A": 2.67e12, "b": 0.47, "Ea": 5431.1},
        {"P": "1.0 atm", "A": 1.0e-10, "b": 0.0, "Ea": 0.0},
        {"P": "10.0 atm", "A": 9.25e22, "b": -2.6, "Ea": 12898.0},
        {"P": "10.0 atm", "A": 1.24e05, "b": 2.52, "Ea": 3679.1},
    ],
}


def test_ln_reduced_pressure_signs():
    """ln(Pr) needs pre-exponential factors of the same sign, neither zero."""
    reaction = ct.Solution("h2o2.yaml").reaction(21)
    assert cu.uses_log_reduced_pressure(reaction)
    ae = (0.0 * cc.ureg.joule / cc.ureg.kmol).to(cu.activation_energy_units())
    pef = 2.0 * cc.ureg("m**3/mol/s")
    expression = cu.ln_reduced_pressure(reaction, "lnC", pef, 0.0, ae, 8.0, 0.0, ae)
    assert expression == f"lnC + ({math.log(4.0)!r})"
    for low_pef, high in ((-8.0, 2.0), (8.0, -2.0), (8.0, 0.0), (0.0, 2.0)):
        with pytest.raises(ValueError, match="H2O2"):
            cu.ln_reduced_pressure(
                reaction, "lnC", high * cc.ureg("m**3/mol/s"), 0.0, ae, low_pef, 0.0, ae
            )


def test_plog_summed_expressions(tmp_path):
    """PLOG expressions at one pressure are summed, as in Cantera.

    Regression test: CEPTR used only one of them, here the placeholders with
    A = 1e-10 at 0.01 and 1 atm.
    """
    reactions = [PLOG_SUM]
    mechanism = lidryer_with_reactions(tmp_path, reactions)
    rates = mechanism.reaction(0).rate.rates
    one = cc.ureg.Quantity(1.0)
    aeuc = cu.activation_energy_units()
    # 0.001 and 50 atm lie outside the tabulated 0.01 to 10 atm: Cantera 3.x,
    # and CEPTR, use the end pressure there
    for atm, end in ((0.001, 0.01), (50.0, 10.0)):
        assert cu.plog_sum_code(rates, atm * cc.Patm_pa, one, aeuc) == (
            cu.plog_sum_code(rates, end * cc.Patm_pa, one, aeuc)
        )
    for atm in (0.001, 0.01, 0.3, 1.0, 3.0, 10.0, 50.0):
        pressure = atm * cc.Patm_pa
        k_code, dlnk_code = cu.plog_sum_code(rates, pressure, one, aeuc)
        for temp in (300.0, 1000.0, 2500.0):
            env = {
                "exp": math.exp,
                "pow": math.pow,
                "logT": math.log(temp),
                "invT": 1.0 / temp,
                "invT2": 1.0 / temp**2,
            }
            mechanism.TP = temp, pressure
            k_ref = mechanism.forward_rate_constants[0]
            assert math.isclose(eval(k_code, env), k_ref, rel_tol=1e-12), (atm, temp)
            # dln(k)/dT against central differences
            h = 1e-3 * temp
            mechanism.TP = temp + h, pressure
            k_p = mechanism.forward_rate_constants[0]
            mechanism.TP = temp - h, pressure
            k_m = mechanism.forward_rate_constants[0]
            dlnk_ref = (math.log(k_p) - math.log(k_m)) / (2 * h)
            assert math.isclose(eval(dlnk_code, env), dlnk_ref, rel_tol=1e-5)


def test_plog_rate_negative_expression():
    """A PLOG rate whose summed expressions include a negative A converts.

    Regression test: plog_rate interpolated the single-expression form first,
    which takes the log of A, and stopped with a math domain error between
    and at the tabulated pressures.
    """
    one = cc.ureg.Quantity(1.0)
    aeuc = cu.activation_energy_units()
    atm = cc.Patm_pa
    rates = [
        (0.1 * atm, ct.ArrheniusRate(2.0e13, 0.0, 0.0)),
        (1.0 * atm, ct.ArrheniusRate(3.0e13, 0.0, 0.0)),
        (1.0 * atm, ct.ArrheniusRate(-1.0e12, 0.0, 0.0)),
        (10.0 * atm, ct.ArrheniusRate(4.0e13, 0.0, 0.0)),
    ]
    # Between, at and next to the pressure with the negative expression
    for pressure in (0.5 * atm, 1.0 * atm, 101324.99999999999, 2.0 * atm):
        pef, _, _, sums = cu.plog_rate(rates, pressure, one, aeuc)
        assert sums is not None
        assert pef.m > 0


def collider_logs(text):
    """Return the logarithms of collider concentrations in generated code."""
    return re.findall(r"log\((?:amrex::max\()?(?:Corr|alpha|tb\w*)\b[^;]*", text)


def test_troe_collider_log_floored(tmp_path):
    """Every collider whose log enters ln(Pr) is floored.

    Regression test: H + O2 (+M) with N2 efficiency 0 has a collider of
    exactly 0 in pure N2, so log(Corr) was -inf and its rates NaN.
    """
    mechanism = single_collider_mechanism(tmp_path)
    conv = converter.Converter(mechanism, None, "homogeneous")
    conv.writer()
    text = (tmp_path / "mechanism.H").read_text()
    # The (+N2) form floors Corr itself (see test_collider_floor_everywhere)
    blocks = reaction_blocks(text, "H + O2 (+M) <=> HO2 (+M)")
    logs = [log for block in blocks for log in collider_logs(block)]
    shared = re.findall(r"const amrex::Real lntb\w* = ([^;]*);", text)
    assert logs or shared
    for log in logs + shared:
        assert log.startswith(("log(amrex::max(", "lntb")), log


def irreversible_collider_mechanism(tmp_path):
    """Build a mechanism with irreversible three-body and falloff reactions."""
    reactions = [
        {
            "equation": "H2 + M => H + H + M",
            "type": "three-body",
            "rate-constant": {"A": 4.577e19, "b": -1.4, "Ea": 1.0438e5},
            "efficiencies": {"H2": 2.5, "H2O": 12.0},
        },
        {
            "equation": "HO2 (+M) => H + O2 (+M)",
            "type": "falloff",
            "low-P-rate-constant": {"A": 1.0e20, "b": -1.5, "Ea": 4.9e4},
            "high-P-rate-constant": {"A": 1.0e14, "b": 0.0, "Ea": 4.9e4},
            "Troe": {"A": 0.5, "T3": 1.0, "T1": 1.0e10, "T2": 1.0e30},
        },
    ]
    return lidryer_with_reactions(tmp_path, reactions)


def test_irreversible_qr_zero(tmp_path):
    """Irreversible collider reactions have qr = 0, without the Kc exponential.

    Regression test: qr was Corr * k_f * exp(...) * (0.0), NaN where the
    exponential overflows (single precision at low temperature).
    """
    mechanism = irreversible_collider_mechanism(tmp_path)
    conv = converter.Converter(mechanism, None, "homogeneous")
    conv.writer()
    text = (tmp_path / "mechanism.H").read_text()
    for equation in ("H2 + M => 2 H + M", "HO2 (+M) => H + O2 (+M)"):
        blocks = reaction_blocks(text, equation)
        assert blocks
        for block in blocks:
            assert not re.search(r"qr\[\d+\] \*=", block), block
            assert "* (0.0)" not in block, block
        assert any("const amrex::Real qr = 0.0;" in b for b in blocks)


def test_plog_sum_not_positive():
    """A summed PLOG expression that is not positive is rejected."""
    one = cc.ureg.Quantity(1.0)
    aeuc = cu.activation_energy_units()
    # k = 1e10 - 2e10 * exp(-Ea / (R T)) is negative above T = Ea / (R ln 2):
    # 3.5e5 K for Ea = 2e9 J/kmol (accepted), 3500 K for Ea = 2e7 J/kmol
    positive = ct.ArrheniusRate(1.0e10, 0.0, 0.0)
    for ea, ok in ((2.0e9, True), (2.0e7, False)):
        negative = ct.ArrheniusRate(-2.0e10, 0.0, ea)
        rates = [(1.0e3, positive), (1.0e3, negative), (1.0e5, positive)]
        if ok:
            assert cu.plog_sum_code(rates, 1.0e3, one, aeuc) is not None
        else:
            with pytest.raises(ValueError, match="not positive"):
                cu.plog_sum_code(rates, 1.0e3, one, aeuc)


def test_fractional_coefficients_full_precision(tmp_path):
    """Fractional coefficients keep full precision in the generated code.

    Regression test: productionRate rounded them to six decimals.
    """
    with open(mechanism_path("LiDryer") / "mechanism.yaml") as f:
        data = yaml.safe_load(f)
    data["reactions"] = [
        {
            "equation": "0.123456789 H2 + 0.0617283945 O2 => 0.123456789 H2O",
            "rate-constant": {"A": 1.0e10, "b": 0.0, "Ea": 0.0},
        }
    ]
    fname = tmp_path / "mechanism.yaml"
    with open(fname, "w") as f:
        yaml.safe_dump(data, f)
    conv = converter.Converter(ct.Solution(fname), None, "homogeneous")
    conv.writer()
    text = conv.hdrname.read_text()
    assert "0.123456789 * qdot" in text
    assert "0.0617283945 * qdot" in text
    assert "0.123457 * qdot" not in text and "0.061728 * qdot" not in text
    assert "pow(amrex::max(sc[0], amrex::Real(0.0)), 0.123456789)" in text


def test_air():
    """Test mechanism generation of air."""
    mech_path = mechanism_path("air")
    fname = mech_path / "mechanism.yaml"
    mechanism = ct.Solution(fname)
    interface = None
    chemistry = "homogeneous"
    conv = converter.Converter(mechanism, interface, chemistry)
    conv.writer()
    conv.formatter()


def test_lidryer():
    """Test mechanism generation of LiDryer."""
    mech_path = mechanism_path("LiDryer")
    fname = mech_path / "mechanism.yaml"
    mechanism = ct.Solution(fname)
    interface = None
    chemistry = "homogeneous"
    conv = converter.Converter(mechanism, interface, chemistry)
    conv.writer()
    conv.formatter()


def test_dodecane_lu():
    """Test mechanism generation of dodecane_lu."""
    mech_path = mechanism_path("dodecane_lu")
    fname = mech_path / "mechanism.yaml"
    mechanism = ct.Solution(fname)
    interface = None
    chemistry = "homogeneous"
    conv = converter.Converter(mechanism, interface, chemistry)
    conv.writer()
    conv.formatter()


def test_prefactors_not_integer_literals(tmp_path):
    """Whole-number pre-exponential factors are floating-point literals.

    Regression test: k_f = 38000000000 * (invT * invT) made clang warn in
    single precision (-Wimplicit-const-int-float-conversion).
    """
    assert cu.real_literal(3.8e10) == "38000000000.0"
    assert cu.real_literal(1.234e-5) == "1.234e-05"
    assert cu.real_literal(1e16) == "1e+16"
    # A copy: the converter writes next to the yaml
    fname = tmp_path / "mechanism.yaml"
    shutil.copy(mechanism_path("LiDryer") / "mechanism.yaml", fname)
    conv = converter.Converter(ct.Solution(fname), None, "homogeneous")
    conv.writer()
    text = (tmp_path / "mechanism.H").read_text()
    assert "k_f = 38000000000.0 * (invT * invT);" in text
    assert not large_integer_literals(text)
    # Troe temperatures, in Fcent and in the Jacobian's dln(Fcent)/dT
    troe = {
        "equation": "H + O2 (+M) <=> HO2 (+M)",
        "type": "falloff",
        "low-P-rate-constant": {"A": 4.0e19, "b": -1.4, "Ea": 0.0},
        "high-P-rate-constant": {"A": 4.66e12, "b": 0.44, "Ea": 0.0},
        "Troe": {"A": 0.5, "T3": 30.0, "T1": 1.0e10, "T2": 9.924e9},
    }
    sub = tmp_path / "troe"
    sub.mkdir()
    conv = converter.Converter(lidryer_with_reactions(sub, [troe]), None, "homogeneous")
    conv.writer()
    assert not large_integer_literals((sub / "mechanism.H").read_text())


def test_inversion_bounds_catch_nan(tmp_path):
    """The temperature inversion's bound test stays true for a NaN guess.

    clang-tidy would simplify !(t1 >= tmin && t1 <= tmax) to
    t1 < tmin || t1 > tmax, which is false for a NaN: the line is exempt.
    """
    fname = tmp_path / "mechanism.yaml"
    shutil.copy(mechanism_path("air") / "mechanism.yaml", fname)
    converter.Converter(ct.Solution(fname), None, "homogeneous").writer()
    text = (tmp_path / "mechanism.H").read_text()
    test = "if (!(t1 >= tmin && t1 <= tmax)) {"
    assert text.count(test) == 2
    exempt = r"// NOLINTNEXTLINE\(readability-simplify-boolean-expr\)\s*"
    assert len(re.findall(exempt + re.escape(test), text)) == 2


def large_integer_literals(text):
    """Return the integer literals above 2^24 in generated code, not comments."""
    code = "\n".join(line.split("//")[0] for line in text.split("\n"))
    return [
        m for m in re.findall(r"(?<![\w.\[])(\d+)(?![\w.\]])", code) if int(m) > 2**24
    ]


def test_kc_exp():
    """Check the product form of the equilibrium constants against exp."""
    mech_path = mechanism_path("dodecane_lu")
    mechanism = ct.Solution(mech_path / "mechanism.yaml")
    conv = converter.Converter(mechanism, None, "homogeneous")
    species_info = conv.species_info
    rng = random.Random(0)
    g_rt = [rng.uniform(-50.0, 50.0) for _ in range(species_info.n_species)]
    env = {
        "g_RT": g_rt,
        "ge": [math.exp(-g) for g in g_rt],
        "inv_ge": [math.exp(g) for g in g_rt],
        "exp": math.exp,
    }
    for reaction in mechanism.reactions():
        arg = eval(cu.sorted_kc_exp_arg(mechanism, species_info, reaction), env)
        for sign in (-1, 1):
            product, exp_form = cu.kc_exp_parts(mechanism, species_info, reaction, sign)
            assert product is not None and "exp" not in product
            assert math.isclose(eval(exp_form, env), math.exp(sign * arg))
            assert math.isclose(eval(product, env), math.exp(sign * arg), rel_tol=1e-12)


def test_kc_product_no_overflow():
    """Check that Kc products cannot overflow where they are used.

    Regression test: in LiDryer at 79 K, H + H2O2 <=> H2O + OH has a finite
    Kc (about 1e190), but a naive factor order overflows on its first two
    factors. The product form must be off there (exp fallback), and on the
    range where it is on, every left-to-right partial product must be finite
    and the result must match exp of the summed exponent.
    """
    mech_path = mechanism_path("LiDryer")
    mechanism = ct.Solution(mech_path / "mechanism.yaml")
    conv = converter.Converter(mechanism, None, "homogeneous")
    species_info = conv.species_info
    t_low, t_high, _ = cu.kc_product_plan(mechanism, species_info)
    assert t_low > 79.0
    for temp in [t_low, 250.0, 300.0, 1000.0, 3000.0, t_high]:
        g_rt = {
            s: float(cu.gibbs_rt(mechanism, s, [temp])[0])
            for s in species_info.nonqssa_species_list
        }
        g_list = [g_rt[s] for s in species_info.nonqssa_species_list]
        env = {
            "g_RT": g_list,
            "ge": [math.exp(-g) for g in g_list],
            "inv_ge": [math.exp(g) for g in g_list],
            "exp": math.exp,
        }
        for reaction in mechanism.reactions():
            arg = eval(cu.sorted_kc_exp_arg(mechanism, species_info, reaction), env)
            for sign in (-1, 1):
                product, _ = cu.kc_exp_parts(mechanism, species_info, reaction, sign)
                assert product is not None
                value = 1.0
                for factor in product.split(" * "):
                    value *= eval(factor, env)
                    assert math.isfinite(value) and value > 0.0
                assert math.isclose(value, math.exp(sign * arg), rel_tol=1e-10)


def test_kc_unit_conversions():
    """Check the refC powers of the Kc unit conversions for any mole change."""
    # The real symbolic conversion helpers, without building a mechanism
    syms = SymbolicMath.__new__(SymbolicMath)
    syms.refC_smp = symengine.Symbol("refC")
    syms.refCinv_smp = symengine.Symbol("refCinv")
    syms.remove_1 = False
    refc = 2.0
    env = {"refC": refc, "refCinv": 1.0 / refc, "pow": pow, "max": max}
    subs = {syms.refC_smp: refc, syms.refCinv_smp: 1.0 / refc}

    def cpp(expr):
        expr = expr.replace("amrex::max", "max").replace("amrex::Real", "float")
        return eval(expr, env)

    # Integer mole changes, given as floats (as Cantera does) and as ints, and
    # fractional ones, which go through pow in C++
    integral = [(1, 2), (1, 3), (1, 4), (2, 1), (3, 1), (4, 1)]
    moles = [(float(r), float(p)) for r, p in integral] + integral
    moles += [(1, 1.5), (1, 2.5), (1, 2.75), (1.5, 1), (2.5, 1), (2.75, 1)]
    for n_reac, n_prod in moles:
        reaction = types.SimpleNamespace(
            reactants={"A": n_reac}, products={"B": n_prod}
        )
        dim = n_prod - n_reac
        # Kc = Kp * refC**dim, and fkc_conv_inv converts by its inverse
        assert math.isclose(cpp(cu.kc_conv(reaction)), refc**dim)
        conv, conv_smp = cu.fkc_conv_inv(reaction, syms)
        assert math.isclose(cpp(conv), refc**-dim)
        assert math.isclose(float(symengine.sympify(conv_smp).subs(subs)), refc**-dim)


PLOG_YAML = """
phases:
- name: gas
  thermo: ideal-gas
  elements: [H, O, Ar]
  species: [{gri30.yaml/species: [H, O, OH, AR]}]
  kinetics: gas
  reactions: all
reactions:
- equation: %s
  type: pressure-dependent-Arrhenius
  rate-constants:
  - {P: 0.01 atm, A: 1.0e12, b: 0, Ea: 0}
  - {P: 1 atm, A: 1.0e13, b: 0, Ea: 0}
"""


@pytest.mark.parametrize("equation", ["H + O <=> OH", "H + O + AR <=> OH + AR"])
def test_plog_detection(equation):
    """PLOG reactions are found with and without a third body."""
    mechanism = ct.Solution(yaml=PLOG_YAML % equation)
    assert cri.has_plog_reactions(mechanism.reactions())
    assert cri.ReactionInfo(mechanism, None).has_plog_reactions
    assert not cri.has_plog_reactions(ct.Solution("h2o2.yaml").reactions())


def test_parse_lst_file(tmp_path):
    """Blank and comment lines in a mechanism list file are skipped."""
    lst = tmp_path / "list_mech"
    lst.write_text(
        "# comment\n\nair/mechanism.yaml\n  \nplog/mechanism.yaml --plog=1e5\n\n"
    )
    names, pressures = parse_lst_file(lst)
    assert names == [tmp_path / "air/mechanism.yaml", tmp_path / "plog/mechanism.yaml"]
    assert pressures == [None, 1e5]

    # With a pressure for the list, a mechanism also listed at that pressure
    # is converted once: both entries would write the same folder
    lst.write_text("plog/mechanism.yaml\nplog/mechanism.yaml --plog=1e5\n")
    names, pressures = parse_lst_file(lst)
    assert pressures == [None, 1e5]
    names, pressures = parse_lst_file(lst, 1e5)
    assert names == [tmp_path / "plog/mechanism.yaml"]
    assert pressures == [1e5]

    # A mechanism path may contain spaces
    lst.write_text("my mechs/air/mechanism.yaml --plog=1e5\n")
    names, pressures = parse_lst_file(lst)
    assert names == [tmp_path / "my mechs/air/mechanism.yaml"]
    assert pressures == [1e5]

    lst.write_text("\nqss/mechanism.yaml qss/format.toml\n\n")
    names, formats, pressures = parse_qss_lst_file(lst)
    assert names == [tmp_path / "qss/mechanism.yaml"]
    assert formats == [tmp_path / "qss/format.toml"]
    assert pressures == [None]

    # Malformed entries name the file and line
    for text, parse in [
        ("qss/mechanism.yaml\n", parse_qss_lst_file),
        ("air/mechanism.yaml --plog=\n", parse_lst_file),
        ("air/mechanism.yaml --plog=1 atm\n", parse_lst_file),
        ("air/mechanism.yaml --plog 1e5\n", parse_lst_file),
        ("air/mechanism.yaml --plog=inf\n", parse_lst_file),
        ("air/mechanism.yaml --plog=nan\n", parse_lst_file),
        ("air/mechanism.yaml --plog=-1e5\n", parse_lst_file),
        ("air/mechanism.yaml --plog=0\n", parse_lst_file),
        ("qss/mechanism.yaml qss/format.toml qss/skeletal.yaml\n", parse_qss_lst_file),
    ]:
        lst.write_text("# comment\n" + text)
        with pytest.raises(ValueError, match=re.escape(f"{lst}:2: ")):
            parse(lst)


def test_pressure():
    """-p, --plog= and the prompt take a finite, positive pressure."""
    assert ceptr_cli.pressure(" 101325 ") == 101325.0
    for value in ("inf", "nan", "-1e5", "0", "1 atm"):
        with pytest.raises(ValueError):
            ceptr_cli.pressure(value)


@pytest.mark.parametrize("equation", ["H + O <=> OH", "H + O + AR <=> OH + AR"])
def test_plog_runtime(tmp_path, equation):
    """Without a pressure, PLOG is evaluated at the runtime pressure.

    The rates, the Jacobian and the Jacobian's terms through the pressure are
    checked against Cantera in test_cantera.py (plog-runtime).
    """
    yaml_file = tmp_path / "mechanism.yaml"
    yaml_file.write_text(PLOG_YAML % equation)
    conv = converter.Converter(ct.Solution(yaml_file), None, "homogeneous")
    conv.writer()
    # In the mechanism's folder, not that of a pressure
    assert not list(tmp_path.glob("*atm"))
    text = (tmp_path / "mechanism.H").read_text()
    # The interpolation, and the rates of one expression and of sums
    assert text.count("AMREX_FORCE_INLINE amrex::Real plog_interp(") == 1
    assert text.count("AMREX_FORCE_INLINE amrex::Real plog_rate(") == 2
    # comp_qfqr, productionRate and the Jacobian: the pressure, the rate, and
    # in the Jacobian the terms through the pressure
    assert text.count("const amrex::Real logP =") == 3
    # one expression per pressure: no sums
    assert text.count("= plog_rate(logP, logT, invT, logp, la, b, ea,") == 3
    assert "dlnkfdT += dlnkfdlnP * invT;" in text
    # the terms through the pressure, the same in every column
    assert "dwdotdC[0] -= dlnkfdlnP * q * dlnPdC;" in text
    # Both tabulated pressures, in ln(Pa)
    for atm in (0.01, 1.0):
        assert cu.real_literal(math.log(atm * cc.Patm_pa)) in text
    # The sparsity pattern has the rows of H, O and OH in every column, the
    # pressure's terms: not AR's, whose wdot the third body leaves alone
    rows = cu.runtime_pdep_rows(conv.mechanism, conv.species_info, conv.reaction_info)
    assert rows == [0, 1, 2]
    assert (
        "const int plog_rows[3] = {0, 1, 2};"
        in (tmp_path / "mechanism.cpp").read_text()
    )


def test_plog_fixed_pressure(tmp_path):
    """Given a pressure, PLOG is evaluated there only, in its own folder."""
    yaml_file = tmp_path / "mechanism.yaml"
    yaml_file.write_text(PLOG_YAML % "H + O <=> OH")
    (tmp_path / "Make.package").touch()
    conv = converter.Converter(
        ct.Solution(yaml_file), None, "homogeneous", plog_pressure=cc.Patm_pa
    )
    conv.writer()
    text = (tmp_path / "1_000atm" / "mechanism.H").read_text()
    assert "plog_rate" not in text
    assert "const amrex::Real logP =" not in text
    assert "plog_rows" not in (tmp_path / "1_000atm" / "mechanism.cpp").read_text()


def test_plog_qss_not_supported(tmp_path):
    """A QSS mechanism with PLOG stops the conversion, naming the mechanism."""
    yaml_file = mechanism_file(tmp_path, PLOG_YAML % "H + O <=> OH", qss=True)
    with pytest.raises(NotImplementedError, match=re.escape(str(yaml_file))):
        converter.Converter(ct.Solution(yaml_file), None, "homogeneous")


def test_plog_runtime_sum_not_positive(tmp_path):
    """At the runtime pressure, every tabulated pressure's sum must be positive.

    Even one a fixed pressure would not use: the runtime pressure may.
    """
    one = cc.ureg.Quantity(1.0)
    aeuc = cu.activation_energy_units()
    atm = cc.Patm_pa
    rates = [
        (0.1 * atm, ct.ArrheniusRate(2.0e13, 0.0, 0.0)),
        (1.0 * atm, ct.ArrheniusRate(3.0e13, 0.0, 0.0)),
        (10.0 * atm, ct.ArrheniusRate(4.0e13, 0.0, 0.0)),
        (10.0 * atm, ct.ArrheniusRate(-5.0e13, 0.0, 0.0)),
    ]
    assert cu.plog_rate(rates, 0.5 * atm, one, aeuc) is not None
    with pytest.raises(ValueError, match="not positive"):
        cu.plog_tables(rates, one, aeuc)


LMRR_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, AR]
  kinetics: gas
  reactions: all
reactions:
- equation: H + O2 (+M) <=> HO2 (+M)
  type: linear-Burke
  colliders:
  - name: M
    type: %s
  - name: H2O
    efficiency: {A: 10.0, b: 0.1, Ea: 50.0}
"""

LMRR_PLOG = """pressure-dependent-Arrhenius
    rate-constants:
    - {P: 0.1 atm, A: 1.0e+16, b: -2.1, Ea: 80.0}
    - {P: 10.0 atm, A: 6.0e+17, b: -2.1, Ea: 380.0}"""

LMRR_CHEBYSHEV = """Chebyshev
    temperature-range: [300.0, 2000.0]
    pressure-range: [0.01 atm, 100.0 atm]
    data:
    - [12.0, 0.5]
    - [-0.3, 0.1]"""


def mechanism_file(tmp_path, text, qss=False):
    """Write a mechanism (and a Make.package) to convert, with OH QSS if qss."""
    yaml_file = tmp_path / "mechanism.yaml"
    if qss:
        # A QSS mechanism's phase lists its QSS species (as qssa.yaml)
        text = text.replace(
            "  kinetics: gas\n",
            "  kinetics: gas\n  qssa_species: [OH]\n  n_qssa_species: 1\n",
        )
    yaml_file.write_text(text)
    (tmp_path / "Make.package").touch()
    return yaml_file


def lmrr_mechanism(tmp_path, collider_m=LMRR_PLOG, qss=False):
    """Return a mechanism with an LMR-R reaction."""
    return mechanism_file(tmp_path, LMRR_YAML % collider_m, qss)


def test_lmrr_not_a_third_body(tmp_path):
    """LMR-R reactions have no [M] factor: the colliders enter through Peff."""
    gas = ct.Solution(lmrr_mechanism(tmp_path))
    (reaction,) = gas.reactions()
    assert cri.is_lmrr(reaction)
    assert not cu.has_enhancement(reaction)
    info = cri.sort_reactions(gas, None)
    # neither in the three-body group
    assert info.index[4] == info.index[3]
    rp = cu.rate_params(reaction)
    assert not rp.third_body
    assert [c.symbol for c in rp.rate.colliders] == ["H2O"]
    collider = rp.rate.colliders[0]
    assert collider.rate is None
    assert collider.ea == pytest.approx(50.0 * 4.184 / cc.R_si)
    converter.Converter(gas, None, "homogeneous").writer()
    text = (tmp_path / "mechanism.H").read_text()
    assert "logPeff_lmr0" in text
    # Peff as amrex::Real: in single precision, amrex::max takes no double
    assert re.search(r"amrex::max\(amrex::Real\(S_lmr0 \* [0-9.]+ \* T\),", text)
    assert "lmrr_rows" in (tmp_path / "mechanism.cpp").read_text()


def test_lmrr_chebyshev(tmp_path):
    """An LMR-R collider may have a Chebyshev rate, at the effective pressure."""
    gas = ct.Solution(lmrr_mechanism(tmp_path, LMRR_CHEBYSHEV))
    rp = cu.rate_params(gas.reaction(0))
    assert isinstance(rp.rate.m_rate, cch.Chebyshev)
    converter.Converter(gas, None, "homogeneous").writer()
    text = (tmp_path / "mechanism.H").read_text()
    assert "k_f = chebyshev_rate<2, 2>(logPeff_lmr0, invT, c, norm," in text
    assert "plog_rate(" not in text

    # A collider's own Chebyshev rate is at Peff / eps, but at Peff's floor
    # (no concentrations) at that floor: for eps < 0.1, Peff / eps would be
    # above chebyshev_rate's, and the polynomials extrapolated there
    yaml = (LMRR_YAML % LMRR_PLOG).replace(
        "    efficiency: {A: 10.0, b: 0.1, Ea: 50.0}\n",
        f"    efficiency: {{A: 0.02, b: 0.0, Ea: 0.0}}\n    type: {LMRR_CHEBYSHEV}\n",
    )
    gas = ct.Solution(mechanism_file(tmp_path, yaml))
    (collider,) = cu.rate_params(gas.reaction(0)).rate.colliders
    assert isinstance(collider.rate, cch.Chebyshev)
    converter.Converter(gas, None, "homogeneous").writer()
    text = (tmp_path / "mechanism.H").read_text()
    floor = cch.LOG_FLOOR_CODE
    assert (
        f"chebyshev_rate<2, 2>((logPeff_lmr0 < {floor} ? logPeff_lmr0 :"
        " logPeff_lmr0 - logeps_lmr0_5)," in text
    )


CHEBYSHEV_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, C, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, CH3, CH4, AR]
  kinetics: gas
  reactions: all
reactions:
- equation: CH4 <=> CH3 + H
  type: Chebyshev
  temperature-range: [290.0, 3000.0]
  pressure-range: [0.0098692326671601278 atm, 98.692326671601279 atm]
  data:
  - [-15.37, 1.296, 0.4325, 0.01034]
  - [23.61, 0.8597, 0.07037, -0.03204]
  - [-0.5183, 0.4038, 0.1072, -0.01015]
- equation: H + O <=> OH
  rate-constant: {A: 1.0e+13, b: 0.0, Ea: 0.0}
"""


def chebyshev_mechanism(tmp_path, qss=False):
    """Return a mechanism with a Chebyshev reaction."""
    return mechanism_file(tmp_path, CHEBYSHEV_YAML, qss)


def test_chebyshev_params(tmp_path):
    """Chebyshev parameters give Cantera's rate, in the generated code's units.

    Inside and outside the fit's ranges, where both extrapolate.
    """
    from numpy.polynomial.chebyshev import chebval2d

    gas = ct.Solution(chebyshev_mechanism(tmp_path))
    reaction = gas.reaction(0)
    rp = cu.rate_params(reaction)
    assert not rp.third_body
    cheb = rp.rate
    assert isinstance(cheb, cch.Chebyshev)
    assert cheb.pressure_dependent
    # Cantera's rate constant of a unimolecular reaction is in 1/s
    for t, p in [(300.0, 1e3), (1234.0, 3e5), (2900.0, 9e6), (3500.0, 1e8)]:
        tr = cheb.norm[0] + cheb.norm[1] / t
        pr = cheb.norm[2] + cheb.norm[3] * math.log(p)
        lnk = chebval2d(tr, pr, cheb.coeffs)
        assert lnk == pytest.approx(math.log(reaction.rate(t, p)), rel=1e-12)
    # At a fixed pressure, a single column: the rate there, a function of T
    rp = cu.rate_params(reaction, plog_pressure=cc.Patm_pa)
    cheb = rp.rate
    assert not cheb.pressure_dependent
    assert len(cheb.coeffs[0]) == 1
    for t in (300.0, 1234.0, 2900.0):
        lnk = chebval2d(cheb.norm[0] + cheb.norm[1] / t, 0.0, cheb.coeffs)
        assert lnk == pytest.approx(math.log(reaction.rate(t, cc.Patm_pa)), rel=1e-12)


def test_chebyshev_single_row_or_column(tmp_path):
    """A single row or column needs no range: Cantera takes equal ends."""

    def rate(data):
        return ct.ReactionRate.from_dict(
            {
                "type": "Chebyshev",
                "temperature-range": [300.0, 2000.0],
                "pressure-range": [cc.Patm_pa, cc.Patm_pa],
                "data": data,
            }
        )

    one = cc.ureg.Quantity(1.0)
    cheb = cch.chebyshev_params(rate([[5.0], [8.0]]), one)
    assert cheb.norm[2:] == (0.0, 0.0)
    assert not cheb.pressure_dependent
    t = 1000.0
    tr = cheb.norm[0] + cheb.norm[1] / t
    lnk = cheb.coeffs[0][0] + cheb.coeffs[1][0] * tr
    expected = math.log(rate([[5.0], [8.0]])(t, 5.0 * cc.Patm_pa))
    assert lnk == pytest.approx(expected, rel=1e-12)
    # Several polynomials over an empty range are an error, not a division
    with pytest.raises(ValueError, match="empty range"):
        cch.chebyshev_params(rate([[5.0, 0.1], [8.0, 0.2]]), one)


def test_chebyshev_runtime_and_fixed_pressure(tmp_path):
    """Chebyshev at the runtime pressure, with its terms, or at a fixed one."""
    yaml_file = chebyshev_mechanism(tmp_path)
    conv = converter.Converter(ct.Solution(yaml_file), None, "homogeneous")
    conv.writer()
    text = (tmp_path / "mechanism.H").read_text()
    assert text.count("AMREX_FORCE_INLINE amrex::Real chebyshev_rate(") == 1
    assert "plog_rate(" not in text
    # comp_qfqr, productionRate and the Jacobian
    assert text.count("const amrex::Real logP =") == 3
    assert text.count("= chebyshev_rate<3, 4>(logP, invT, c, norm,") == 3
    assert "dlnkfdT += dlnkfdlnP * invT;" in text
    assert "dwdotdC[8] -= dlnkfdlnP * q * dlnPdC;" in text
    # Without concentrations, at the fit's lowest pressure: no overflow
    assert "chebyshev_polys(floored ? -1.0 :" in text
    # CH4, CH3 and H
    rows = cu.runtime_pdep_rows(conv.mechanism, conv.species_info, conv.reaction_info)
    assert rows == [1, 7, 8]
    assert "plog_rows" in (tmp_path / "mechanism.cpp").read_text()

    conv = converter.Converter(
        ct.Solution(yaml_file), None, "homogeneous", plog_pressure=cc.Patm_pa
    )
    assert conv.rootname == "1_000atm/mechanism"
    conv.writer()
    text = (tmp_path / "1_000atm" / "mechanism.H").read_text()
    # a single column, at that pressure
    assert text.count("= chebyshev_rate<3, 1>(0.0, invT, c, norm,") == 3
    assert "const amrex::Real logP =" not in text
    assert "dwdotdC" not in text
    assert "plog_rows" not in (tmp_path / "1_000atm" / "mechanism.cpp").read_text()


def test_chebyshev_qss_not_supported(tmp_path):
    """A QSS mechanism with Chebyshev reactions stops the conversion."""
    yaml_file = chebyshev_mechanism(tmp_path, qss=True)
    with pytest.raises(NotImplementedError, match="Chebyshev"):
        converter.Converter(ct.Solution(yaml_file), None, "homogeneous")


def test_lmrr_qss_not_supported(tmp_path):
    """A QSS mechanism with LMR-R stops the conversion."""
    yaml_file = lmrr_mechanism(tmp_path, qss=True)
    with pytest.raises(NotImplementedError, match="LMR-R"):
        converter.Converter(ct.Solution(yaml_file), None, "homogeneous")


def test_lmrr_fixed_pressure_before_writing(tmp_path):
    """Given a PLOG pressure, LMR-R is decided on before any file is written.

    Without PLOG reactions the pressure is ignored, as by every mechanism
    without them (the LMR-R rates are at the runtime pressure); with them, it
    is refused.
    """
    yaml_file = lmrr_mechanism(tmp_path)
    conv = converter.Converter(
        ct.Solution(yaml_file), None, "homogeneous", plog_pressure=cc.Patm_pa
    )
    assert conv.rootname == "mechanism"
    conv.writer()
    assert "logPeff_lmr0" in (tmp_path / "mechanism.H").read_text()
    (tmp_path / "mechanism.H").unlink()
    (tmp_path / "mechanism.cpp").unlink()
    text = yaml_file.read_text().replace(
        "reactions:\n",
        "reactions:\n- equation: H + O <=> OH\n"
        "  type: pressure-dependent-Arrhenius\n  rate-constants:\n"
        "  - {P: 1.0 atm, A: 1.0e+13, b: 0.0, Ea: 0.0}\n",
        1,
    )
    yaml_file.write_text(text)
    with pytest.raises(NotImplementedError, match="fixed PLOG pressure"):
        converter.Converter(
            ct.Solution(yaml_file), None, "homogeneous", plog_pressure=cc.Patm_pa
        )
    assert not (tmp_path / "mechanism.H").exists()
    assert not (tmp_path / "1_000atm").exists()


def test_sri_not_supported(tmp_path):
    """An SRI falloff stops the conversion, with the reaction named."""
    single_collider_mechanism(tmp_path)
    fname = tmp_path / "mechanism.yaml"
    with open(fname) as f:
        data = yaml.safe_load(f)
    del data["reactions"][0]["Troe"]
    data["reactions"][0]["SRI"] = {"A": 0.45, "B": 797.0, "C": 979.0}
    with open(fname, "w") as f:
        yaml.safe_dump(data, f)
    with pytest.raises(NotImplementedError, match=re.escape("H + O2 (+M) <=> HO2")):
        converter.Converter(ct.Solution(fname), None, "homogeneous")


def test_process_qss_lst(tmp_path, monkeypatch):
    """The list of qssa -lq may have comments, blank lines and --plog=."""
    import ceptr.qssa as cq

    calls = []
    monkeypatch.setattr(cq, "process_qss", lambda *args: calls.append(args[:2]))
    lst = tmp_path / "list_qss_mech"
    lst.write_text(
        "# comment\n\n"
        "a/qssa.yaml a/qssa_input.toml a/skeletal.yaml a/non_qssa_list.yaml\n"
        "b/qssa.yaml b/qssa_input.toml b/skeletal.yaml b/non_qssa_list.yaml"
        " --plog=101325\n"
    )
    cq.process_qss_lst(lst, False, 0)
    assert calls == [
        (tmp_path / "a/skeletal.yaml", tmp_path / "a/non_qssa_list.yaml"),
        (tmp_path / "b/skeletal.yaml", tmp_path / "b/non_qssa_list.yaml"),
    ]
    # convert -lq reads the same list, using the first two names
    names, formats, pressures = parse_qss_lst_file(lst)
    assert formats == [tmp_path / "a/qssa_input.toml", tmp_path / "b/qssa_input.toml"]
    assert pressures == [None, 101325]

    # qssa needs all four names
    lst.write_text("a/qssa.yaml a/qssa_input.toml\n")
    with pytest.raises(ValueError, match=re.escape(f"{lst}:1: expected 4 ")):
        cq.process_qss_lst(lst, False, 0)


def test_symbol_counts():
    """symbol_counts agrees with sympy's count on CSE-like expressions."""
    x0, x1, x2, sc = symengine.symbols("x0 x1 x2 sc")
    exprs = [
        x0,
        2.5 * x0 * x1 + x0,
        x0**2 / x1 + symengine.exp(-x0 * x2),
        (x0 + x1) ** 3 * symengine.log(x1) - 1.0 / (x0 * x1 * sc),
        x0 * x0 * x1 - x1 / x0 + x2**-1.5,
        symengine.Integer(3),
        symengine.RealDouble(1.5),
    ]
    for expr in exprs:
        counts = symbol_counts(expr)
        for sym in (x0, x1, x2, sc):
            assert counts[sym] == sympy.sympify(expr).count(sym), (expr, sym)


def test_qssa_visualize(tmp_path):
    """The QSS graphs of qssa -v are drawn next to the mechanism (plot extra)."""
    # Skipped without the plot extra, unless CI asks for it (CEPTR_REQUIRE_PLOT)
    if not os.environ.get("CEPTR_REQUIRE_PLOT"):
        for module in ("networkx", "matplotlib", "scipy"):
            pytest.importorskip(module)
    import matplotlib

    import ceptr.qssa as cq

    matplotlib.use("Agg")
    copy_mechanism_inputs(
        "CH4_lean_qss", ("skeletal.yaml", "non_qssa_list.yaml"), tmp_path
    )
    cq.process_qss(
        str(tmp_path / "skeletal.yaml"),
        str(tmp_path / "non_qssa_list.yaml"),
        visualize=True,
        method=2,
    )
    assert (tmp_path / "qssa_directed_graph.png").stat().st_size > 0
    assert (tmp_path / "qssa_quadratic_graph.png").stat().st_size > 0
    assert (tmp_path / "qssa.yaml").exists()


QSS_INPUTS = ("skeletal.yaml", "non_qssa_list.yaml", "qssa_input.toml")

# The command lines of the CI regeneration (convert -l; qssa -lq, convert -lq)
# for one mechanism directory {d}
CONVERT_COMMANDS = (["-m", "ceptr", "-f", "{d}/mechanism.yaml"],)
QSS_COMMANDS = (
    ["-m", "ceptr.qssa", "-f", "{d}/skeletal.yaml", "-n", "{d}/non_qssa_list.yaml"],
    [
        "-m", "ceptr", "-f", "{d}/qssa.yaml",
        "--qss_format_input", "{d}/qssa_input.toml", "--qss_symbolic_jacobian",
    ],
)  # fmt: skip


def copy_mechanism_inputs(mech_name, names, dest):
    """Copy input files of a committed mechanism, leaving the committed files untouched."""
    dest.mkdir(exist_ok=True)
    for name in names:
        (dest / name).write_bytes((mechanism_path(mech_name) / name).read_bytes())


def run_with_hash_seed(commands, mech_name, inputs, out_dir, seed):
    """Generate a copy of a mechanism with the CEPTR command lines; return the outputs."""
    copy_mechanism_inputs(mech_name, inputs, out_dir)
    for command in commands:
        result = subprocess.run(
            [sys.executable, *(arg.format(d=out_dir) for arg in command)],
            env=dict(os.environ, PYTHONHASHSEED=str(seed)),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            pytest.fail(
                f"generating {mech_name} with PYTHONHASHSEED={seed} failed:\n"
                f"{result.stderr}"
            )
    outputs = ["mechanism.H", "mechanism.cpp"] + (
        ["qssa.yaml"] if "skeletal.yaml" in inputs else []
    )
    return {name: (out_dir / name).read_text() for name in outputs}


def test_hash_seed_independence(tmp_path):
    """The generated code does not depend on PYTHONHASHSEED.

    posf10325 has reactions with a species on both sides with different
    coefficients (e.g. CH3 + POSF10325 => ... + 0.7 CH3 + ...), which used to
    give the production-rate writer tied sort keys, so the order of the wdot
    updates followed the hash-randomised set order. CH4_lean_qss runs the QSS
    reduction, the QSS group analysis and the symbolic Jacobian, whose set
    iterations are now sorted as well.
    """
    cases = [
        (CONVERT_COMMANDS, "posf10325", ("mechanism.yaml",), (0, 1, 2, 3)),
        (QSS_COMMANDS, "CH4_lean_qss", QSS_INPUTS, (0, 1, 2)),
    ]
    # Independent interpreters: run them all at once
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        futures = {
            (name, seed): pool.submit(
                run_with_hash_seed,
                commands,
                name,
                inputs,
                tmp_path / f"{name}-{seed}",
                seed,
            )
            for commands, name, inputs, seeds in cases
            for seed in seeds
        }
        outputs = {key: future.result() for key, future in futures.items()}
    for _, name, _, seeds in cases:
        first = outputs[name, seeds[0]]
        for seed in seeds[1:]:
            for fname, text in outputs[name, seed].items():
                # Cantera writes the current date into the qssa.yaml header
                assert (
                    compare_mechanism(fname, first[fname], text, max_units=0) == []
                ), f"{name}/{fname} with PYTHONHASHSEED={seed} differs"


def test_ch4_lean_qss(tmp_path):
    """QSS reduction and conversion with the symbolic Jacobian of CH4_lean_qss.

    Runs the same two stages as ``qssa -lq`` and ``convert -lq`` on a copy of
    the mechanism inputs, so the committed files are left untouched.
    """
    mech_path = mechanism_path("CH4_lean_qss")
    outputs = run_with_hash_seed(
        QSS_COMMANDS, "CH4_lean_qss", QSS_INPUTS, tmp_path / "out", 0
    )
    # The reduction gives the committed qssa.yaml (apart from Cantera's header)
    assert (
        compare_mechanism(
            "qssa.yaml", (mech_path / "qssa.yaml").read_text(), outputs["qssa.yaml"]
        )
        == []
    )
    header = outputs["mechanism.H"]

    # Only the non-QSS species are transported, in the order of the list
    non_qss = yaml.safe_load((mech_path / "non_qssa_list.yaml").read_text())["species"]
    qss = [
        s
        for s in ct.Solution(mech_path / "skeletal.yaml").species_names
        if s not in non_qss
    ]
    assert qss == ["CH2", "CH2(S)", "HCO", "CH2OH"]
    defined = re.findall(r"^#define (\S+)_ID (\d+)$", header, flags=re.MULTILINE)
    assert defined == [(s, str(i)) for i, s in enumerate(non_qss)]
    assert f"#define NUM_QSSA_GAS_SPECIES {len(non_qss)} " in header
    # The QSS species are solved for: arrays of their size, indices 0..3 used
    sizes = set(re.findall(r"amrex::Real sc_qss\[(\d+)\];", header))
    assert sizes == {str(len(qss))}
    used = {int(i) for i in re.findall(r"(?<!Real )sc_qss\[(\d+)\]", header)}
    assert used == set(range(len(qss)))
    assert "aJacobian" in header
    assert outputs["mechanism.cpp"]
