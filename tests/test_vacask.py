"""Tests for the VACASK netlist template, runner, raw-file reader and vector fit.

Tests that run the VACASK binary carry the ``vacask`` marker and are deselected
by default; run them with ``just test-vacask`` (or ``pytest -m vacask``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from qpdk import PDK
from qpdk.models.jofet import (
    JofetParameters,
    jofet_critical_current,
    jofet_normal_resistance,
    rsj_mean_voltage,
)
from qpdk.models.waveguides import straight
from qpdk.simulation.vacask import (
    VACASK_MODELS_DIR,
    Netlist,
    RawFile,
    RawPlot,
    Vacask,
    VacaskError,
    cpw_tline_params,
    format_value,
    vector_fit,
    vector_fit_subckt,
)

if TYPE_CHECKING:
    from skrf.vectorFitting import VectorFitting

DATA = Path(__file__).parent / "data" / "vacask"
PHI_0 = 2.067833848e-15  # Wb

# --------------------------------------------------------------------------- #
# Raw files
# --------------------------------------------------------------------------- #


def test_raw_real() -> None:
    raw = RawFile(DATA / "tran1.raw")
    assert len(raw) == 1
    plot = raw[0]
    assert plot.plotname == "Transient Analysis"
    assert plot.names == ("time", "1", "j1:ph")
    assert plot.data.dtype == np.float64
    assert plot.data.shape == (180, 3)
    time = plot["time"]
    assert time[0] == 0
    assert np.all(np.diff(time) > 0)
    assert time[-1] == pytest.approx(20e-12)


def test_raw_complex() -> None:
    plot = RawFile(DATA / "ac1.raw")[0]
    assert plot.data.dtype == np.complex128
    np.testing.assert_allclose(plot["frequency"].real, np.linspace(5e9, 7e9, 5))
    np.testing.assert_array_equal(plot["frequency"].imag, 0)
    assert np.all(np.abs(plot["1"]) > 0)


@pytest.mark.parametrize("name", ["tran1", "ac1", "acsw"])
def test_raw_ascii_matches_binary(name: str) -> None:
    binary = RawFile(DATA / f"{name}.raw")[0]
    ascii_ = RawFile(DATA / f"{name}a.raw")[0]
    assert ascii_.names == binary.names
    np.testing.assert_allclose(ascii_.data, binary.data, rtol=1e-14)


def test_raw_sweep_split() -> None:
    plot = RawFile(DATA / "acsw.raw")[0]
    assert plot.names[0] == "bias"
    groups = plot.split("bias")
    assert [g["bias"][0].real for g in groups] == [0, 0.5e-6]
    for group in groups:
        assert isinstance(group, RawPlot)
        np.testing.assert_allclose(group["frequency"].real, [5e9, 6e9, 7e9])
    # The bias point of ``acsw`` repeats the single analysis ``ac1``
    single = RawFile(DATA / "ac1.raw")[0]
    np.testing.assert_allclose(groups[1]["1"], single["1"][[0, 2, 4]], rtol=1e-12)


def test_raw_multiple_plots() -> None:
    raw = RawFile(DATA / "multi.raw")
    assert [p.names[0] for p in raw.plots] == ["frequency", "bias"]
    np.testing.assert_array_equal(raw[0].data, RawFile(DATA / "ac1.raw")[0].data)
    np.testing.assert_array_equal(raw[1].data, RawFile(DATA / "acsw.raw")[0].data)


def test_raw_binary_truncated(tmp_path: Path) -> None:
    raw = (DATA / "ac1.raw").read_bytes()
    (tmp_path / "bad.raw").write_bytes(raw[:-8])
    with pytest.raises(VacaskError, match="truncated"):
        RawFile(tmp_path / "bad.raw")


def test_raw_ascii_truncated(tmp_path: Path) -> None:
    text = (DATA / "tran1a.raw").read_text()
    (tmp_path / "bad.raw").write_text(text[: len(text) // 2])
    with pytest.raises(VacaskError, match="truncated"):
        RawFile(tmp_path / "bad.raw")


def test_raw_ascii_malformed(tmp_path: Path) -> None:
    lines = (DATA / "tran1a.raw").read_text().splitlines()
    index = lines.index("Values:") + 2
    lines[index] = "\tnot-a-number"
    (tmp_path / "bad.raw").write_text("\n".join(lines) + "\n")
    with pytest.raises(VacaskError, match="malformed"):
        RawFile(tmp_path / "bad.raw")


def test_raw_bad_header(tmp_path: Path) -> None:
    text = (DATA / "tran1a.raw").read_text()
    (tmp_path / "bad.raw").write_text(text.replace("No. Points:", "No. Pts:", 1))
    with pytest.raises(VacaskError, match="header"):
        RawFile(tmp_path / "bad.raw")


def test_plot_missing_variable() -> None:
    plot = RawFile(DATA / "ac1.raw")[0]
    assert "1" in plot
    with pytest.raises(KeyError, match="nope"):
        plot["nope"]


# --------------------------------------------------------------------------- #
# Netlists
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("sine", '"sine"'),
        (True, "1"),
        (3, "3"),
        (1e9, "1e+09"),
        (0.185e-12, "1.85e-13"),
        (1 / 3, repr(1 / 3)),
        ([1, 2.5], "[1, 2.5]"),
        (np.array([0.0, 1e-6]), "[0, 1e-06]"),
        (jnp.array([0.0, 1e-6]), "[0, 1e-06]"),
        (jnp.float64(2e-12), "2e-12"),
        (["vp1", "rp1"], '["vp1", "rp1"]'),
        ([[1], [-1]], "{[1],[-1]}"),
    ],
)
def test_format_value(value: object, text: str) -> None:
    assert format_value(value) == text


def test_format_value_exact() -> None:
    """Every float survives the round trip through the netlist exactly."""
    for value in np.random.default_rng(0).uniform(-1e12, 1e12, 100):
        assert float(format_value(value)) == value  # ruff: ignore[float-equality-comparison]


def test_format_value_rejects_unknown() -> None:
    with pytest.raises(TypeError):
        format_value(object())


def test_netlist_render() -> None:
    """User blocks are dedented and filled into the template as given."""
    netlist = Netlist(
        "JJ resonance",
        loads=["josephson_junction.va", "capacitor.osdi"],
        subckts=[
            """
            subckt shunt (a)
              c1 (a 0) capacitor c=1p
            ends
            """
        ],
        circuit="""
            model isource isource
            model jj jj
            iin (0 1) isource dc=0 mag=1n
            j1 (1 0) jj ic=1u
        """,
        control="""
            options reltol=1e-6
            sweep bias instance="iin" parameter="dc" values=[0, 5e-07]
            analysis ac1 ac from=1G to=10G mode="lin"
        """,
    )
    assert netlist.render() == (
        "JJ resonance\n"
        'load "josephson_junction.va"\n'
        'load "capacitor.osdi"\n'
        "\n"
        "subckt shunt (a)\n"
        "  c1 (a 0) capacitor c=1p\n"
        "ends\n"
        "\n"
        "model isource isource\n"
        "model jj jj\n"
        "iin (0 1) isource dc=0 mag=1n\n"
        "j1 (1 0) jj ic=1u\n"
        "\n"
        "control\n"
        "  abort always\n"
        "  options reltol=1e-6\n"
        '  sweep bias instance="iin" parameter="dc" values=[0, 5e-07]\n'
        '  analysis ac1 ac from=1G to=10G mode="lin"\n'
        "endc\n"
    )


def test_netlist_analyses() -> None:
    netlist = Netlist(
        "t",
        control="""
            options reltol=1e-6
            sweep s instance="i" parameter="dc" values=[0, 1]
            analysis op1 op
              analysis ac1 ac from=1 to=2
            // analysis is a word in a comment, not an analysis
        """,
    )
    assert netlist.analyses == ["op1", "ac1"]


def test_netlist_copies_qpdk_models_only(tmp_path: Path) -> None:
    extra = tmp_path / "extra.va"
    netlist = Netlist(
        "t",
        loads=["josephson_junction.va", "squid.va", "capacitor.osdi"],
        files={"extra.va": extra},
    )
    assert netlist.all_files() == {
        "josephson_junction.va": VACASK_MODELS_DIR / "josephson_junction.va",
        "squid.va": VACASK_MODELS_DIR / "squid.va",
        "extra.va": extra,
    }


@pytest.mark.parametrize("name", ["josephson_junction.va", "squid.va", "jofet.va"])
def test_models_ship_as_package_data(name: str) -> None:
    assert "module" in (VACASK_MODELS_DIR / name).read_text()


def test_find_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VACASK", str(tmp_path / "vacask"))
    monkeypatch.setenv("OPENVAF", str(tmp_path / "openvaf-r"))
    vacask = Vacask.find()
    assert vacask.binary == tmp_path / "vacask"
    assert vacask.openvaf == tmp_path / "openvaf-r"


def test_find_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VACASK", raising=False)
    monkeypatch.delenv("QPDK_VACASK", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(VacaskError, match=r"codeberg\.org"):
        Vacask.find()


@pytest.mark.parametrize("exists", [False, True])
def test_run_reports_unavailable_binary(tmp_path: Path, exists: bool) -> None:
    binary = tmp_path / "unavailable-vacask"
    if exists:
        binary.write_text("not executable\n")
        binary.chmod(0o600)
    with pytest.raises(VacaskError, match="unavailable-vacask"):
        Vacask(binary).run_record(
            Netlist("Unavailable binary"), workdir=tmp_path / "run"
        )
    if exists:
        metadata = json.loads((tmp_path / "run/run.json").read_text())
        assert metadata["status"] == "launch-error"


def test_run_reports_missing_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """An analysis that wrote no raw file is an error naming that analysis."""
    monkeypatch.setattr(Netlist, "render", lambda _: "pass\n")
    netlist = Netlist("t", control="analysis op1 op")
    with pytest.raises(VacaskError, match="op1"):
        Vacask(Path(sys.executable)).run(netlist)


# --------------------------------------------------------------------------- #
# CPW conversion and vector fit (need the ``models`` extra)
# --------------------------------------------------------------------------- #


def _tline_s(f: np.ndarray, z0: float, td: float, z_ref: float) -> np.ndarray:
    """S-matrix of a lossless line, shape ``(len(f), 2, 2)``."""
    gl = 2j * np.pi * f * td
    denominator = 2 * z0 * z_ref * np.cosh(gl) + (z0**2 + z_ref**2) * np.sinh(gl)
    s11 = (z0**2 - z_ref**2) * np.sinh(gl) / denominator
    s21 = 2 * z0 * z_ref / denominator
    return np.stack([np.stack([s11, s21], -1), np.stack([s21, s11], -1)], -2)


def test_cpw_tline_params_matches_cpw_model() -> None:
    """``tline_ideal`` with these parameters reproduces the qpdk CPW model."""
    PDK.activate()
    length = 4000.0
    z0, td = cpw_tline_params(length)
    assert 40 < z0 < 60
    assert td == pytest.approx(length * 1e-6 / 3e8 * np.sqrt(6.2), rel=0.05)

    f = np.linspace(1e9, 20e9, 50)
    sdict = straight(f=f, length=length)  # referenced to the line's own Z0
    expected = _tline_s(f, z0, td, z_ref=z0)
    # The CPW model includes the dielectric loss tangent; the ideal line does not.
    np.testing.assert_allclose(sdict["o2", "o1"], expected[:, 1, 0], atol=1e-4)
    np.testing.assert_allclose(sdict["o1", "o1"], expected[:, 0, 0], atol=1e-4)


@cache
def _coupled_line() -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray]]:
    """A 50 Ω-referenced 44 Ω line behind a 20 fF series capacitor."""
    f = np.linspace(10e6, 70e9, 1500)
    z0, td, z_ref, c = 44.0, 33e-12, 50.0, 20e-15
    gl = 2j * np.pi * f * td
    zc = 1 / (2j * np.pi * f * c)
    # ABCD of the series capacitor times ABCD of the line
    a = np.cosh(gl) + zc * np.sinh(gl) / z0
    b = z0 * np.sinh(gl) + zc * np.cosh(gl)
    cc = np.sinh(gl) / z0
    d = np.cosh(gl)
    denominator = a + b / z_ref + cc * z_ref + d
    s = {
        ("o1", "o1"): (a + b / z_ref - cc * z_ref - d) / denominator,
        ("o2", "o2"): (-a + b / z_ref - cc * z_ref + d) / denominator,
        ("o1", "o2"): 2 * (a * d - b * cc) / denominator,
        ("o2", "o1"): 2 / denominator,
    }
    return f, s


def _model_s(vf: VectorFitting, f: np.ndarray) -> np.ndarray:
    """S-matrix ``(len(f), n, n)`` of a fitted model."""
    n = vf.network.nports
    return np.stack(
        [
            np.stack([vf.get_model_response(i, j, f) for j in range(n)], -1)
            for i in range(n)
        ],
        -2,
    )


def _dense(sdict: dict, ports: tuple[str, ...]) -> np.ndarray:
    return np.stack(
        [np.stack([np.asarray(sdict[i, j]) for j in ports], -1) for i in ports], -2
    )


@cache
def _coupled_fit() -> VectorFitting:
    pytest.importorskip("skrf")
    pytest.importorskip("sax")
    f, sdict = _coupled_line()
    return vector_fit(sdict, f)


def test_fit_accuracy() -> None:
    vf = _coupled_fit()
    f, sdict = _coupled_line()
    np.testing.assert_allclose(_model_s(vf, f), _dense(sdict, ("o1", "o2")), atol=1e-2)
    assert vf.network.port_names == ["o1", "o2"]
    proportional = vf.proportional_coeff
    assert proportional is not None
    assert not np.any(proportional)


def test_fit_is_stable_and_passive() -> None:
    vf = _coupled_fit()
    poles = vf.poles
    assert poles is not None
    assert np.all(poles.real < 0)
    assert vf.is_passive()
    # Passive: no singular value of S exceeds 1, also far outside the fit band.
    f = np.geomspace(1e3, 1e13, 4000)
    sigma = np.linalg.svd(_model_s(vf, f), compute_uv=False)
    assert sigma.max() <= 1 + 1e-6


def test_fit_port_order() -> None:
    pytest.importorskip("skrf")
    f, sdict = _coupled_line()
    vf = vector_fit(sdict, f, ports=("o2", "o1"))
    assert vf.network.port_names == ["o2", "o1"]
    np.testing.assert_allclose(_model_s(vf, f), _dense(sdict, ("o2", "o1")), atol=1e-2)


def test_fit_missing_port() -> None:
    pytest.importorskip("skrf")
    f, sdict = _coupled_line()
    with pytest.raises(ValueError, match="o3"):
        vector_fit(sdict, f, ports=("o1", "o3"))


def test_fit_sparse_sdict() -> None:
    """Entries missing from a sparse SDict are zero; scalars broadcast."""
    pytest.importorskip("skrf")
    f, sdict = _coupled_line()
    sparse = {**sdict, ("o3", "o3"): 0.0}
    fit = vector_fit(sparse, f, ports=("o1", "o2", "o3"))
    assert fit.is_passive()
    s = _model_s(fit, f)
    np.testing.assert_allclose(s[:, :2, :2], _dense(sdict, ("o1", "o2")), atol=1e-2)
    np.testing.assert_array_equal(s[:, 2, :], 0)
    np.testing.assert_array_equal(s[:, :, 2], 0)


@pytest.mark.parametrize("ports", [("p",), ("left", "right")])
def test_fit_matched_network(ports: tuple[str, ...]) -> None:
    pytest.importorskip("skrf")
    f = np.linspace(1e9, 10e9, 20)
    vf = vector_fit({(port, port): 0.0 for port in ports}, f, ports=ports)
    assert vf.is_passive()
    assert vf.network.port_names == list(ports)
    np.testing.assert_array_equal(_model_s(vf, f), 0)


def test_fit_rejects_non_passive_result() -> None:
    """A model that stays active after enforcement is an error, not a warning."""
    pytest.importorskip("skrf")
    f = np.linspace(10e6, 20e9, 500)
    # S21 = 1.2: an amplifier, which no passive model can represent.
    sdict = {("o1", "o2"): 1.2, ("o2", "o1"): 1.2}
    with pytest.raises(ValueError, match="not passive"):
        vector_fit(sdict, f, ports=("o1", "o2"))


def test_subckt_terminals_follow_ports() -> None:
    vf = _coupled_fit()
    text = vector_fit_subckt(vf, "fit")
    assert text.splitlines()[:2] == [
        "// Rational model of ports o1, o2, 11 poles",
        "subckt fit (p1 p2)",
    ]
    assert text.rstrip().endswith("ends")


@pytest.mark.parametrize(
    ("attribute", "value", "match"),
    [
        ("proportional_coeff", 1e-12, "proportional"),
        ("poles", 1e13, "unstable"),
    ],
)
def test_subckt_rejects_unsupported_fit(
    attribute: str, value: float, match: str
) -> None:
    vf = copy.deepcopy(_coupled_fit())
    setattr(vf, attribute, getattr(vf, attribute) + value)
    with pytest.raises(ValueError, match=match):
        vector_fit_subckt(vf, "fit")


def test_subckt_rejects_complex_reference() -> None:
    vf = copy.deepcopy(_coupled_fit())
    vf.network.z0 = vf.network.z0 * (1 + 0.1j)
    with pytest.raises(ValueError, match="reference impedance"):
        vector_fit_subckt(vf, "fit")


# --------------------------------------------------------------------------- #
# Simulations (need the VACASK binary)
# --------------------------------------------------------------------------- #

JJ_MODELS = """
    model isource isource
    model resistor resistor
    model capacitor capacitor
    model jj jj
"""
OPTIONS = "options tolscale=1e-6 reltol=1e-6"


@pytest.mark.vacask
def test_jj_resonance_vs_bias() -> None:
    """Junction plus capacitor resonates at 1/(2 pi sqrt(L_J C)), L_J = Phi_0/(2 pi Ic cos phi)."""
    netlist = Netlist(
        "JJ LC resonance vs DC bias",
        loads=["josephson_junction.va", "capacitor.osdi", "resistor.osdi"],
        circuit=JJ_MODELS
        + """
            iin (0 1) isource dc=0 mag=1n
            j1 (1 0) jj ic=1u r=1e6
            c1 (1 0) capacitor c=2p
        """,
        control=f"""
            {OPTIONS}
            sweep bias instance="iin" parameter="dc" values=[0, 0.3u, 0.5u, 0.8u]
            analysis ac1 ac from=1G to=10G mode="lin" points=90000
        """,
    )
    plot = Vacask.find().run(netlist)["ac1"]
    peaks = [
        group["frequency"].real[np.argmax(np.abs(group["1"]))]
        for group in plot.split("bias")
    ]
    np.testing.assert_allclose(
        peaks, [6.20350e9, 6.05900e9, 5.77300e9, 4.80520e9], rtol=1e-5
    )


@pytest.mark.vacask
def test_kerr_jpa_gain() -> None:
    netlist = Netlist(
        "Kerr JPA",
        loads=["josephson_junction.va", "capacitor.osdi", "resistor.osdi"],
        circuit=JJ_MODELS
        + """
            ipump (0 in) isource dc=0 type="sine" sinedc=0 ampl=40n freq=5.84G \\
                spur={[1]} smag=[1n]
            rp (in 0) resistor r=50
            cc (in 1) capacitor c=0.185p
            j1 (1 0) jj ic=1u
            c1 (1 0) capacitor c=2p
        """,
        control=f"""
            {OPTIONS}
            analysis hbac1 hbac freq=[5.84G] nharm=7 outspur={{[1],[-1]}} \\
                from=0.5M to=5M mode="lin" points=9
        """,
    )
    plot = Vacask.find().run(netlist)["hbac1"]
    source_current, resistance = 1e-9, 50
    gain = 20 * np.log10(np.abs(2 * plot["in;1"] / (source_current * resistance) - 1))
    idler = 20 * np.log10(np.abs(2 * plot["in;-1"] / (source_current * resistance)))
    assert gain[0] == pytest.approx(11.81, abs=0.1)
    assert idler[0] == pytest.approx(11.51, abs=0.1)
    assert gain[-1] == pytest.approx(11.50, abs=0.1)
    # Manley-Rowe: |S_ss|^2 - |S_is|^2 = 1 for a lossless degenerate amplifier
    assert 10 ** (gain[0] / 10) - 10 ** (idler[0] / 10) == pytest.approx(1, abs=0.01)


@pytest.mark.vacask
def test_squid_inductance_vs_flux() -> None:
    """Small-signal SQUID inductance is Phi_0 / (2 pi Ic cos(pi Phi/Phi_0)).

    The model keeps the sign of the cosine, so at zero bias the inductance
    changes sign across half a flux quantum instead of folding back.
    """
    ic, flux = 2e-6, [0, 0.25, 0.4, 0.6, 0.75]
    netlist = Netlist(
        "SQUID inductance vs flux",
        loads=["squid.va"],
        circuit=f"""
            model isource isource
            model vsource vsource
            model squid squid
            iin (0 1) isource dc=0 mag=1
            vfl (fl 0) vsource dc=0
            s1 (1 0 fl) squid ic_tot={ic}
        """,
        control=f"""
            sweep flux instance="vfl" parameter="dc" values={format_value(flux)}
            analysis ac1 ac values=[1G, 2G]
        """,
    )
    plot = Vacask.find().run(netlist)["ac1"]
    groups = plot.split("flux")
    np.testing.assert_allclose([g["flux"][0].real for g in groups], flux)
    for group, phi in zip(groups, flux, strict=True):
        omega = 2 * np.pi * group["frequency"].real
        inductance = group["1"] / (1j * omega)
        expected = PHI_0 / (2 * np.pi * ic * np.cos(np.pi * phi))
        np.testing.assert_allclose(inductance.real, expected, rtol=1e-6)
        np.testing.assert_allclose(inductance.imag, 0, atol=1e-6 * abs(expected))


@pytest.mark.vacask
def test_jofet_small_signal_vs_gate() -> None:
    """The JoFET at zero bias is L_J = Phi_0/(2 pi Ic) parallel to Rn and Cj.

    Ic and Rn follow the gate as in :mod:`qpdk.models.jofet`, and the gate
    draws no current.
    """
    gate = [-15.0, -12.0, -6.0, 0.0, 10.0]
    netlist = Netlist(
        "JoFET small-signal impedance vs gate",
        loads=["jofet.va"],
        circuit="""
            model isource isource
            model vsource vsource
            model jofet jofet
            iin (0 d) isource dc=0 mag=1
            vg (g 0) vsource dc=0
            x1 (d 0 g) jofet
        """,
        control=f"""
            {OPTIONS}
            sweep gate instance="vg" parameter="dc" values={format_value(gate)}
            analysis ac1 ac values=[1G, 5G]
        """,
    )
    groups = Vacask.find().run(netlist)["ac1"].split("gate")
    np.testing.assert_allclose([g["gate"][0].real for g in groups], gate)
    for group, vg in zip(groups, gate, strict=True):
        omega = 2 * np.pi * group["frequency"].real
        ic = float(jofet_critical_current(vg))
        rn = float(jofet_normal_resistance(vg))
        admittance = (
            2 * np.pi * ic / (1j * omega * PHI_0)
            + 1 / rn
            + 1j * omega * JofetParameters().capacitance
        )
        np.testing.assert_allclose(group["d"], 1 / admittance, rtol=1e-5)
        np.testing.assert_allclose(group["vg:flow(br)"], 0, atol=1e-12)


@pytest.mark.vacask
def test_jofet_transient_matches_rsj_limit() -> None:
    """With cj = 0 the running-state mean voltage is Rn sqrt(I^2 - Ic^2).

    The bias ramps up over 0.5 ns and then holds. Without capacitance the
    phase grows monotonically, so the mean voltage follows from the time the
    phase takes to advance by a whole number of 2 pi slips.
    """
    ratios, rise, stop, step = [1.5, 3.0], 0.5e-9, 3.5e-9, 0.1e-12
    ic = float(jofet_critical_current(0.0))
    rn = float(jofet_normal_resistance(0.0))
    lines = ["model isource isource", "model vsource vsource", "model jofet jofet"]
    lines.append("vg (g 0) vsource dc=0")
    for k, ratio in enumerate(ratios):
        wave = format_value([0, 0, rise, ratio * ic, stop, ratio * ic])
        lines += [
            f'ib{k} (0 d{k}) isource type="pwl" wave={wave}',
            f"x{k} (d{k} 0 g) jofet cj=0",
        ]
    netlist = Netlist(
        "JoFET RSJ limit",
        loads=["jofet.va"],
        circuit="\n".join(lines),
        control=f"""
            {OPTIONS}
            analysis tran1 tran stop={stop!r} step={step!r} maxstep={step!r} \\
                icmode="op"
        """,
    )
    tran = Vacask.find().run(netlist)["tran1"]
    time = tran["time"].real
    settled = time > 1e-9
    for k, ratio in enumerate(ratios):
        phase = tran[f"x{k}:ph"].real[settled]
        slips = np.floor((phase[-1] - phase[0]) / (2 * np.pi))
        assert slips >= 20
        start, end = np.interp(
            [phase[0], phase[0] + 2 * np.pi * slips], phase, time[settled]
        )
        mean_voltage = PHI_0 * slips / (end - start)
        np.testing.assert_allclose(
            mean_voltage, float(rsj_mean_voltage(ratio * ic, ic, rn)), rtol=1e-4
        )


@pytest.mark.vacask
def test_jofet_gate_pulse_with_source_common_mode() -> None:
    """A gate pulse drives the finite-Cj junction into the running state."""
    params = JofetParameters()
    bias, start, edge, stop = 500e-9, 1.0, 0.5, 5.0
    gate_off = params.dirac_voltage
    drive_resistance = 100.0
    drive_voltage = bias * drive_resistance
    time_scale, voltage_scale, step = 1e-9, 1e-6, 0.25e-12
    lines = ["model vsource vsource", "model resistor resistor", "model jofet jofet"]
    gate = format_value([
        0,
        0,
        start * time_scale,
        0,
        (start + edge) * time_scale,
        gate_off,
    ])
    for k, offset in enumerate((0.0, 0.25)):
        lines += [
            f"vs{k} (s{k} 0) vsource dc={offset!r}",
            f"vin{k} (in{k} s{k}) vsource dc={drive_voltage!r}",
            f"r{k} (in{k} d{k}) resistor r={drive_resistance!r}",
            f'vg{k} (g{k} s{k}) vsource type="pwl" wave={gate}',
            f"x{k} (d{k} s{k} g{k}) jofet",
        ]
    netlist = Netlist(
        "Finite-capacitance JoFET gate pulse",
        loads=["jofet.va", "resistor.osdi"],
        circuit="\n".join(lines),
        control=f"""{OPTIONS}
            analysis tran1 tran stop={stop * time_scale!r} step={step!r} maxstep={step!r} icmode="op"
        """,
    )

    def derivative(time: float, state: np.ndarray) -> tuple[float, float]:
        phase, scaled_voltage = state
        voltage = scaled_voltage * voltage_scale
        vg = gate_off * np.clip((time - start) / edge, 0, 1)
        ic = float(jofet_critical_current(vg))
        rn = float(jofet_normal_resistance(vg))
        current = (drive_voltage - voltage) / drive_resistance
        return (
            2 * np.pi * voltage * time_scale / PHI_0,
            (current - ic * np.sin(phase) - voltage / rn)
            * time_scale
            / (params.capacitance * voltage_scale),
        )

    initial_phase = np.arcsin(bias / float(jofet_critical_current(0.0)))
    reference = solve_ivp(
        derivative,
        (0, stop),
        [initial_phase, 0],
        t_eval=[0.75, 0.95, 3.0, stop],
        max_step=0.002,
        rtol=1e-8,
        atol=1e-10,
    )
    assert reference.success
    times = reference.t
    expected = (
        np.diff(reference.y[0]) * PHI_0 / (2 * np.pi * np.diff(times) * time_scale)
    )
    assert expected[-1] > 10e-6
    tran = Vacask.find().run(netlist)["tran1"]
    for k in range(2):
        phase = np.interp(times * time_scale, tran["time"].real, tran[f"x{k}:ph"].real)
        voltage = np.diff(phase) * PHI_0 / (2 * np.pi * np.diff(times) * time_scale)
        np.testing.assert_allclose(voltage[0], expected[0], atol=1e-8)
        np.testing.assert_allclose(voltage[-1], expected[-1], rtol=2e-3)


@pytest.mark.vacask
def test_jofet_harmonic_balance_phase_locked() -> None:
    """HB matches the transient steady state for an AC drive below Ic.

    The phase is not wrapped, so HB only covers states with zero mean
    V(d, s). A 5 GHz drive of 0.5 Ic with no DC bias keeps the junction in
    the zero-voltage state.
    """
    freq, periods, nharm = 5e9, 20, 9
    ampl = 0.5 * float(jofet_critical_current(0.0))
    circuit = f"""
        model isource isource
        model vsource vsource
        model jofet jofet
        iin (0 d) isource dc=0 type="sine" sinedc=0 ampl={ampl!r} freq={freq!r}
        vg (g 0) vsource dc=0
        x1 (d 0 g) jofet
    """
    vacask = Vacask.find()
    hb = vacask.run(
        Netlist(
            "JoFET HB",
            loads=["jofet.va"],
            circuit=circuit,
            control=f"{OPTIONS}\nanalysis hb1 hb freq=[{freq!r}] nharm={nharm}",
        )
    )["hb1"]
    step = 1 / (400 * freq)
    tran = vacask.run(
        Netlist(
            "JoFET HB reference",
            loads=["jofet.va"],
            circuit=circuit,
            control=f"""
                {OPTIONS}
                analysis tran1 tran stop={periods / freq!r} step={step!r} \\
                    maxstep={step!r} icmode="op"
            """,
        )
    )["tran1"]
    # Fourier components of the last five periods, single-sided like HB.
    t = np.linspace((periods - 5) / freq, periods / freq, 2000, endpoint=False)
    v = np.interp(t, tran["time"].real, tran["d"].real)
    spectrum = 2 * np.fft.rfft(v)[[5, 15]] / t.size
    np.testing.assert_allclose(hb["frequency"].real[[1, 3]], [freq, 3 * freq])
    np.testing.assert_allclose(np.abs(hb["d"][[1, 3]]), np.abs(spectrum), rtol=1e-3)
    np.testing.assert_allclose(hb["d"][0], 0, atol=1e-12)


@pytest.mark.vacask
@pytest.mark.parametrize("matched", [False, True])
def test_vector_fit_subckt_matches_model(matched: bool) -> None:
    """VACASK's S-parameters of the emitted subcircuit equal the fit's own."""
    f = np.linspace(1e9, 20e9, 191)
    vf = (
        vector_fit({("o1", "o1"): 0.0, ("o2", "o2"): 0.0}, f)
        if matched
        else _coupled_fit()
    )
    netlist = Netlist(
        "Rational model",
        loads=["resistor.osdi", "capacitor.osdi"],
        subckts=[vector_fit_subckt(vf, "fit")],
        circuit="""
            model resistor resistor
            model capacitor capacitor
            model vsource vsource
            x1 (1 2) fit
            vp1 (a1 0) vsource dc=0
            rp1 (a1 1) resistor r=50
            vp2 (a2 0) vsource dc=0
            rp2 (a2 2) resistor r=50
        """,
        control=f'analysis sp acsp ports=["vp1", "rp1", "vp2", "rp2"] values={format_value(f)}',
    )
    plot = Vacask.find().run(netlist)["sp"]
    s = _model_s(vf, f)
    for i in range(2):
        for j in range(2):
            np.testing.assert_allclose(
                plot[f"s({i + 1},{j + 1})"], s[:, i, j], atol=1e-9
            )


@pytest.mark.vacask
def test_singular_dc_loop_raises() -> None:
    """An inductor in parallel with a junction has no unique DC phase."""
    netlist = Netlist(
        "Inductor loop",
        loads=["josephson_junction.va", "capacitor.osdi", "inductor.osdi"],
        circuit="""
            model isource isource
            model capacitor capacitor
            model inductor inductor
            model jj jj
            iin (0 1) isource dc=0.5u
            l1 (1 0) inductor l=100p
            j1 (1 0) jj ic=1u
            c1 (1 0) capacitor c=1p
        """,
        control="analysis op1 op",
    )
    with pytest.raises(VacaskError, match="zero pivot"):
        Vacask.find().run(netlist)


def test_run_rejects_stale_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Netlist, "render", lambda _: 'print("no-analysis-ran")\n')
    shutil.copyfile(DATA / "ac1.raw", tmp_path / "ac1.raw")
    with pytest.raises(VacaskError, match=r"wrote no ac1\.raw"):
        Vacask(Path(sys.executable)).run(
            Netlist("stale", control="analysis ac1 ac"), workdir=tmp_path
        )
    assert "no-analysis-ran" in (tmp_path / "vacask.log").read_text()
    assert not (tmp_path / "ac1.raw").exists()


def test_run_record_retains_input_hashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Netlist, "render", lambda _: 'print("diagnostic")\n')
    result = Vacask(Path(sys.executable)).run_record(
        Netlist("record"), workdir=tmp_path
    )
    record = json.loads((tmp_path / "run.json").read_text())
    assert result.plots == {}
    assert result.output == "diagnostic"
    assert result.elapsed >= 0
    assert (
        record["binary_sha256"]
        == hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    )
    assert (
        record["inputs_sha256"]["netlist.sim"]
        == hashlib.sha256((tmp_path / "netlist.sim").read_bytes()).hexdigest()
    )
    assert record["returncode"] == 0


def test_run_record_timeout_keeps_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        Netlist,
        "render",
        lambda _: 'import time\nprint("started", flush=True)\ntime.sleep(30)\n',
    )
    with pytest.raises(VacaskError, match="timed out"):
        Vacask(Path(sys.executable)).run_record(
            Netlist("timeout"), workdir=tmp_path, timeout=3
        )
    assert "started" in (tmp_path / "vacask.log").read_text()
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "timeout"


def test_runner_imports_without_models_extra() -> None:
    code = """
import sys
sys.modules.update({name: None for name in ("jax", "sax", "skrf")})
from qpdk.simulation.vacask import Netlist
Netlist("demo").render()
"""
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
