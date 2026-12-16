"""SAX circuit tests for QPDK gdsfactory 10 netlists."""

import gdsfactory as gf
import jax.numpy as jnp
import sax

from qpdk._v10 import straight
from qpdk._v10.circuit import get_circuit_netlist


def _lossless_through(
    f: sax.FloatArrayLike = 5e9,
    **_settings: object,
) -> sax.SDict:
    """Return a lossless matched two-port with unit transmission."""
    f = jnp.asarray(f)
    one = jnp.ones_like(f, dtype=complex)
    zero = jnp.zeros_like(f, dtype=complex)
    return {
        ("o1", "o1"): zero,
        ("o1", "o2"): one,
        ("o2", "o1"): one,
        ("o2", "o2"): zero,
    }


def test_connected_straights_through_sax() -> None:
    """Build a SAX circuit from the extracted layout netlist."""
    component = gf.Component()
    left = component.add_ref(straight(length=10.0), name="left")
    right = component.add_ref(straight(length=20.0), name="right")
    right.connect("o1", left.ports["o2"])
    component.add_port("o1", port=left.ports["o1"])
    component.add_port("o2", port=right.ports["o2"])

    circuit, _ = sax.circuit(
        get_circuit_netlist(component), models={"straight": _lossless_through}
    )
    s = circuit(f=jnp.array([5e9]))

    assert bool(jnp.allclose(s["o2", "o1"], 1.0))
    assert bool(jnp.allclose(s["o1", "o1"], 0.0))
