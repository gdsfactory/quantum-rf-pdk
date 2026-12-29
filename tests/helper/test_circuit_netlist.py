"""Circuit endpoints stay attached to their layout instances."""

import gdsfactory as gf
import pytest

from qpdk import cells
from qpdk.helper import get_circuit_netlist
from qpdk.tech import LAYER


@gf.cell
def two_lines() -> gf.Component:
    parent = gf.Component()
    first = parent.add_ref(cells.straight(length=30), name="left arm")
    second = parent.add_ref(cells.straight(length=50), name="left_arm")
    second.connect("o1", first.ports["o2"])
    parent.add_port("o1", port=first.ports["o1"])
    parent.add_port("o2", port=second.ports["o2"])
    return parent


@pytest.mark.parametrize("recursive", [False, True])
def test_sanitized_name_matches_the_next_instance(recursive: bool) -> None:
    parent = two_lines()
    netlist = get_circuit_netlist(
        parent, recursive=recursive, models={"straight": None}
    )
    if recursive:
        (netlist,) = netlist.values()
    assert netlist["ports"] == {"o1": "left_arm2,o1", "o2": "left_arm,o2"}
    assert netlist["connections"] == {"left_arm2,o2": "left_arm,o1"}
    assert netlist["nets"] == ({"p1": "left_arm2,o2", "p2": "left_arm,o1"},)


@pytest.mark.parametrize("recursive", [False, True])
def test_array_names_keep_distinct_element_ports(recursive: bool) -> None:
    parent = gf.Component()
    for i, label in enumerate(("left arm", "left_arm")):
        ref = parent.add_ref(
            cells.straight(length=30 + 20 * i), name=label, columns=2, column_pitch=110
        )
        ref.dmovey(i * 100)
        for column in range(2):
            for port in ("o1", "o2"):
                parent.add_port(
                    f"arm{i}_{column}_{port}", port=ref.ports[port, column, 0]
                )

    netlist = get_circuit_netlist(
        parent,
        recursive=recursive,
        models={"straight": None},
        on_dangling_port="ignore",
    )
    if recursive:
        (netlist,) = netlist.values()
    assert netlist["ports"] == {
        f"arm{i}_{column}_{port}": f"{label}<{column}.0>,{port}"
        for i, label in enumerate(("left_arm2", "left_arm"))
        for column in range(2)
        for port in ("o1", "o2")
    }


def test_recursive_names_belong_to_their_parent() -> None:
    parent = gf.Component()
    ref = parent.add_ref(two_lines(), name="left arm")
    parent.add_port("o1", port=ref.ports["o1"])
    parent.add_port("o2", port=ref.ports["o2"])
    netlists = get_circuit_netlist(parent, recursive=True, models={"straight": None})
    top = netlists["top_level"]
    assert top["ports"]["o1"] == "left_arm,o1"
    child = top["instances"]["left_arm"]["component"]
    assert netlists[child]["ports"]["o1"] == "left_arm2,o1"


@pytest.mark.parametrize("columns", [1, 2])
def test_brackets_in_instance_names(columns: int) -> None:
    parent = gf.Component()
    ref = parent.add_ref(
        cells.straight(length=30), name="read<west>", columns=columns, column_pitch=110
    )
    for column in range(columns):
        port = ref.ports["o1"] if columns == 1 else ref.ports["o1", column, 0]
        parent.add_port(f"arm{column}", port=port)

    netlist = get_circuit_netlist(
        parent, models={"straight": None}, on_dangling_port="ignore"
    )
    (name,) = netlist["instances"]
    assert netlist["ports"] == {
        f"arm{i}": f"{name},o1" if columns == 1 else f"{name}<{i}.0>,o1"
        for i in range(columns)
    }


@gf.cell
def placement_marker() -> gf.Component:
    marker = gf.Component()
    marker.add_port(
        "o2",
        center=(0, 0),
        orientation=0,
        width=1,
        layer=LAYER.M1_DRAW,
        port_type="placement",
    )
    return marker


def test_literal_name_does_not_inherit_placement_ports() -> None:
    parent = gf.Component()
    parent.add_ref(placement_marker(), name="read")
    left = parent.add_ref(cells.straight(length=30), name="read<west>")
    right = parent.add_ref(cells.straight(length=50), name="out")
    right.connect("o1", left.ports["o2"])
    netlist = get_circuit_netlist(
        parent, instance_namer=lambda ref: ref.name, on_dangling_port="ignore"
    )
    assert netlist["connections"] == {"out,o1": "read<west>,o2"}
    assert netlist["nets"] == ({"p1": "out,o1", "p2": "read<west>,o2"},)


def test_array_placement_port_under_a_bracketed_name() -> None:
    parent = gf.Component()
    markers = parent.add_ref(
        placement_marker(), name="read<west>", columns=2, column_pitch=110
    )
    end = parent.add_ref(cells.straight(length=30), name="end")
    end.connect(
        "o2",
        markers.ports["o2", 1, 0],
        allow_layer_mismatch=True,
        allow_width_mismatch=True,
        allow_type_mismatch=True,
    )
    options = {"instance_namer": lambda ref: ref.name, "on_dangling_port": "ignore"}
    assert parent.get_netlist(**options)["nets"]
    netlist = get_circuit_netlist(parent, **options)
    assert not netlist["connections"]
    assert not netlist["nets"]
