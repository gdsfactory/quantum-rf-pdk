"""LVS checks for the checked-in schematic and layout fallback."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import xml.etree.ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import]
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import gdsfactory as gf
import pytest
import yaml
from conftest import GFP_REQUIRED_ENV, import_gfp_module

from qpdk import PDK
from qpdk.cells.jofet import jofet, jofet_gate_access
from qpdk.tech import LAYER

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

pytestmark = pytest.mark.gfp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_STEM = "resonator_test_chip_yaml"
SAMPLE_DIR = PROJECT_ROOT / "qpdk/samples"
GSCH_PATH = SAMPLE_DIR / f"{SAMPLE_STEM}.gsch"
PIC_YML_PATH = SAMPLE_DIR / f"{SAMPLE_STEM}.pic.yml"


def _require_gfp_sdk(*, allow_module_level: bool = False) -> None:
    """Skip or fail when no GDSFactory+ SDK can install with gdsfactory 10."""
    if importlib.util.find_spec("gdsfactoryplus") is not None:
        return
    reason = (
        "GDSFactory+ has no release compatible with gdsfactory 10; "
        "install a compatible SDK build to run these integration tests"
    )
    if os.environ.get(GFP_REQUIRED_ENV) == "1":
        pytest.fail(reason)
    pytest.skip(reason, allow_module_level=allow_module_level)


@dataclass(frozen=True, slots=True, kw_only=True)
class SchematicProject:
    """Temporary project containing the checked-in schematic."""

    root: Path
    gsch: Path


@pytest.fixture(scope="module")
def gfp_check() -> ModuleType:
    """Provide the GDSFactory+ verification API."""
    _require_gfp_sdk()
    return import_gfp_module("gdsfactoryplus.check")


@pytest.fixture(scope="module")
def schematic_project(tmp_path_factory: pytest.TempPathFactory) -> SchematicProject:
    """Copy the real schematic with the model index needed by LVS."""
    root = tmp_path_factory.mktemp("gfp_lvs")
    document = json.loads(GSCH_PATH.read_text())
    model_ids = sorted({
        item["model"]
        for item in document.values()
        if isinstance(item, dict) and item.get("model")
    })
    gsch = root / GSCH_PATH.name
    gsch.write_text(GSCH_PATH.read_text())
    (root / "models.nyanlib").write_text(
        json.dumps({
            f"models:{model_id}": {
                "name": model_id.rsplit(".", maxsplit=1)[-1],
                "type": "ckt",
                "tags": ["qpdk"],
            }
            for model_id in model_ids
        })
    )
    return SchematicProject(root=root, gsch=gsch)


def _strip_cross_section_settings(circuit: gf.Component) -> None:
    """Drop the multisection cross-section info gdsfactory >= 9.51 adds to ports.

    gdsfactory 9.51 serializes the full cross-section into
    ``port.info["cross_section_settings"]`` for multisection cross-sections,
    and the nested section dicts carry their own ``name`` keys. elvis-lvs
    (0.2.1) takes the first ``name`` it sees in the GDS port metadata, so every
    port reads back as a section name (``_default``) instead of its real name
    and LVS reports the whole netlist as mismatched. Drop the key until
    elvis-lvs can parse nested port info.
    """
    visited: set[str] = set()

    def walk(cell: gf.Component) -> None:
        """Drop the cross-section metadata from a cell and its children."""
        if cell.name in visited:
            return
        visited.add(cell.name)
        for port in cell.ports:
            info = port.info
            if hasattr(info, "model_dump"):
                if "cross_section_settings" in info.model_dump(exclude_defaults=True):
                    del info.cross_section_settings
                continue
            data = copy.deepcopy(dict(info))
            if "cross_section_settings" not in data:
                continue
            del data["cross_section_settings"]
            cell.set_port_info(port.name, data)
        for instance in cell.insts:
            walk(instance.cell)

    walk(circuit)


def _write_layout(pic_yml: Path, output_dir: Path) -> Path:
    """Materialize a fallback using the schematic's top-cell name."""
    PDK.activate()
    gds_path = output_dir / f"{SAMPLE_STEM}.gds"
    circuit = gf.read.from_yaml(pic_yml, name=SAMPLE_STEM)
    _strip_cross_section_settings(circuit)
    circuit.write_gds(gds_path)
    return gds_path


def _item_description(item: ET.Element) -> str:
    """Return the text descriptions carried by an LVS report item."""
    descriptions = []
    for value in item.findall("./values/value"):
        text = value.text or ""
        if not text.startswith("text: "):
            continue
        description = text.removeprefix("text: ").strip()
        with suppress(SyntaxError, ValueError):
            description = ast.literal_eval(description)
        descriptions.append(description)
    return "; ".join(descriptions)


def test_lvs_matches_checked_in_sources(
    gfp_check: ModuleType,
    schematic_project: SchematicProject,
    tmp_path: Path,
) -> None:
    """Match the real schematic against its generated layout fallback."""
    xml = gfp_check.check_lvs(
        str(_write_layout(PIC_YML_PATH, tmp_path)),
        str(schematic_project.gsch),
        "qpdk",
        project_root=str(schematic_project.root),
    )
    root = ET.fromstring(xml)  # ruff: ignore[suspicious-xml-element-tree-usage]

    assert root.tag == "report-database"
    assert not list(root.iter("item"))


def test_lvs_rejects_broken_layout_fallback(
    gfp_check: ModuleType,
    schematic_project: SchematicProject,
    tmp_path: Path,
) -> None:
    """Catch a top-level connection dropped from the layout fallback."""
    broken_pic_yml = tmp_path / PIC_YML_PATH.name
    broken_pic_yml.write_text(
        PIC_YML_PATH.read_text().replace("  o4: probe_east_bot,waveport\n", "")
    )
    xml = gfp_check.check_lvs(
        str(_write_layout(broken_pic_yml, tmp_path)),
        str(schematic_project.gsch),
        "qpdk",
        project_root=str(schematic_project.root),
    )
    root = ET.fromstring(xml)  # ruff: ignore[suspicious-xml-element-tree-usage]
    items = list(root.iter("item"))
    descriptions = " | ".join(_item_description(item) for item in items)

    assert items
    assert "o4" in descriptions


@gf.cell
def jofet_lead(
    width: float, length: float = 20.0, layer: str = "GRAPHENE_CONTACT"
) -> gf.Component:
    """Straight lead with an electrical port at each end."""
    c = gf.Component()
    c.add_polygon(
        [(0, -width / 2), (length, -width / 2), (length, width / 2), (0, width / 2)],
        layer=getattr(LAYER, layer),
    )
    for name, x, orientation in (("e1", 0, 180), ("e2", length, 0)):
        c.add_port(
            name,
            center=(x, 0),
            width=width,
            orientation=orientation,
            layer=getattr(LAYER, layer),
            port_type="electrical",
        )
    return c


def _jofet_schematic(device: str) -> dict:
    """JoFET with a lead on each terminal, as wide as the terminal port."""
    ports = (jofet if device == "jofet" else jofet_gate_access)().ports
    return {
        "instances": {
            "J1": {"component": device},
            "lead_s": {
                "component": "jofet_lead",
                "settings": {"width": ports["s"].width},
            },
            "lead_d": {
                "component": "jofet_lead",
                "settings": {"width": ports["d"].width},
            },
            "lead_g": {
                "component": "jofet_lead",
                "settings": {"width": ports["g"].width, "layer": "TOP_GATE"},
            },
        },
        "placements": {"J1": {"x": 0, "y": 0}},
        "connections": {"lead_s,e2": "J1,s", "lead_d,e1": "J1,d", "lead_g,e1": "J1,g"},
        "ports": {"S": "lead_s,e1", "D": "lead_d,e2", "G": "lead_g,e2"},
    }


def _gate_open(netlist: dict) -> None:
    """Remove the gate connection and move the gate lead away."""
    del netlist["connections"]["lead_g,e1"]
    netlist["placements"]["lead_g"] = {"x": 0, "y": 30}


def _pin_swap(netlist: dict) -> None:
    """Swap the top-level drain and gate pins, as a wrong pad assignment would."""
    netlist["ports"]["D"], netlist["ports"]["G"] = "lead_g,e2", "lead_d,e2"


@pytest.fixture
def jofet_pdk() -> None:
    """Make the test lead cell resolvable in the JoFET LVS netlists.

    gdsfactory 10 resolves the ``@gf.cell`` declaration through the open store,
    so no PDK copy is needed to expose ``jofet_lead``.
    """
    return


@pytest.mark.usefixtures("jofet_pdk")
@pytest.mark.parametrize("device", ["jofet", "jofet_gate_access"])
@pytest.mark.parametrize(
    ("edit", "short_layer", "categories"),
    [
        (None, None, set()),
        (_gate_open, None, {"LVS.open", "LVS.net.missing_in_layout"}),
        (_pin_swap, None, {"LVS.port.mismatch"}),
        (None, "GRAPHENE_CONTACT", {"LVS.short", "LVS.net.missing_in_schematic"}),
        (None, "TOP_GATE", {"LVS.short", "LVS.net.missing_in_schematic"}),
    ],
    ids=["clean", "gate_open", "pin_swap", "contact_short", "gate_short"],
)
def test_lvs_jofet_terminals(
    gfp_check: ModuleType,
    tmp_path: Path,
    edit: Callable[[dict], None] | None,
    short_layer: str | None,
    categories: set[str],
    device: str,
) -> None:
    """Check JoFET pin assignments and wiring outside the LVS black box."""
    netlist = _jofet_schematic(device)
    if short_layer == "TOP_GATE":
        netlist["instances"]["gate_probe"] = {
            "component": "jofet_lead",
            "settings": {"width": 0.5, "layer": "TOP_GATE"},
        }
        netlist["placements"]["gate_probe"] = {"x": 5, "y": 25}
        netlist["ports"]["PROBE"] = "gate_probe,e2"
    schematic = tmp_path / "jofet_lvs.pic.yml"
    schematic.write_text(yaml.safe_dump(netlist))
    layout = copy.deepcopy(netlist)
    if edit:
        edit(layout)
    layout_yml = tmp_path / "jofet_layout.pic.yml"
    layout_yml.write_text(yaml.safe_dump(layout))
    case = edit.__name__.removeprefix("_") if edit else "clean"
    if short_layer:
        case = f"short_{short_layer.lower()}"
    gds_path = tmp_path / f"jofet_{case}.gds"
    circuit = gf.read.from_yaml(layout_yml, name=gds_path.stem)
    if short_layer == "GRAPHENE_CONTACT":
        x = (jofet if device == "jofet" else jofet_gate_access)().ports["d"].center[
            0
        ] + 7
        # Bridge the external leads outside the channel without changing the ports.
        circuit.add_polygon(
            [
                (-x - 1, 2),
                (-x, 2),
                (-x, 15),
                (x, 15),
                (x, 2),
                (x + 1, 2),
                (x + 1, 16),
                (-x - 1, 16),
            ],
            layer=LAYER.GRAPHENE_CONTACT,
        )
    if short_layer == "TOP_GATE":
        circuit.add_polygon(
            [(-0.1, 24.9), (6, 24.9), (6, 25.1), (-0.1, 25.1)], layer=LAYER.TOP_GATE
        )
    circuit.write_gds(gds_path)

    xml = gfp_check.check_lvs(
        str(gds_path), str(schematic), "qpdk", project_root=str(tmp_path)
    )
    root = ET.fromstring(xml)  # ruff: ignore[suspicious-xml-element-tree-usage]

    assert root.tag == "report-database"
    assert {item.findtext("category") for item in root.iter("item")} == categories
