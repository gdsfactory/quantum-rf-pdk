"""Checks on the committed KLayout technology file."""

import xml.etree.ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import]

from qpdk.config import PATH
from qpdk.tech import LAYER_CONNECTIVITY


def _technology() -> ET.Element:
    """Return the root element of ``tech.lyt``."""
    return ET.parse(PATH.lyt).getroot()  # ruff: ignore[suspicious-xml-element-tree-usage]


def test_tech_lyt_is_qpdk_technology() -> None:
    root = _technology()
    assert root.tag == "technology"
    assert root.findtext("name") == "qpdk"


def test_connectivity_is_conductor_via_conductor() -> None:
    # KLayout's net tracer only parses three-layer connections
    assert all(len(spec) == 3 for spec in LAYER_CONNECTIVITY)


def test_tech_lyt_connectivity_matches_layer_connectivity() -> None:
    root = _technology()
    written = {
        tuple(connection.text.split(","))
        for connection in root.iter("connection")
        if connection.text is not None
    }
    assert written == {tuple(spec) for spec in LAYER_CONNECTIVITY}
