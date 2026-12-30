"""Four independent CPW excitations and the central return strip."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from qpdk import cells
from qpdk.models.datasets import Dataset, s_parameters_model
from qpdk.simulation import FEM_LAYERS


@pytest.fixture
def coupled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes")
    )
    return importlib.import_module("coupler_driven")


@pytest.mark.parametrize("length", [200, 400])
def test_launch_geometry(coupled, length: int) -> None:
    device = coupled.cpw_driven.coupon(cells.coupler_straight(length=length, gap=20))
    assert [tuple(device.ports[name].center) for name in coupled.PORTS] == [
        (0, 0),
        (0, 30),
        (length, 30),
        (length, 0),
    ]
    metal = device.get_region(FEM_LAYERS["SUPERCONDUCTOR"]).merged()
    boxes = sorted(
        (p.bbox().to_dtype(device.kcl.dbu) for p in metal.each()),
        key=lambda b: b.bottom,
    )
    assert [(b.bottom, b.top) for b in boxes] == [
        (-111, -11),
        (-5, 5),
        (11, 19),
        (25, 35),
        (41, 141),
    ]
    assert all((b.left, b.right) == (0, length) for b in boxes)


def test_missing_strip(coupled, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ground strip"):
        coupled.prepare({"length": 200, "gap": 12}, tmp_path, 1)


@pytest.mark.palace
def test_coupler_config(coupled, tmp_path: Path) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    coupled.prepare({"length": 200, "gap": 20}, tmp_path, 1)
    config = json.loads((tmp_path / "config.json").read_text())
    ports = config["Boundaries"]["LumpedPort"]
    assert [p["Excitation"] for p in ports] == [1, 2, 3, 4]
    assert all(p["R"] == 50 and len(p["Elements"]) == 2 for p in ports)
    assert len({a for p in ports for e in p["Elements"] for a in e["Attributes"]}) == 8
    info = json.loads((tmp_path / "port_information.json").read_text())
    indices = {port["name"]: port["portnumber"] for port in info["ports"]}
    assert [indices[name] for name in coupled.PORTS] == [1, 3, 4, 2]


def test_stored_coupling(coupled) -> None:
    data = Dataset(coupled.RECIPE.name)
    grid = data.grid("s_parameters", allow_missing=False)
    assert grid.terminals == ("o1", "o2", "o3", "o4")
    assert grid.values.shape == (2, 1, 3, 4, 4)
    assert data.metadata.provenance["validation"]["admission_status"] == "pilot"
    assert np.linalg.svd(grid.values, compute_uv=False).max() <= 1.01
    np.testing.assert_allclose(grid.values, grid.values.swapaxes(-1, -2), atol=1e-7)
    model = s_parameters_model(data)
    for length, near, far in [
        (200, 0.00469565, 0.00019651),
        (400, 0.00944836, 0.00052649),
    ]:
        s = model(f=6e9, length=length, gap=20)
        assert abs(s["o4", "o1"]) > 0.99
        np.testing.assert_allclose(
            [abs(s["o2", "o1"]), abs(s["o3", "o1"])], [near, far], rtol=1e-4
        )


@pytest.mark.palace
@pytest.mark.usefixtures("coupled")
@pytest.mark.parametrize("amr", [True, False])
def test_matched_bridge_mesh(
    amr: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    local = importlib.import_module("cpw_local_mesh")
    output = tmp_path / "local"
    monkeypatch.setattr(
        "sys.argv",
        ["cpw_local_mesh", str(output), "--coupled"] + (["--amr"] if amr else []),
    )
    local.main()
    on, off = output / "bridged", output / "unbridged"
    config = json.loads((on / "config.json").read_text())
    bridge = config["Boundaries"]["PEC"]["Attributes"].pop()
    assert bridge == 15
    assert config["Model"]["Refinement"]["MaxIts"] == (3 if amr else 0)
    assert [p["Excitation"] for p in config["Boundaries"]["LumpedPort"]] == [1, 2, 3, 4]
    assert config == json.loads((off / "config.json").read_text())
    assert (on / "port_information.json").read_bytes() == (
        off / "port_information.json"
    ).read_bytes()
    a, b = [(d / "palace.msh").read_text().split("$Nodes\n")[1] for d in (on, off)]
    nodes, elements = a.split("$EndNodes")
    assert b.startswith(nodes)
    xyz = np.loadtxt(nodes.splitlines()[1:])[:, 1:]
    faces = [
        list(map(int, row.split()[5:]))
        for row in elements.splitlines()
        if row.split()[1:4] == ["2", "2", "15"]
    ]
    points = xyz[np.array(faces).ravel() - 1]
    assert set(points[np.isclose(points[:, 2], 300), 1]) == {-15, 15, 45}
    assert np.isclose(points[:, 2].max(), 303)
    volumes = [
        [
            row.split()[3:]
            for row in mesh.split("$Elements\n")[1].splitlines()
            if row.split()[1:2] == ["4"]
        ]
        for mesh in (a, b)
    ]
    assert volumes[0]
    assert volumes[0] == volumes[1]


def test_stored_ground_strap() -> None:
    data = Dataset("coupler_local_palace")
    assert data.metadata.provenance["validation"]["admission_status"] == "pilot"
    far = []
    for strap in ("off", "on"):
        model = s_parameters_model(data, strap=strap)
        s = model(f=8e9, length=400, gap=20)
        assert abs(s["o4", "o1"]) > 0.99
        far.append(20 * np.log10(abs(s["o3", "o1"])))
    np.testing.assert_allclose(far, [-58.3187, -58.6528], atol=1e-4)


@pytest.mark.palace
@pytest.mark.usefixtures("coupled")
def test_bridge_spacing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    local = importlib.import_module("cpw_local_mesh")
    output = tmp_path / "study"
    argv = ["cpw_local_mesh", str(output), "--spacing-study"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit):
        local.main()
    argv.extend(["--coupled", "--amr"])
    with pytest.raises(SystemExit):
        local.main()
    argv.pop()
    local.main()
    layouts = local._layouts(200)
    assert layouts["cluster"] == [12, 32, 168, 188]
    assert layouts["spread"] == [12, 50, 150, 188]
    assert len(layouts) == 8
    control = (output / "open" / "palace.msh").read_text().split("$Nodes\n")[1]
    nodes, elements = control.split("$EndNodes")
    xyz = np.loadtxt(nodes.splitlines()[1:])[:, 1:]

    def volume(mesh: str) -> list[list[str]]:
        return [r.split()[3:] for r in mesh.splitlines() if r.split()[1:2] == ["4"]]

    reference = volume(elements)
    assert reference
    for name, positions in layouts.items():
        folder = output / name
        config = json.loads((folder / "config.json").read_text())
        assert config["Solver"]["Driven"]["Samples"] == [
            {"Type": "Point", "Freq": [8], "SaveStep": 0}
        ]
        assert config["Solver"]["Linear"]["Tol"] == pytest.approx(1e-10)
        bc = config["Boundaries"]
        assert bc["PEC"]["Attributes"] == ([3, 15] if positions else [3])
        assert [p["Excitation"] for p in bc["LumpedPort"]] == [1, 0, 0, 0]
        mesh = (folder / "palace.msh").read_text().split("$Nodes\n")[1]
        assert mesh.startswith(nodes)
        assert volume(mesh.split("$EndNodes")[1]) == reference
        faces = [
            list(map(int, row.split()[5:]))
            for row in mesh.split("$EndNodes")[1].splitlines()
            if row.split()[1:4] == ["2", "2", "15"]
        ]
        if not positions:
            assert not faces
            continue
        points = xyz[np.array(faces).ravel() - 1]
        for x in positions:
            contact = points[
                (abs(points[:, 0] - x) < 3.001) & np.isclose(points[:, 2], 300)
            ]
            assert set(contact[:, 1]) == {-15, 15, 45}


@pytest.mark.palace
@pytest.mark.usefixtures("coupled")
@pytest.mark.parametrize("steps", [0, 6])
def test_launch_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: int
) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    local = importlib.import_module("cpw_local_mesh")
    output = tmp_path / "launch"
    argv = ["cpw_local_mesh", str(output), "--launch-pair"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit):
        local.main()
    argv.extend(["--coupled", "--spacing-study"])
    with pytest.raises(SystemExit):
        local.main()
    argv.pop()
    if steps:
        argv.extend(["--amr-steps", str(steps)])
    local.main()
    assert {d.name for d in output.iterdir()} == {"open", "near"}
    config = json.loads((output / "near" / "config.json").read_text())
    bridge = config["Boundaries"]["PEC"]["Attributes"].pop()
    assert bridge == 15
    assert config == json.loads((output / "open" / "config.json").read_text())
    assert [p["Excitation"] for p in config["Boundaries"]["LumpedPort"]] == [1, 2, 3, 4]
    assert config["Model"]["Refinement"]["MaxIts"] == steps
    samples = config["Solver"]["Driven"]["Samples"]
    if steps:
        assert samples[0]["Freq"] == [8]
    else:
        assert samples == [
            {"Type": "Linear", "MinFreq": 4, "MaxFreq": 8, "FreqStep": 2, "SaveStep": 0}
        ]
        assert config["Solver"]["Linear"]["Type"] == "AMS"
    mesh = (output / "near" / "palace.msh").read_text()
    nodes, elements = mesh.split("$Nodes\n")[1].split("$EndNodes")
    assert (
        (output / "open" / "palace.msh")
        .read_text()
        .split("$Nodes\n")[1]
        .startswith(nodes)
    )
    xyz = np.loadtxt(nodes.splitlines()[1:])[:, 1:]
    faces = [
        list(map(int, r.split()[5:]))
        for r in elements.splitlines()
        if r.split()[1:4] == ["2", "2", "15"]
    ]
    x = xyz[np.array(faces).ravel() - 1, 0]
    np.testing.assert_allclose(
        [x.min(), x[x < 100].max(), x[x > 100].min(), x.max()], [9, 15, 185, 191]
    )


def test_stored_launch_pair() -> None:
    data = Dataset("coupler_launch_palace")
    assert data.metadata.provenance["validation"]["admission_status"] == "pilot"
    check = data.metadata.provenance["validation"]["mesh_check"]
    assert check["passed"]
    for length in ("200", "400"):
        rows = check["cases"][length]["comparisons"]
        assert [row["frequency_GHz"] for row in rows] == [4, 6, 8]
        assert max(row["max_complex_change"] for row in rows) <= 2e-4
        assert max(row["max_far_relative_change"] for row in rows) <= 0.05
    grid = data.grid("s_parameters", allow_missing=False)
    assert grid.terminals == ("o1", "o2", "o3", "o4")
    assert grid.values.shape == (2, 1, 3, 4, 4)
    np.testing.assert_allclose(
        grid.values, grid.values.swapaxes(-1, -2), atol=1e-8, rtol=0
    )
    assert np.linalg.svd(grid.values, compute_uv=False).max() < 1 + 1e-7
    model = s_parameters_model(data)
    for length, far in [
        (200, [-81.90333, -78.38324, -75.88690]),
        (400, [-76.34666, -72.83774, -70.35706]),
    ]:
        s = model(f=np.array([4e9, 6e9, 8e9]), length=length, gap=20)
        assert np.all(np.abs(s["o4", "o1"]) > 0.99)
        np.testing.assert_allclose(
            20 * np.log10(abs(s["o3", "o1"])), far, atol=1e-4, rtol=0
        )


@pytest.mark.usefixtures("coupled")
def test_interface_conformity() -> None:
    interface = importlib.import_module("_coupler_interface")
    nodes = {
        1: (9.0, 5.0, 300.0),
        2: (10.0, 5.0, 300.0),
        3: (9.0, 6.0, 300.0),
        4: (9.0, 5.0, 299.0),
        5: (9.0, 5.0, 301.0),
    }
    cells = [(2, 2, 13, 1, 1, 2, 3), (4, 2, 1, 2, 1, 3, 2, 4), (4, 2, 2, 3, 1, 2, 3, 5)]
    surfaces = []
    for side in ("surface", "silicon", "air", "both"):
        points = nodes.copy()
        mesh = interface._layer(points, cells, 200, side)
        faces = {frozenset(c[4:]) for c in mesh if c[0] == 2}
        assert len(faces) == 3
        surfaces.append({frozenset(points[v] for v in face) for face in faces})
        for tag, medium in ((1, "silicon"), (2, "air")):
            tets = [c[4:] for c in mesh if c[2] == tag]
            assert {
                frozenset(v for v in t if points[v][2] == 300)
                for t in tets
                if sum(points[v][2] == 300 for v in t) == 3
            } == faces
            xyz = np.array([[points[v] for v in t] for t in tets])
            det = np.linalg.det(xyz[:, 1:] - xyz[:, :1])
            assert det.min() > 0
            assert det.sum() == pytest.approx(1)
            assert (len(tets) > 3) == (side in {medium, "both"})
    assert all(f == surfaces[0] for f in surfaces)


@pytest.mark.palace
@pytest.mark.usefixtures("coupled")
def test_interface_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    local = importlib.import_module("cpw_local_mesh")
    original = local._coupler_interface.refine
    before: dict[str, int] = {}

    def record_nodes(path: Path, length: int, layers: int, side: str) -> None:
        before[path.parent.name] = int(
            path.read_text(encoding="ascii").split("$Nodes\n")[1].splitlines()[0]
        )
        original(path, length, layers, side)

    monkeypatch.setattr(local._coupler_interface, "refine", record_nodes)
    output = tmp_path / "interface"
    argv = [
        "cpw_local_mesh",
        str(output),
        "--coupled",
        "--interface-layers",
        "1",
        "--order",
        "3",
    ]
    monkeypatch.setattr("sys.argv", [*argv, "--amr"])
    with pytest.raises(SystemExit):
        local.main()
    monkeypatch.setattr("sys.argv", argv)
    local.main()
    cfg = json.loads((output / "near" / "config.json").read_text())
    assert cfg["Solver"]["Order"] == 3
    assert cfg["Solver"]["Driven"]["Samples"][0]["Freq"] == [8]
    assert [p["Excitation"] for p in cfg["Boundaries"]["LumpedPort"]] == [1, 0, 0, 0]
    meshes = [
        (output / name / "palace.msh").read_text().split("$Nodes\n")[1]
        for name in ("open", "near")
    ]
    assert meshes[0].split("$EndNodes")[0] == meshes[1].split("$EndNodes")[0]
    xyz = np.loadtxt(meshes[0].split("$EndNodes")[0].splitlines()[1:])[:, 1:]
    assert before["open"] == before["near"]
    added = xyz[before["near"] :]
    assert added[:, 2].min() < 300 < added[:, 2].max()
    assert np.any(added[:, 2] == 300)


@pytest.mark.parametrize("length", [200, 400])
@pytest.mark.usefixtures("coupled")
def test_structured_launch_mesh(tmp_path: Path, length: int) -> None:
    launch = importlib.import_module("coupler_launch")
    path = tmp_path / "palace.msh"
    launch._mesh(path, length)
    points, cells = (
        path
        .read_text(encoding="ascii")
        .split("$Nodes\n")[1]
        .split("$EndNodes\n$Elements\n")
    )
    xyz = np.loadtxt(points.splitlines()[1:])[:, 1:]
    records = [list(map(int, row.split())) for row in cells.splitlines()[1:-1]]
    quads = np.array([r for r in records if r[1] == 3])
    faces = xyz[quads[:, 5:] - 1]
    areas = np.prod(np.sort(np.ptp(faces, axis=1))[:, 1:], axis=1)
    totals = np.bincount(quads[:, 3], weights=areas)
    np.testing.assert_allclose(totals[4:12], 30)
    np.testing.assert_allclose(
        totals[[3, 13, 15]], [228 * length, 24 * (length - 10), 828]
    )
    ports = faces[(quads[:, 3] >= 4) & (quads[:, 3] <= 11)]
    assert np.allclose(ports[:, :, 2], 300)
    for tag, y in enumerate([-8, 8, 8, -8, 22, 38, 38, 22], 4):
        sheet = faces[quads[:, 3] == tag]
        x = 2.5 if tag in {4, 5, 8, 9} else length - 2.5
        np.testing.assert_allclose(
            (sheet.min(axis=(0, 1)) + sheet.max(axis=(0, 1))) / 2, [x, y, 300]
        )
    bricks = np.array([r for r in records if r[1] == 5])
    bounds = xyz[bricks[:, [5, 11]] - 1]
    spans = bounds[:, 1] - bounds[:, 0]
    assert np.all(spans > 0)
    np.testing.assert_allclose(spans.min(axis=0)[1:], 1.2 / 27)
    volumes = np.bincount(bricks[:, 3], weights=spans.prod(axis=1))
    np.testing.assert_allclose(volumes[1:], length * 252 * 300)


@pytest.mark.palace
@pytest.mark.usefixtures("coupled")
def test_structured_launch_config(tmp_path: Path) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    launch = importlib.import_module("coupler_launch")
    with pytest.raises(ValueError, match="gap"):
        launch.prepare({"length": 200, "gap": 25}, tmp_path, 1)
    launch.prepare({"length": 200, "gap": 20}, tmp_path, 1)
    cfg = json.loads((tmp_path / "config.json").read_bytes())
    assert cfg["Boundaries"]["PEC"]["Attributes"] == [3, 15]
    assert [port["Excitation"] for port in cfg["Boundaries"]["LumpedPort"]] == [
        1,
        2,
        3,
        4,
    ]
    assert cfg["Solver"]["Order"] == 2
    assert cfg["Solver"]["Driven"]["AdaptiveTol"] == 0
