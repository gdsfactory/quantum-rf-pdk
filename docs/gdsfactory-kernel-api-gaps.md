# KLayout geometry API gaps in the gdsfactory kernel

<!-- markdownlint-disable MD013 -->

Scope: QPDK pre-migration `main` (69f0e629) compared with the QPDK gdsfactory migration worktree, the installed stubs
`.venv/lib/python3.14/site-packages/gdsfactory/_gdsf/kernel.pyi` and `__init__.pyi`, and the Rust checkout at
`/Users/nikosavola/Library/Caches/uv/git-v2/checkouts/62856e35f57204df/4d52e6406` (including
`specs/gdsf-kernel-klayout-audit.md`).

Scale of the migration: 56 Python files on main imported `klayout.db`, `gf.kdb`, or kfactory/KLayout `kdb`; main has 296
`kdb.` references. The current tree imports the private `gdsfactory._gdsf.kernel` in 27 files, defines a component-layer
`_region`/`_layer_region`/`component_region` helper in 27 files, and defines `_box_region`/`box_region` in 12 files.

Status key: `present` means a usable equivalent exists; `partial` means present but missing options, semantics, or
precision; `missing` means no equivalent or only a manual reimplementation.

Implementation status: the gdsfactory `qpdk-kernel-api-helpers` branch adds `kernel.Bbox.enlarged(dx, dy=None)` and
`center()`, `kernel.Polygon.bbox()`, `inside()`, `moved()` and `is_box()`, `kernel.Edge.intersects()`, `overlap()` and
`intersection_point()`, `kernel.Region(...)` construction from shapes, polygon lists and other regions, and public
`Bounds.enlarged()` and `Bounds.center()`. The remaining candidates are still open upstream.

## Inventory

### Region construction, booleans, selectors, measurements, axes

| KLayout API                                                                                                                             | QPDK main use                                                                                                                                                                                                                                                                                                                             | gdsfactory replacement                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Status                                  | Current QPDK workaround                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| --------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Component.get_region(layer)`, `kdb.Region(component.begin_shapes_rec(index))`, `RecursiveShapeIterator`, `layout.layer(*layer)`        | 69 `get_region` calls in 22 files, 67 `begin_shapes_rec` calls in 29 files: `qpdk/cells/_coupling.py:37`, `qpdk/cells/capacitor.py:468`, `qpdk/simulation/fem.py:101`, `qpdk/models/datasets/recipes/_experiment.py:339`, `tests/test_jofet.py:33`                                                                                        | `Component.get_polygons(merge=..., by="tuple", layers=...)`, `Component.polygon_contours`, `Component.polygons`, `gf.merge`, `gf.boolean`; no Component to kernel `Region` bridge; `kernel.Region.from_walks` exists but needs `Contour` objects                                                                                                                                                                                                                                                    | partial                                 | `_region`, `_layer_region`, `component_region`, `_metal_region`, `_walks_region`, `_layer_component` helpers; e.g. `qpdk/models/datasets/recipes/_experiment.py:322`, `qpdk/simulation/comsol.py:193`, `qpdk/simulation/fem.py:73`, `qpdk/cells/jofet.py:75`, `tests/test_3d.py:49`, `tests/test_jofet.py:51`                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `kdb.Region(Box/DBox.to_itype/Polygon)`, `Region()` plus `insert`                                                                       | `kdb.Region(kdb.Box(...))`, `Region(DPolygon.ellipse(...).to_itype(...))`, `Region(dbox.to_itype(...))` throughout recipes and tests, e.g. `qpdk/cells/drum.py:47`, `qpdk/models/datasets/recipes/_readout.py:62-68`, `tests/test_3d.py:38`                                                                                               | `kernel.Region([Polygon(...)])`; `Region.insert` accepts `Polygon`, `Contour`, `Bbox`, `Region`, polygon list, or point list; `Region(...)` constructor accepts only a sequence of `Polygon`; `Bbox` and `Polygon` single arguments fail                                                                                                                                                                                                                                                            | partial                                 | `_box_region` builds a four-point `kernel.Polygon`; 12 files, e.g. `qpdk/simulation/fem.py:229`, `qpdk/models/datasets/recipes/_experiment.py:315`, `tests/test_jofet_drc.py:45`, `.github/palace_smoke.py:58`; `_polygon` at `tests/comsol/test_comsol_layout.py:53`                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `DPolygon.ellipse(DBox, npoints)`                                                                                                       | `qpdk/cells/drum.py:47`, `qpdk/cells/hyperbolic.py:159`, `tests/test_simulation.py:81`, `tests/test_hyperbolic_cells.py:229-230`, `notebooks/src/palace_flipmon_flip_chip.py:180`                                                                                                                                                         | No kernel ellipse or circle polygon helper; public `gf.components.circle`/`ellipse` return components, not kernel polygons                                                                                                                                                                                                                                                                                                                                                                          | missing                                 | NumPy sine/cosine polygons: `qpdk/cells/drum.py:28` (`_disc`), `qpdk/cells/hyperbolic.py:186` (`_disk_polygon`), `tests/test_hyperbolic_cells.py:69` (`_disk`), `tests/test_simulation.py:159` (`_bump`), `notebooks/src/palace_flipmon_flip_chip.py:178` (`_bump`)                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `DPath([DPoint, DPoint], width).polygon().to_itype(_GRID)`                                                                              | `qpdk/cells/hyperbolic.py:154-155`, `qpdk/cells/gatemon.py:208-212`                                                                                                                                                                                                                                                                       | Public `Component.add_path(layer, width, points)` and `Component.add_polygon` work; no kernel `Path` or `DPath`                                                                                                                                                                                                                                                                                                                                                                                     | missing                                 | `qpdk/cells/hyperbolic.py:193` (`_strip_polygon`) builds the flat-ended strip; `qpdk/cells/gatemon.py:294` uses `Component.add_path`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `Region` arithmetic plus, `or`, `and`, minus, xor, `merge()`, `merged()`                                                                | 85 `merged()` uses; e.g. `qpdk/cells/capacitor.py:474`, `qpdk/cells/hyperbolic.py:183-184`, `qpdk/cells/junction_array.py:122,132`, `qpdk/simulation/fem.py:272`, recipes and tests                                                                                                                                                       | Kernel operators, `merge`/`merged`, `boolean`; public `gf.boolean`, `gf.merge`, `gf.select`                                                                                                                                                                                                                                                                                                                                                                                                         | present, boolean semantics partial      | `_subtract_pieces` `qpdk/cells/drum.py:101`; `_unmerged_etch_polygons` `qpdk/cells/hyperbolic.py:251`; `Component` wrappers `_union`/`_subtract`/`_intersect` `qpdk/cells/drum.py:68-99`, `_boolean` in tests                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `Region.sized(d)` and `size(d)`                                                                                                         | 12 uses: `qpdk/cells/_coupling.py:73`, `qpdk/cells/hyperbolic.py:479`, `qpdk/models/datasets/recipes/jofet.py:140`, `tests/test_hyperbolic_cells.py:103,217,239`, `tests/test_vortex.py:141,164`, `tests/test_cells_edge_cases.py:337`                                                                                                    | Kernel `sized`/`size` present, marked partial in the upstream audit (sharp self-intersecting polygons and small-radius corner differences; `specs/gdsf-kernel-klayout-audit.md:173-178,232-233`); public `Component.offset(layer, distance, corner_mode=2)`                                                                                                                                                                                                                                         | partial                                 | `Component.offset` at `qpdk/cells/_coupling.py:96`, `qpdk/tech.py:248`, `tests/test_hyperbolic_cells.py:52`, `tests/test_cells_edge_cases.py:350`; `_inset_convex_polygon` `qpdk/cells/hyperbolic.py:132` replaces negative sizing on a convex polygon                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `Region.moved(Vector)`, `Vector`                                                                                                        | `Region.moved(kdb.Vector(...))` in `main:tests/test_jofet_drc.py:249,267`, `main:tests/models/test_component_dataset_flow.py:231`; `Box.enlarged(kdb.Vector(...))` in `main:qpdk/simulation/palace_run.py:124`                                                                                                                            | Kernel `moved((dx, dy))` and `move` accept tuple/list or x/y object; no `Vector` or `DVector` class                                                                                                                                                                                                                                                                                                                                                                                                 | present for tuples, missing Vector type | Pass `(dx, dy)` tuples, e.g. `tests/test_jofet_drc.py:572-578`; kernel `Trans` handles quarter-turn placement; QPDK has no Vector helper                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `Region.each`, `each_merged`, `count`, `len`, `area`, `perimeter`, `is_empty`, `dup`                                                    | 26 `each`, 1 `each_merged`, 44 `count`, 22 `area`, 1 `perimeter`, 131 `is_empty`: `qpdk/cells/hyperbolic.py:474`, `qpdk/cells/junction_array.py:122-132`, `qpdk/models/datasets/recipes/drum.py:302`, recipes and tests                                                                                                                   | Kernel all present: `each`, `each_merged`, `count`, `__len__`, `area`, `perimeter`, `is_empty`, `dup`; `area`/`perimeter` return DBU integers; public `Component.area(layer)` returns um2, public `Component` has no `perimeter`                                                                                                                                                                                                                                                                    | present, public perimeter missing       | `_perimeter` `qpdk/cells/junction_array.py:287`; `_boundaries_touch` `qpdk/cells/junction_array.py:208` replaces `interacting` touch checks; `_polygon_count` `tests/test_junction_array.py:60`; tests multiply kernel `area()` by `dbu**2`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `Region.interacting`, `overlapping`, `not_overlapping`, `inside`, `not_inside`                                                          | 18 `interacting`, 2 `overlapping`, 2 `not_overlapping`, 8 `inside`: `qpdk/cells/junction_array.py:122`, `qpdk/models/datasets/recipes/_readout.py:31`, `qpdk/models/datasets/recipes/drum.py:180`, `qpdk/simulation/palace_run.py:141`, `tests/test_jofet_drc.py:77,87`                                                                   | Kernel all present; `Region.interacting` also accepts `Edges`; public `gf.select(a, b, relation=..., invert=...)` with `overlapping`, `interacting`, or `inside` selects whole merged islands only                                                                                                                                                                                                                                                                                                  | present                                 | Direct kernel use: `select_metal` `qpdk/models/datasets/recipes/_readout.py:31`, `_pick` `qpdk/models/datasets/recipes/drum.py:174`; `_readout.py:111-117` uses `&` checks                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `Polygon.inside(Point/DPoint)`                                                                                                          | `tests/test_gatemon.py:37`, `tests/test_resonators.py:47`, `notebooks/src/palace_driven_resonator.py:322`, `tests/comsol/test_comsol_layout.py:70`, `.github/palace_smoke.py:141`                                                                                                                                                         | `Polygon.contains(tuple[int, int])` and `point_in_polygon` present; `Region.contains` and `point_in_region` present; integer DBU tuples only, float coordinates raise `TypeError`; public `Component` has no point query                                                                                                                                                                                                                                                                            | partial                                 | `polygon.contains(integer_tuple)` in `tests/test_gatemon.py:63`, `tests/comsol/test_comsol_layout.py:70`; `_etch_covers` boolean probe `tests/test_resonators.py:54`; `_point_in_ring`/`_point_location` `tests/test_jofet_drc.py:192,213`; `_point_in_convex_polygon` `qpdk/cells/hyperbolic.py:117`                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `Region.bbox()`, `Polygon.bbox()` and `Bbox` methods `enlarged`, `center`, `to_dtype`, `to_itype`, `moved`, `contains`                  | 35 bbox chained uses: `qpdk/cells/capacitor.py:469-470`, `qpdk/cells/junction_array.py:410`, `qpdk/models/datasets/recipes/jofet.py:152`, `qpdk/simulation/matlab.py:23`, `qpdk/models/datasets/recipes/drum.py:292`, `tests/test_junction_array.py:112`, `tests/test_jofet.py:54`, `tests/test_3d.py:205`, `.github/palace_smoke.py:125` | Kernel `Region.bbox()` returns `kernel.Bbox` (left/bottom/right/top/min/max/p1/p2, width(), height(), contains(tuple), overlaps, union, include); `Polygon`/`Contour`/`Edge`/`EdgePairs`/`Edges` have `bounding_box()` or `bbox()`; `Polygon` has no `bbox()` alias; kernel `Bbox` has no `enlarged`, `center`, `moved`, `to_dtype`/`to_itype`, or four-coordinate constructor; public `Bounds` (Component `bbox`/`dbbox`, Instance `bbox`) has left/bottom/right/top/width()/height()/empty() only | partial                                 | Manual bounds arithmetic: `qpdk/cells/capacitor.py:317-324`, `qpdk/cells/junction_array.py:572-582`, `qpdk/models/datasets/recipes/jofet.py:156-168`, `qpdk/simulation/matlab.py:21-30`, `qpdk/cells/parametric_amplifier.py:41` (`_polygon_bounds`), `qpdk/cells/_coupling.py:25`, `notebooks/src/elmer_capacitance_interdigital.py:206` (`_expanded_bounds`), `qpdk/samples/simulate_resonator.py:86-95`; test helpers `_add_enlarged_rectangle` `tests/test_simulation.py:109`, `_ibox` `tests/test_3d.py:63`, `_bounds_um` `tests/test_junction_array.py:65`, `_bbox_um` `tests/test_coupling_markers.py:43`, `_bboxes_overlap` `tests/test_hyperbolic_cells.py:62`, `_x_center` `qpdk/models/datasets/recipes/jofet.py:111` |
| `Region.transformed(DCplxTrans)`, `Polygon.transformed(DCplxTrans)`                                                                     | `qpdk/cells/_coupling.py:39`, `main:tests/test_cells_edge_cases.py:326`, `tests/test_pdk.py:256`, `tests/test_hyperbolic_cells.py:29`, `qpdk/cells/junction_array.py:327-338`, `qpdk/cells/transmon.py` junction placement                                                                                                                | Kernel `Region.transformed` accepts kernel `Trans`, `ICplxTrans`, `IMatrix2d`, `IMatrix3d`; compat `kdb.DTrans` and public `gdsfactory.Trans` are not accepted; public `Instance` has no `transform` or `dcplx_trans`, and `Component` has no `transform`                                                                                                                                                                                                                                           | partial                                 | `reference_region` uses `ref.to_component()` `qpdk/cells/_coupling.py:50`; `transform_component` `qpdk/utils.py:175`; affine helpers `_parse_transform` `qpdk/utils.py:39`, `_transform_point` `qpdk/utils.py:74`, `_add_transformed_*` `qpdk/utils.py:95,128,156`; `_apply_affine`/`_compose_affine` `qpdk/cells/transmon.py:80,97`; `_patch_boxes` `qpdk/cells/parametric_amplifier.py:50`                                                                                                                                                                                                                                                                                                                                     |
| `Region.width_check`, `space_check`, `enclosed_check`, `enclosing_check`, `isolated_check`, `separation_check`, `Metrics.Projection`    | `tests/test_jofet_drc.py:63-101`, `tests/test_jofet.py:369-382`, `.github/palace_smoke.py:154`, `notebooks/src/palace_batched_qubit_optimization.py:336`                                                                                                                                                                                  | Kernel `Region` checks and `Region.Euclidian`/`Projection`/`Square` exist; upstream audit marks each partial for some metric, shielding, or negative-marker cases (`specs/gdsf-kernel-klayout-audit.md:85-86,106,113,141,145,172,183,214`); all check methods return `EdgePairs`; no Edges-level checks                                                                                                                                                                                             | partial                                 | Direct kernel calls remain in `tests/test_jofet_drc.py:373,381,407,417-419`, `tests/test_jofet.py:411,425`, `tests/test_jofet.py:369`; marker conversion is manual `_edge_pairs_region`; `Edges.enclosed_check` replaced by `_enclosed_markers`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `Region` layout inheritance, `Component.shapes(layer).insert(Region/DBox/DPath)`, `kdb_cell`, `layout.layer`, `LayerInfo`, `Technology` | `main:qpdk/cells/drum.py:192-194`, `main:qpdk/cells/hyperbolic.py:183`, `main:qpdk/cells/junction_array.py:387`, `main:qpdk/cells/transmon.py:560`, `main:qpdk/utils.py:171,405-415`, `main:qpdk/simulation/fem.py:282`, `main:tests/test_klayout_tech.py:12`                                                                             | Public `Component.add_polygon`, `add_rectangle`, `add_path`, `remove_layers`, `get_polygons`, `layers`, `layer_pairs`, `component.kcl.layer`; no `Layout`/`Cell`/`Shape` insertion API; `Component.add_polygon(Region/Polygon/Bbox)` raises `ValueError`/`TypeError` because it expects point arrays in um; `test_klayout_tech` parses the `.lyt` XML without KLayout                                                                                                                               | partial                                 | `Component.add_polygon` loops from `region.each()`: `_add_region` `tests/test_3d.py:37`, `_add_polygons` `qpdk/simulation/fem.py:88` and `qpdk/cells/drum.py:132`, `add_region_polygons` `qpdk/models/datasets/recipes/_experiment.py:344`; `add_rectangle` for `DBox`: `tests/test_fem_dbu.py:38`, `tests/test_flipmon.py:54`; XML parse `tests/test_klayout_tech.py:11`; `Shape.is_path()` becomes `Component.paths(layer)` (`tests/test_gatemon.py:140`)                                                                                                                                                                                                                                                                      |
| `Region.fill`, `Component.fill(fill_regions=[(Region, 0)], row_step=gf.kf.kdb.DVector)`                                                 | `main:qpdk/utils.py:161-178`                                                                                                                                                                                                                                                                                                              | Public `Component.fill` supports `fill_layers`/`exclude_layers`; `fill_regions` and `exclude_regions` are refused when non-empty; row/column steps accept float tuples; no need for `DVector`                                                                                                                                                                                                                                                                                                       | partial                                 | `fill_magnetic_vortices` draws a temporary region layer `(1001, 0)`, calls `fill_layers`, then `remove_layers` (`qpdk/utils.py:327-339`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `LogicalLayer.sized(...)`, `DerivedLayer.get_shapes(component)`, `LayerStack.get_component_with_derived_layers(component)`              | `main:qpdk/tech.py:461`, `main:tests/test_jofet.py:368-370`, `main:tests/test_3d.py:47`                                                                                                                                                                                                                                                   | gdsfactory `LogicalLayer` and `DerivedLayer` exist, and `get_shapes` returns a `Component`, but `LogicalLayer.get_shapes` ignores `sizings_xoffsets`/`sizings_yoffsets`/`sizings_modes`; `DerivedLayer.sized` returns self unchanged; `LayerStack.get_component_with_derived_layers` does not exist                                                                                                                                                                                                 | partial                                 | `get_level_geometry`, `_evaluate_layer`, `_sizing_offsets` `qpdk/tech.py:215-292` evaluate logical sizing with `Component.offset` and derived booleans with `gf.boolean`; `_derived_component` `tests/test_3d.py:75`; `get_level_geometry` used in `tests/test_jofet.py:409,420`                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `Component.ibbox()`, `Instance.dbbox()`, `Component.center` setter                                                                      | `main:tests/test_3d.py:205`, `main:tests/test_vortex.py:272`, `main:tests/test_hyperbolic_cells.py:218`, `main:tests/test_cells_edge_cases.py:320`, `main:qpdk/cells/waveguides.py:313`                                                                                                                                                   | Public `Component.bbox`/`dbbox` return `Bounds`; `Instance.bbox` returns `Bounds`; no `ibbox`; no `Instance.dbbox`; `Component.center` is not writable; public `Instance.dtrans` exists for placement but no full transform setter                                                                                                                                                                                                                                                                  | partial                                 | `_ibox` `tests/test_3d.py:63`; `inst.to_component()` in `tests/test_hyperbolic_cells.py:268`; `inst.bbox`; manual `dmove`/`rotate`; `Component` placement rebuilt manually                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

### Edges, EdgePairs, and DRC markers

| KLayout API                                                                    | QPDK main use                                                                                  | gdsfactory replacement                                                                                                                            | Status  | Current QPDK workaround                                                                                                                                                                                                                     |
| ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Region.edges(mode)`                                                           | `qpdk/cells/hyperbolic.py:240`, `tests/test_jofet_drc.py:67,89,91-92`, `tests/test_pdk.py:249` | Kernel `Region.edges(mode=None)` returns `Edges`; `Edges` exposes `bbox`, `count`, `each`, `edges`, `is_empty`, `length`, `moved`, `to_s`         | present | Direct use in `tests/test_jofet_drc.py:378,411`                                                                                                                                                                                             |
| `Edges & Edges`, `Edges - Edges`, `Edges.interacting(Region)`                  | `tests/test_jofet_drc.py:67,89,92`, `tests/test_pdk.py:260`                                    | No boolean operators or `interacting` on kernel `Edges`                                                                                           | missing | `_edges_intersection` `tests/test_jofet_drc.py:135`, `_edges_difference` `tests/test_jofet_drc.py:148` (collinear horizontal/vertical only), `_overlap` `tests/test_jofet_drc.py:118`; `_point_to_segment_distance` `tests/test_pdk.py:278` |
| `Edges.inside_part(Region)`, `Edges.outside_part(Region)`                      | `qpdk/cells/hyperbolic.py:240,485`, `tests/test_jofet_drc.py:92`                               | Missing on kernel `Edges`                                                                                                                         | missing | `_reach` `qpdk/cells/hyperbolic.py:585` manual ray-polygon clipping; `_split_edge` `tests/test_jofet_drc.py:229`; `_edge_inside_parts` `tests/test_jofet_drc.py:270`                                                                        |
| `Edges.extended(ext_b, ext_e, ext_o, ext_i, join)` returning `Region`          | `tests/test_jofet_drc.py:92-94`                                                                | Missing on kernel `Edges`                                                                                                                         | missing | `_edge_strips` `tests/test_jofet_drc.py:286` builds rectangles with margin 1 around rectilinear edges                                                                                                                                       |
| `Edges.enclosed_check(Edges, d)`                                               | `tests/test_jofet_drc.py:91`                                                                   | Kernel has only `Region.enclosed_check(Region, d, ...)` and `Region.enclosing_check`; none on `Edges`                                             | missing | `_enclosed_markers` `tests/test_jofet_drc.py:315` scans parallel horizontal/vertical boundary edges within distance and calls `_pair_polygon`                                                                                               |
| `EdgePairs.polygons(extension)`                                                | `tests/test_jofet_drc.py:65,88,91,96,98,101` (`.polygons(0)` and `.polygons(1)`)               | Kernel `EdgePairs` has `bbox`, `count`, `each`, `first_edges`, `is_empty`, `moved`, `second_edges`, `to_s`; no `polygons`                         | missing | `_edge_pairs_region` `tests/test_jofet_drc.py:108` and `_pair_polygon` `tests/test_jofet_drc.py:70` build a convex quad from each pair's two edges                                                                                          |
| `EdgePairs.insert(pair)` and `EdgePairs()` accumulator                         | `tests/test_jofet_drc.py:69-75`                                                                | `kernel.EdgePairs(Sequence[EdgePair])` constructor exists; no `insert`/`append`                                                                   | partial | Collect `spacing_pairs` in a Python list and construct `kernel.EdgePairs(spacing_pairs)` at `tests/test_jofet_drc.py:380-422`                                                                                                               |
| `Edge.p1/.p2/.length()` and `Point.distance`                                   | `qpdk/cells/hyperbolic.py:240-242`, `tests/test_pdk.py:263`                                    | Kernel `Edge` has `p1`, `p2`, `x1`, `x2`, `y1`, `y2`, `length`, `bbox`, `moved`, `swapped`, `is_degenerate`; points are tuples with no `distance` | partial | `_reach` computes ray distances manually; `_point_to_segment_distance` `tests/test_pdk.py:278`                                                                                                                                              |
| `Region.edges()` plus `Edges` `inside_part`/`outside_part` on arbitrary angles | General KLayout edge ops                                                                       | Kernel edge operations absent                                                                                                                     | missing | Current helpers `_edges_intersection`, `_edges_difference`, `_split_edge`, `_edge_strips`, `_enclosed_markers` handle only rectilinear edges; rotated edge calls fall back to no overlap or whole edge                                      |

### Polygons, boxes, points, paths, and transforms

| KLayout API                                                                                                                         | QPDK main use                                                                                                                                                                                                                                                                                                                            | gdsfactory replacement                                                                                                                                                                                                                                                                                                                                                                                             | Status                                  | Current QPDK workaround                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Polygon.each_point_hull()`, `each_point_hole()`                                                                                    | `main:qpdk/cells/junction_array.py:297`, `main:qpdk/models/datasets/recipes/_experiment.py:343`, `main:qpdk/simulation/matlab.py:26`, `main:notebooks/src/elmer_capacitance_interdigital.py:275`                                                                                                                                         | Kernel `Polygon.outer.points()` and `Polygon.holes[i].points()` exist; no `each_point_hull`/`each_point_hole`                                                                                                                                                                                                                                                                                                      | present equivalent, missing convenience | `polygon.outer.points()` and `hole.points()` in `add_region_polygons` `qpdk/models/datasets/recipes/_experiment.py:344`; iterate float tuples from `polygons()`/`get_polygons()`                                                                                                                                                                                                                                                                                                                                          |
| `Polygon.to_dtype(dbu)`, `DPolygon.to_itype(dbu)`                                                                                   | 14 `to_dtype`, 28 `to_itype`: `main:qpdk/cells/capacitor.py:472-474`, `main:qpdk/cells/junction_array.py:101,392`, `main:qpdk/models/datasets/recipes/_experiment.py:340`, `main:qpdk/simulation/matlab.py:21-26`                                                                                                                        | Kernel coordinates are always integer DBU; no `DPolygon`/double polygon in kernel; compat `gdsfactory.kdb.DPolygon` is a `list[DPoint]` with no conversion methods                                                                                                                                                                                                                                                 | missing                                 | Manual `round(x / dbu)` and `x * dbu` in every `_region`/`_box_region`; `_to_dbu` `qpdk/simulation/fem.py:224`; `_polygon` `tests/comsol/test_comsol_layout.py:53`                                                                                                                                                                                                                                                                                                                                                        |
| `Polygon.is_convex()`                                                                                                               | `main:qpdk/cells/hyperbolic.py:477`                                                                                                                                                                                                                                                                                                      | No kernel `Polygon` or `Region` convexity predicate (Rust has a private `is_convex` inside `region/advanced.rs`)                                                                                                                                                                                                                                                                                                   | missing                                 | `_is_convex_polygon` `qpdk/cells/hyperbolic.py:106`, `_point_in_convex_polygon` `qpdk/cells/hyperbolic.py:117`                                                                                                                                                                                                                                                                                                                                                                                                            |
| `Polygon.bbox()`, `Polygon.holes()`                                                                                                 | `main:tests/models/test_meander_fullwave_recipe.py:29`, `main:tests/test_jofet.py:78`, `main:qpdk/models/datasets/recipes/jofet.py:133`                                                                                                                                                                                                  | Kernel `Polygon.bounding_box()` exists but `bbox()` alias does not; kernel `Polygon.holes` is a list property, not a `holes()` count method                                                                                                                                                                                                                                                                        | partial spelling difference             | Calls changed to `bounding_box()` and `len(frame.holes) == 1` in `tests/models/test_meander_fullwave_recipe.py:34`                                                                                                                                                                                                                                                                                                                                                                                                        |
| `Point`, `DPoint`, `Vector`, `DVector`, `Box`, `DBox`, `DPolygon`, `DPath`, `DEdge`, `DCplxTrans`                                   | `main:qpdk/cells/hyperbolic.py:158-159,239,476-485`, `main:qpdk/cells/drum.py:46-47,52,181`, `main:qpdk/cells/junction_array.py:54-89,327-338`, `main:qpdk/cells/transmon.py:56`, `main:qpdk/cells/waveguides.py:308`, `main:qpdk/cells/unimon.py:221`, `main:tests/test_junction_array.py:40` (`DBox.moved`)                            | Kernel has integer `Polygon`, `Contour`, `Edge`, `Trans` (quarter-turn), `ICplxTrans` (arbitrary angle/mag), `IMatrix2d/3d`; no `DBox`, `DPoint`, `DPolygon`, `DPath`, `DEdge`, `DVector`, `DCplxTrans`, `Vector`; `gdsfactory.kdb` compat exposes `Box`, `DBox`, `Point`, `DPoint`, `Polygon`, `DPolygon`, `Trans`, `DTrans` as plain tuples/lists with no geometry methods and no 2-arg `DBox(w, h)` constructor | missing by design; compat partial       | Manual math/NumPy affine helpers throughout: `qpdk/utils.py:39`, `qpdk/cells/transmon.py:80`, `qpdk/cells/parametric_amplifier.py:50`, `qpdk/cells/junction_array.py:32`; public `Instance.rotate`/`dmove`/`mirror`, `Component.add_path`/`add_rectangle`/`add_polygon`; detailed substitutions below                                                                                                                                                                                                                     |
| `Component.bbox()` / `Instance.dbbox()` as KLayout `DBox` with `.enlarged`, `.center`, `.contains`, `.p1`, `.overlaps`, `.to_itype` | `main`: 25 `.enlarged(` calls, 35 bbox chained calls; `main:qpdk/cells/capacitor.py:469`, `main:tests/test_3d.py:205`, `main:qpdk/simulation/matlab.py:23`, `main:tests/test_hyperbolic_cells.py:218`, `main:tests/test_junction_array.py:112`                                                                                           | Public `Bounds` has only `left`, `bottom`, `right`, `top`, `width()`, `height()`, `empty()`, tuple/index/eq; no `enlarged`, `center`, `contains`, `overlaps`, `moved`, `p1`/`p2`, `to_itype`/`to_dtype`                                                                                                                                                                                                            | missing                                 | Manual bounds math listed in the Region table above; `_expanded_bounds` `notebooks/src/elmer_capacitance_interdigital.py:206`, `_add_enlarged_rectangle` `tests/test_simulation.py:109`, `_ibox` `tests/test_3d.py:63`, `_bboxes_overlap` `tests/test_hyperbolic_cells.py:62`, `_x_center` `qpdk/models/datasets/recipes/jofet.py:111`                                                                                                                                                                                    |
| `DCplxTrans` placement on instances, ports, and components                                                                          | `main:qpdk/cells/transmon.py:49-56`, `main:qpdk/cells/fluxonium.py:139-143,482`, `main:qpdk/cells/derived/transmon_with_resonator_and_probeline.py:172-186`, `main:qpdk/cells/waveguides.py:308,593`, `main:qpdk/cells/unimon.py:221`, `main:qpdk/cells/parametric_amplifier.py:99,282-284`, `main:tests/test_cells_coverage.py:107-164` | `Instance` supports `rotate`, `mirror`, `dmove`, `dtrans`, and placement via `add_ref(x, y, angle, reflection, mag)`; no `Instance.dcplx_trans`, no `Instance.transform`, no `Component.transform`, no `Port.dcplx_trans`; `gdsfactory.kdb` `DTrans` is quarter-turn only and separate from public `gdsfactory.Trans`                                                                                              | partial                                 | `_parse_transform`/`_transform_point`/`_add_transformed_*`/`transform_component` `qpdk/utils.py:39-190`; duplicate in `qpdk/cells/waveguides.py:762-970`; `_apply_affine`/`_compose_affine`/`_transformed_width` `qpdk/cells/transmon.py:80-125`; `_patch_boxes` `qpdk/cells/parametric_amplifier.py:50`; `_rotate_polygon`/`_row_transform` `qpdk/cells/junction_array.py:32,41`; `_rotate_xy` `qpdk/cells/junction.py:16`; `_rotated_box` `qpdk/cells/drum.py:53`; `_rotate_45` `qpdk/cells/parametric_amplifier.py:72` |
| `kfactory.serialization` / `kfactory.schematic`                                                                                     | non-geometry KLayout integration, out of scope                                                                                                                                                                                                                                                                                           | gdsfactory rewrote schematic and serialization                                                                                                                                                                                                                                                                                                                                                                     | not assessed                            | not covered here                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

### Detailed gap notes and concrete examples

#### Bounding boxes and enlargement

`Bbox.enlarged()` is absent wherever a caller looks for it:

- kernel `Bbox`, returned by `Region.bbox()`, `Polygon.bounding_box()`, `Contour.bounding_box()`, `Edge.bbox()`,
  `Edges.bbox()`, `EdgePairs.bbox()`, has no `enlarged`, `center`, `moved`, `to_dtype`, or `to_itype`.
- public `gdsfactory.Bounds`, returned by `Component.bbox`, `Component.dbbox()`, and `Instance.bbox`, has no `enlarged`,
  `center`, `contains`, `overlaps`, `moved`, `p1`, or `p2`.
- compat `gdsfactory.kdb.Box` and `DBox` have no methods at all; they are tuple subclasses with only `count` and
  `index`.

Concrete pre-migration uses:

```python
# main: qpdk/cells/capacitor.py:469
inner = gf.kdb.Region(electrodes.bbox().enlarged(round(10.0 / dbu)))
outer = gf.kdb.Region(inner.bbox().enlarged(round(45.0 / dbu)))

# main: qpdk/cells/junction_array.py:410
bbox = c.dbbox().enlarged(ground_plane_distance, ground_plane_distance)

# main: qpdk/models/datasets/recipes/jofet.py:152
return gf.kdb.Region(box.bbox().enlarged(round(PLATE_MARGIN / dbu)))

# main: qpdk/simulation/matlab.py:23
if hull.bbox().enlarged(1e-3, 1e-3).contains(gf.kdb.DPoint(*port.center)):

# main: tests/test_3d.py:205
component.shapes(gf.get_layer(LAYER.SIM_AREA)).insert(component.ibbox().enlarged(50_000))
```

Current replacements spell out the corners by hand:

- `qpdk/cells/capacitor.py:317-324` computes `(xmin - 10.0, ymin - 10.0, xmax + 10.0, ymax + 10.0)` from
  `_polygon_bounds` and builds `_rectangle` components.
- `qpdk/cells/junction_array.py:572-582` uses `c.dbbox_bounds(None)` and adds a four-point polygon.
- `qpdk/models/datasets/recipes/jofet.py:156-168` sums region bboxes and expands by `round(PLATE_MARGIN / dbu)`.
- `qpdk/simulation/matlab.py:21-30` manually tests `x0 - 1e-3 <= px <= x1 + 1e-3` instead of `Bbox.contains`.
- `notebooks/src/elmer_capacitance_interdigital.py:206-213` defines `_expanded_bounds` for a float `Bounds`.
- `tests/test_simulation.py:109-114` defines `_add_enlarged_rectangle`; used 5 times.
- `.github/palace_smoke.py:169-176`, `notebooks/src/palace_driven_resonator.py:271-278`,
  `notebooks/src/palace_eigenmode_qubit_resonator.py:299-305`, `notebooks/src/palace_tsv_transition.py:258-264`,
  `qpdk/samples/simulate_resonator.py:86-95`, and `tests/test_3d.py:307-313` all replace `c.bbox().enlarged(...)` with
  manual `add_rectangle` or polygon calls.

Related small gaps: `Component.ibbox()` is gone (`tests/test_3d.py:63`, `tests/test_vortex.py:52`,
`main:tests/test_3d.py:205`); `Instance.dbbox()` is gone (`main:tests/test_hyperbolic_cells.py:218`,
`main:tests/test_vortex.py:272`); `Component.bbox()`/`dbbox()` now return `Bounds` instead of a `DBox`, so
`.to_itype(dbu)` calls in `main:qpdk/utils.py:325,401` and `main:tests/test_hyperbolic_cells.py:102-103` became manual
`to_dbu` arithmetic.

#### Component to Region bridge and hole round trips

Pre-migration code relied on KLayout layout iteration through `Component.get_region(layer)` and
`component.begin_shapes_rec(component.kcl.layout.layer(*layer))`, then used `Region` methods on the result. Examples:
`main:qpdk/cells/capacitor.py:468`, `main:qpdk/cells/_coupling.py:37-39`, `main:qpdk/simulation/fem.py:101-107`,
`main:qpdk/simulation/palace_run.py:84`, `main:qpdk/models/datasets/recipes/_experiment.py:339`,
`main:tests/test_jofet.py:33`, `main:tests/test_3d.py:47`, `main:tests/gfp/test_sample_layout_parity.py:106-120`. Kernel
`RecursiveShapeIterator` is flat only and has no layout/cell hierarchy; `Region.begin_shapes_rec()` iterates a Region's
own polygons.

gdsfactory exposes polygons, not Regions:

- `Component.get_polygons(merge=..., by="tuple", layers=[...])` reads through placements and returns um coordinate
  lists.
- `Component.polygons(layer)` reads only the component's own polygons and paths.
- `Component.polygon_contours(layer)` returns `PolygonContours(exterior, holes)` with closed contours; this is the
  cleanest hole-aware public reader, and QPDK uses it only in one test (`tests/test_simulation.py:234`).
- `Component.add_polygon(points, layer, holes=...)` accepts a point array in um and optional holes. Passing a kernel
  `Region`, `Polygon`, or `Bbox` fails (`ValueError: setting an array element with a sequence` or
  `TypeError: argument 'points'`).

Because `get_polygons(merge=True)` represents a polygon with a hole as one keyhole ring with a zero-width bridge, QPDK's
region builders pass the keyhole entries as `kernel.Contour` to `Region.from_walks(contours, FillRule.NonZero)` to
recover the hole. This works, but is undocumented and repeated:

- `component_region` `qpdk/models/datasets/recipes/_experiment.py:322-341`
- `_metal_region` `qpdk/simulation/comsol.py:193-210`
- `_walks_region` `qpdk/simulation/fem.py:73-85`
- 20+ local `_region`/`_layer_region` helpers in `qpdk/cells/gatemon.py:76`, `qpdk/cells/jofet.py:75`,
  `tests/test_3d.py:49`, `tests/test_jofet.py:51`, `tests/test_gatemon.py:23`, `tests/test_jofet_drc.py:52`,
  `tests/test_simulation.py:81`, `tests/test_vortex.py:28`, `tests/test_junction_array.py:31`,
  `tests/test_coupling_markers.py:19`, `notebooks/src/palace_*.py`, `.github/palace_smoke.py:65` and others.

The reverse direction has the same duplication: `add_region_polygons`
(`qpdk/models/datasets/recipes/_experiment.py:344`), `_add_region` (`tests/test_3d.py:37`), `_add_polygons`
(`qpdk/simulation/fem.py:88`, `qpdk/cells/drum.py:132`, `qpdk/utils.py:354`) iterate `region.each()`, multiply
`outer.points()` and `hole.points()` by `dbu`, and call `component.add_polygon(..., holes=...)`.

A public `Component.get_region(layer, merge=...)` and `Component.add_region(region, layer)` pair would remove most of
this code and restore the pre-migration call sites. Hole preservation is the main required behaviour; using
`polygon_contours` avoids keyhole walks at the boundary. Because core cells now avoid importing the private kernel,
`qpdk/cells/junction_array.py` also reimplements region queries on work-layer components: `_boundaries_touch` (:208)
replaces `left.merged().interacting(right)` and `_perimeter` (:287) replaces `Region.perimeter()`.

#### Edge and EdgePairs operations for DRC

main `tests/test_jofet_drc.py` is 306 lines and directly uses the KLayout edge algebra surface:

```python
# main: tests/test_jofet_drc.py
gap = contact.isolated_check(_dbu(CHANNEL_MAX) + 1, False, kdb.Metrics.Projection).polygons(0)
channel_edges = contact.edges() & channel.edges()
spacing = kdb.EdgePairs()
for pair in contact.space_check(_dbu(GRC_S_1)).each():
    first = kdb.Edges(pair.first) & channel_edges
    second = kdb.Edges(pair.second) & channel_edges
    ...
    spacing.insert(pair)
...
gate_overlap += (driven & adjacent).width_check(_dbu(TG_O_1)).polygons(1)
sides = active_channel.edges() - contact.edges()
gate_enclosure += sides.enclosed_check(driven.edges(), _dbu(TG_E_1)).polygons(1)
gate_enclosure += (sides - sides.inside_part(driven)).extended(0, 0, 1, 1, False)
...
"GR.O.1": (graphene & contact).width_check(_dbu(GR_O_1)).polygons(1) + no_graphene,
"GR.E.1": contact.enclosing_check(graphene, _dbu(GR_E_1)).polygons(1) + (channel - gap),
```

The current test file is 640 lines. New helpers in `tests/test_jofet_drc.py` reimplement the missing pieces:

- `_pair_polygon` at 70 and `_edge_pairs_region` at 108 replace `EdgePairs.polygons(0/1)`.
- `_overlap` at 118, `_edges_intersection` at 135, and `_edges_difference` at 148 replace `Edges &` and `Edges -`.
- `_point_in_ring` at 192 and `_point_location` at 213 implement ray casting because `Region.contains` and
  `Polygon.point_in_polygon` accept only integer DBU tuples, while edge midpoints can be half-integer.
- `_split_edge` at 229 and `_edge_inside_parts` at 270 replace `Edges.inside_part(Region)`.
- `_edge_strips` at 286 replaces `Edges.extended(0, 0, 1, 1, False)`.
- `_enclosed_markers` at 315 replaces `Edges.enclosed_check(Edges, d)` combined with `EdgePairs.polygons(1)`.
- `spacing_pairs` / `kernel.EdgePairs(spacing_pairs)` at 380-422 replace `EdgePairs()` plus `EdgePairs.insert(pair)`.

Other edge users:

- `qpdk/cells/hyperbolic.py:585` (`_reach`) replaces `DEdge(...).to_itype(_GRID)` plus
  `Edges([ray]).inside_part(region).each()` with manual convex-polygon ray clipping; `qpdk/cells/hyperbolic.py:117`
  (`_point_in_convex_polygon`) replaces `Edges([ray]).outside_part(Region)`.
- `tests/test_pdk.py:278-337` replaces `optical_edges.interacting(port_marker_region)` and `port_edge.length()` with
  `_point_to_segment_distance` over polygon vertices.
- `tests/test_cells_edge_cases.py:362-380` replaces `Region.sized(mid)` in `_min_spacing` with
  `Component.offset`/`gf.boolean`.

These QPDK helpers cover rectilinear geometry only. `_overlap`, `_edges_intersection`, `_edges_difference`,
`_split_edge`, `_edge_strips`, and `_enclosed_markers` special-case horizontal and vertical edges; a rotated edge
returns unchanged from `_edges_difference`, has no collinear overlap, and gets no enclosure marker. Kernel Rust already
has exact `Edge::segments_relation` and edge clipping primitives in `crates/gdsf-kernel/src/region/edges.rs`, so
promoting these operations would be faster and general.

#### Raw-operand Boolean semantics and rounding parity

Two QPDK workarounds exist because gdsfactory boolean operations resolve or merge their operands before overlay, while
the KLayout Region code emitted slightly different mask boundaries by keeping cuts from raw polygon inputs:

- `qpdk/cells/drum.py:101` (`_subtract_pieces`): the docstring says KLayout adds overlapping Region pieces without
  merging before subtracting metal, so metal boundaries keep cuts from every piece edge; gdsfactory merges overlapping
  Boolean operands, so the workaround subtracts each piece separately and recombines
  `_union(_subtract(result, piece), _subtract(piece, metal))`.
- `qpdk/cells/hyperbolic.py:251` (`_unmerged_etch_polygons`): the docstring says a planar Boolean merges the operands
  first and drops grid-rounded crossings between the metal boundary and each clearance polygon even when those edges are
  interior to the clearance union, shifting the mask by a few square nanometres. Helpers `_segment_intersection`
  (`qpdk/cells/hyperbolic.py:234`), `_snap_points` (`:89`), and `_to_grid_points` (`:94`) recompute edge intersections
  and reinsert them into etch polygons after `gf.boolean`.

Kernel evidence: `crates/gdsf-kernel/src/region.rs:456-462` implements `Region::boolean` with
`boolean::overlay_normalized(self.components(), other.components(), ...)`; `components()` returns `merged_components()`
regardless of `merged_semantics`. `Region.join` / `+` can keep raw polygons when `merged_semantics(false)`, but there is
no raw-operand Boolean path. The public `gf.boolean` helper similarly resolves each component layer first. This is a
semantic gap rather than a missing method; a raw-operand overlay option would let QPDK drop both workarounds and keep
exact mask parity.

#### Double precision geometry, paths, and transforms

KLayout double-precision types (`DBox`, `DPoint`, `DPolygon`, `DPath`, `DEdge`, `DCplxTrans`, `DVector`) are absent from
the kernel and only partly present in `gdsfactory.kdb` as method-less tuples/lists (`Box`, `DBox`, `Point`, `DPoint`,
`Polygon`, `DPolygon`, `Trans`, `DTrans`). Engine types in `gdsfactory.kdb` raise `MigrationError` by design. Concrete
effects in QPDK:

- `DPolygon.ellipse`: NumPy circles in `qpdk/cells/drum.py:28`, `qpdk/cells/hyperbolic.py:186`,
  `tests/test_hyperbolic_cells.py:69`, `tests/test_simulation.py:159`, `notebooks/src/palace_flipmon_flip_chip.py:178`.
- `DPath.polygon().to_itype`: `qpdk/cells/hyperbolic.py:193` (`_strip_polygon`) and public `Component.add_path` in
  `qpdk/cells/gatemon.py:294`.
- `DCplxTrans` placement: `qpdk/utils.py:39-190` implements `_parse_transform`, `_transform_point`,
  `_transform_orientation`, `_add_transformed_polygons`, `_add_transformed_instances`, `_add_transformed_ports`, and
  `transform_component`; duplicated in `qpdk/cells/waveguides.py:762-970`. `qpdk/cells/transmon.py:33-125` implements
  `_rotate_xy`, `_apply_affine`, `_compose_affine`, `_transformed_width`; `qpdk/cells/parametric_amplifier.py:50`
  implements `_patch_boxes`; `qpdk/cells/junction_array.py:32-54` implements `_rotate_polygon`/`_row_transform`;
  `qpdk/cells/drum.py:53` implements `_rotated_box`; `qpdk/cells/junction.py:16` and `qpdk/cells/transmon.py:33` define
  `_rotate_xy`.
- `DPoint(...).to_itype(dbu)` and `Box.to_dtype(dbu)`: manual rounding in `_to_dbu` `qpdk/simulation/fem.py:224`,
  `_region` helpers, `tests/test_jofet_drc.py:40` (`_dbu`), and recipe `_box` helpers
  (`qpdk/models/datasets/recipes/drum.py:163`).
- `gdsfactory.kdb.DBox(2 * radius, 2 * radius)` two-argument width/height constructor is not accepted by compat `DBox`
  (only four coordinates); main `qpdk/cells/hyperbolic.py:158` used it.
- Public transforms: `Instance` has no `dcplx_trans`, `Component` has no `transform`, `Instance` has no `transform`, and
  `Component.center` is read-only after migration; `main:qpdk/cells/waveguides.py:313` assigned `c.center = (0, 0)`.
  QPDK moved to `add_ref_off_grid`, `dmove`, `rotate`, and manual affine tuples.

#### Public gdsfactory and technology helper gaps

- `LogicalLayer.get_shapes` ignores stored `sizings_xoffsets`/`sizings_yoffsets`/`sizings_modes`, and
  `DerivedLayer.sized` returns `self`, so the KLayout `LogicalLayer(...).sized(...)` chain cannot evaluate.
  `LayerStack.get_component_with_derived_layers` is gone. QPDK reimplements evaluation in `qpdk/tech.py:215-292`
  (`_sizing_offsets`, `_evaluate_layer`, `get_level_geometry`) and `tests/test_3d.py:75` (`_derived_component`). It
  supports only isotropic mode 2 sizing and four Boolean operations, which is all QPDK's stacks use.
- `Component.fill(fill_regions=...)` and `exclude_regions` are refused when non-empty; QPDK `fill_magnetic_vortices`
  creates a temporary layer at `qpdk/utils.py:327-339`.
- `Component.get_region`, `Component.ibbox`, `Instance.dbbox`, `Component.perimeter`, `Component.transform`,
  `Instance.dcplx_trans`, `Instance.transform`, `Component.center` setter, and
  `Bounds.enlarged`/`center`/`contains`/`overlaps`/`p1`/`p2` are absent from the public API. Because the kernel is
  private (`gdsfactory._gdsf.kernel`), QPDK production code in `qpdk/simulation/fem.py`, `qpdk/simulation/comsol.py`,
  and all dataset recipes imports `_gdsf.kernel` directly; 27 files do so in the current tree.
- `Component.add_polygon` no longer accepts a KLayout Region, kernel Polygon, or kernel Bbox (main used
  `c.add_polygon(metal, layer=...)` and similar in `qpdk/cells/drum.py:192-194`, `qpdk/cells/hyperbolic.py:183`,
  `qpdk/cells/junction_array.py:387`, `qpdk/cells/transmon.py:560`).

## Missing kernel or binding holes versus public API or simple-helper gaps

### Genuinely missing Rust kernel or Python binding functionality

- `Bbox` methods: `enlarged`, `center`, `moved`, `to_itype`/`to_dtype`, four-coordinate or box-like constructor.
- `Polygon` methods: `each_point_hull`, `each_point_hole`, `bbox()` alias, `is_convex`, ellipse/circle construction;
  `Polygon.holes()` count vs `holes` property.
- `Edges` surface: `inside_part`, `outside_part`, `inside_outside_part`, `extended`, Boolean operators against
  Edges/Region, `interacting`/selection against Region, `enclosed_check` and other Edges checks, point/edge distance
  helpers.
- `EdgePairs` surface: `polygons(e)` conversion to Region, `insert`/`append`/`+=`.
- `Region` raw-operand Boolean mode (currently `Region::boolean` always resolves both operands through merged
  components).
- `Region.sized` precision on sharp or self-intersecting polygons and small-radius corner modes (marked partial in the
  kernel audit).
- DRC check completeness for some metric, shielding, and negative-marker combinations (marked partial in the kernel
  audit).
- Point location only accepts integer DBU tuples; float midpoint queries require a manual ray caster.
- `Region(...)` constructor accepts only a sequence of `Polygon`; unlike `Region.insert`, it rejects a `Bbox`, a single
  `Polygon`, a `Contour`, or a point list.
- Private kernel namespace: no public `gdsfactory` re-export for `Region`, `Bbox`, `EdgePairs`, or DRC helpers.

### Public API or simple-helper gaps

- `Component.get_region(layer, *, merge=False) -> kernel.Region` and `Component.add_region(region, layer)` (or
  `Region.to_component`); can be implemented over `polygon_contours`/`get_polygons` and `add_polygon(holes=...)`, but
  belongs in the public API and removes 27 duplicated helpers.
- `Bounds.enlarged(dx, dy=None) -> Bounds`, `center()`, `contains(point)`, `overlaps(other)`, `moved(dx, dy)`,
  `p1`/`p2`, and `Component.ibbox() -> kernel.Bbox`; `Bounds` is implemented in Rust `src/views.rs`, so this is small
  binding work.
- `gdsfactory.kdb.Box`/`DBox` value methods (`left`, `bottom`, `right`, `top`, `width()`, `height()`, `enlarged`,
  `center`, `contains`, `moved`, `to_itype`, `to_dtype`), `Point`/`DPoint.to_itype`/`to_dtype`, and
  `DPolygon.ellipse`/`to_itype`/`to_dtype`; pure Python in `gdsfactory/kdb.py`.
- `Component.transform` and `Instance.transform` accepting an affine tuple `(mag, angle_deg, mirror_x, dx, dy)` or
  kernel `ICplxTrans`; `Instance.dcplx_trans`/`Port.dcplx_trans` compatibility; `Component.center` setter;
  `Instance.dbbox`/`ibbox`; these could wrap the existing affine logic.
- `Component.perimeter(layer=None) -> float` (or expose kernel `Region.perimeter` through the component-region bridge).
- `LogicalLayer.get_shapes` applying stored sizings, `DerivedLayer.sized` not silently returning an unsized layer, and
  `LayerStack.get_component_with_derived_layers` or a public `get_level_geometry`.
- `Component.fill` accepting kernel Regions or layer-region pairs in `fill_regions`/`exclude_regions` instead of
  requiring a temporary layer.
- `Component.add_polygon` accepting kernel `Region`/`Polygon`/`Bbox` with explicit DBU or grid conversion, or a
  dedicated `add_region` API to avoid unit ambiguity.
- Public exposure of the region/DRC API; QPDK currently depends on private `gdsfactory._gdsf.kernel`.
- `Region.sized` exactness and DRC option parity can be improved in the kernel; QPDK's `_inset_convex_polygon`,
  `Component.offset`, and `_min_spacing` workarounds are simple fallbacks until then.

## Suggested upstream API additions

### Kernel and binding

```python
# Bbox / bounds methods, integer DBU coordinates
Bbox.enlarged(dx: int, dy: int | None = None) -> Bbox
Bbox.moved(dx: int, dy: int) -> Bbox
Bbox.center() -> tuple[float, float]  # or center2() -> tuple[int, int]
Bbox.to_um(dbu: float) -> tuple[tuple[float, float], tuple[float, float]]
Bbox.from_box(x0: int, y0: int, x1: int, y1: int) -> Bbox

# Region construction and conversion
Region(...)  # accept Polygon, Bbox, Contour, Region, Sequence[Polygon], point/polygon lists
Region.from_box(x0: int, y0: int, x1: int, y1: int) -> Region
Region.from_walks(walks: Sequence[Contour | Sequence[tuple[int, int]]], fill_rule: FillRule | None = None) -> Region
Region.point_in_region(x: float, y: float) -> PointLocation  # or document integer scaling
Polygon.from_box(x0: int, y0: int, x1: int, y1: int) -> Polygon
Polygon.each_point_hull() -> list[tuple[int, int]]
Polygon.each_point_hole() -> list[list[tuple[int, int]]]
Polygon.bbox() -> Bbox
Polygon.is_convex() -> bool
Polygon.ellipse(center: tuple[int, int], rx: int, ry: int, npoints: int = 64) -> Polygon
# Also expose float helpers: Polygon.points_um(dbu) -> list[tuple[float, float]]

# Raw-operand Boolean semantics matching KLayout raw Region inputs
Region.boolean(other: Region, rule: BooleanRule | None = None, *, raw_operands: bool = False) -> Region
Region.overlay_raw(polygons_a: Sequence[Polygon], polygons_b: Sequence[Polygon], rule: BooleanRule, fill_rule: FillRule = FillRule.NonZero) -> Region

# Edges and EdgePairs
Edges.inside_part(region: Region) -> Edges
Edges.outside_part(region: Region) -> Edges
Edges.inside_outside_part(region: Region) -> tuple[Edges, Edges]
Edges.extended(ext_b: int, ext_e: int, ext_o: int, ext_i: int, join: bool = False) -> Region
Edges.interacting(region: Region) -> Edges
Edges.__and__(other: Edges | Region) -> Edges
Edges.__or__(other: Edges | Region) -> Edges
Edges.__sub__(other: Edges | Region) -> Edges
Edges.__xor__(other: Edges | Region) -> Edges
Edges.enclosed_check(other: Edges | Region, d: int, ...) -> EdgePairs  # and sibling checks on Edges
EdgePairs.polygons(extension: int = 0) -> Region
EdgePairs.insert(pair: EdgePair) -> None  # plus append / __iadd__
Edge.distance(other: Edge) -> float  # or Point.distance / pair distance helper
```

Behaviour notes:

- `Bbox.enlarged(dx, dy=None)` grows when positive and shrinks when negative, matching KLayout `Box.enlarged` and
  `DBox.enlarged`; accept both `dx, dy` and a single scalar `dx`.
- `Component.get_region` equivalent in the kernel/public layer should preserve holes, read through hierarchy like
  KLayout, convert microns to DBU with the component grid, and keep `merge=False` as raw polygons so callers can opt
  into `merged()` as KLayout code did.
- `Edges` Boolean operators should use segment clipping and exact `segments_relation`, matching KLayout semantics: `&`
  selects overlapping edge parts, `-` subtracts parts, `extended` emits edge strips with `ext_b/ext_e` along the edge
  and `ext_o/ext_i` normal to it, and `inside_part`/`outside_part` introduce cut points at region boundaries.
- `EdgePairs.polygons(e)` should produce the KLayout marker quads with the given parallel/perpendicular extension `e`; 0
  gives zero-area edge-pair marker behavior for coincident edges, 1 gives the 1-DBU wide markers used by
  `test_jofet_drc`.
- `Region.boolean(..., raw_operands=True)` should skip the `self.components()`/`other.components()` merge step and
  preserve intersections between the subject boundary and every input clip polygon, including internal seams, before
  grid rounding. This is the behaviour `_subtract_pieces` and `_unmerged_etch_polygons` emulate.

### Public gdsfactory API and compatibility values

```python
# Public component/region bridge
Component.get_region(layer: LayerSpec, *, merge: bool = False) -> kernel.Region
Component.to_region(layers: Sequence[LayerSpec] | None = None, *, merge: bool = False) -> dict[tuple[int, int], kernel.Region]
Component.add_region(region: kernel.Region | kernel.Polygon, layer: LayerSpec, *, dbu: float | None = None) -> None
Region.to_component(layer: LayerSpec, *, dbu: float | None = None) -> Component  # or gf.component_from_region

# Bounds and component queries
Bounds.enlarged(dx: float, dy: float | None = None) -> Bounds
Bounds.center() -> tuple[float, float]
Bounds.contains(point: tuple[float, float]) -> bool
Bounds.overlaps(other: Bounds | tuple) -> bool
Bounds.moved(dx: float, dy: float) -> Bounds
Bounds.p1 -> tuple[float, float]
Bounds.p2 -> tuple[float, float]
Component.ibbox() -> kernel.Bbox
Component.perimeter(layer: LayerSpec | None = None) -> float
Instance.dbbox(layer: LayerSpec | None = None) -> Bounds
Instance.ibbox() -> kernel.Bbox

# Transforms
Component.transform(transform: tuple[float, float, bool, float, float] | kernel.ICplxTrans | Trans) -> Component
Instance.transform(transform: ...) -> Instance
Instance.dcplx_trans  # get/set compatibility alias for an affine transform
Port.dcplx_trans
Component.center  # writable center setter, or document dmove equivalent
gf.transform_component(component, transform) -> Component  # if not a Component method

# Derived layer evaluation
LogicalLayer.get_shapes(component)  # honor sizings_xoffsets/yoffsets/modes
DerivedLayer.sized(...)  # return a sized expression or raise, never silently self
LayerStack.get_component_with_derived_layers(component) -> Component
gf.get_level_geometry(component, level) -> Component  # public helper matching QPDK get_level_geometry

# Fill
Component.fill(..., fill_regions: Region | Sequence[Region] | None = ..., exclude_regions: ...)
# Accept kernel Region or component-layer regions, and document tuple row_step/col_step

# Compatibility value types in gdsfactory/kdb.py
Box/DBox: left, bottom, right, top, width(), height(), enlarged(dx, dy=None), center(), contains(point), moved(dx, dy), to_itype(dbu)/to_dtype(dbu)
DPoint/Point: to_itype(dbu)/to_dtype(dbu), distance(point)
DPolygon: ellipse(box, npoints), to_itype(dbu), to_dtype(dbu)
# Accept compat DBox/Box in kernel Region.insert / Bbox construction or document conversion
```

## Prioritized upstream candidates

1. `Bbox.enlarged(dx, dy=None)` plus `center()` and basic conversion methods on `kernel.Bbox`, `gdsfactory.Bounds`, and
   the `gdsfactory.kdb` `Box`/`DBox` values. Small change, removes 25 pre-migration `.enlarged` calls and many manual
   corner calculations; directly addresses the reported `Bbox.enlarged()` gap.
1. `Component.get_region(layer, *, merge=...) -> kernel.Region` and `Component.add_region(region, layer)` with hole
   preservation and DBU conversion. Highest impact for migrating pre-migration code: 69 `get_region` calls on main and
   27 duplicated helper files in the current tree; `polygon_contours` provides the clean hole-aware source.
1. `EdgePairs.polygons(e)` and `EdgePairs.insert(pair)`. Restores the main DRC marker path used throughout
   `tests/test_jofet_drc.py` (6 `.polygons` calls); currently `_pair_polygon` is a convex-quad approximation.
1. `Edges.inside_part`, `Edges.outside_part`, `Edges.extended`, `Edges` Boolean operators, `Edges.interacting`, and
   Edges-level DRC checks such as `enclosed_check`. Removes roughly 200 lines of rectilinear-only edge algebra from
   `tests/test_jofet_drc.py`, the manual ray clipping in `qpdk/cells/hyperbolic.py:585`, and the manual port-edge scan
   in `tests/test_pdk.py:278`; makes arbitrary angles work.
1. Raw-operand Boolean option on `Region.boolean` / top-level `boolean`, matching KLayout raw inputs and seam
   intersections. Removes `_subtract_pieces` in `qpdk/cells/drum.py:101` and `_unmerged_etch_polygons` in
   `qpdk/cells/hyperbolic.py:251`, and restores exact mask parity without manual edge-intersection insertion.
1. Polygon binding convenience: `each_point_hull`, `each_point_hole`, `bbox()` alias, `is_convex()`, and an
   ellipse/circle constructor; plus `gdsfactory.kdb` `DPolygon.ellipse` and conversions. Removes repeated NumPy circle
   code and manual point loops; low implementation cost.
1. Public `Bounds` methods (`enlarged`, `center`, `contains`, `overlaps`, `moved`), `Component.ibbox`/`perimeter`,
   `Instance.dbbox`, and `Component.transform`/`Instance.transform`/`Instance.dcplx_trans`. These are public API gaps
   that force manual affine and bounds code in QPDK cells and notebooks.
1. Derived layer evaluation: honor `sizings_*` in `LogicalLayer.get_shapes`, make `DerivedLayer.sized` non-silent, and
   restore a `LayerStack.get_component_with_derived_layers` or public `get_level_geometry`. QPDK currently reimplements
   the evaluator in `qpdk/tech.py:215-292` and `tests/test_3d.py:75`.
1. `Component.fill(fill_regions=...)` acceptance of kernel regions, or a documented layer-region replacement, removing
   the temporary `(1001, 0)` layer trick in `qpdk/utils.py:327-339`.
1. Publish or re-export the region/DRC kernel API under a supported namespace; 27 QPDK files currently import private
   `gdsfactory._gdsf.kernel`, including production simulation and dataset recipes. Lower priority for behavior, high for
   API stability.
1. `Region.sized` corner/self-intersection parity and remaining DRC check option parity (from
   `specs/gdsf-kernel-klayout-audit.md`), plus integer-only point queries. These are narrower quality gaps; QPDK has
   simple fallbacks (`_inset_convex_polygon`, `Component.offset`, `_point_in_ring`).
