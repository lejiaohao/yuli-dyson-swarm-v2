# Yuli Dyson Swarm v2 engineering atlas

See the [licence guide](../../LICENSE.md) for terms covering software and scientific materials.

The GLB files and static atlas share the same geometry for the mirrors, trusses, pipes, louvres and laser apertures. The delivery target of 10²⁴ W applies to the entire network. The individual assemblies illustrate the layout and area allocated to particular components.

## Files and controls

| File | Contents |
| --- | --- |
| [01_Reflector.glb](01_Reflector.glb) | Inner reflector assembly and sample rays |
| [02_Converter.glb](02_Converter.glb) | Outer conversion unit and sample rays |
| [03_Orbit_fields.glb](03_Orbit_fields.glb) | Star, inner collectors and eight receiver fields |
| [Yuli_Model_Atlas.jpg](Yuli_Model_Atlas.jpg) | Static views of the reflector and converter |

If included, open `Yuli_Observatory.html` in a browser to explore the models offline.

Each GLB uses glTF 2.0 with right-handed coordinates and the Y axis up. Root nodes convert local coordinates in kilometres or astronomical units (au) to metres. Each file includes two scenes and cameras for inspecting the assembly and its optical paths. Set the far clipping plane of your viewer to accommodate the scene. The orbital overview spans several astronomical units.

## Scale and physical interpretation

| Scene | Geometry represented | Modelling choices and limitations |
| --- | --- | --- |
| Inner reflector | Orbit at 0.05 au, four arrays, 128 cassettes, 256 slats, main envelope of about 454.1 × 257.7 × 32.9 km and a chief-ray deflection of 60° | Film thickness, structural sections, pipes, maintenance units, shades and louvres are sized for visibility. |
| Outer converter | Orbit at 1 au, 100 km receiver pitch, 9,800 km² of photovoltaic area and 68 radiator blades in four banks with a combined two-sided area of about 68,592 km² and bank tilts of ±22° | The radiator area corresponds to one cell at the edge of a field. A full layout must account for heat transport distances and view factors to cold space. |
| Orbital overview | Stellar radius, orbits at 0.05 and 1 au, field radius of 0.09 au and initial positions and velocities of all eight field centres | The 145 enlarged markers sample the inner collectors. Line widths are exaggerated for visibility. |

The Sun has an angular radius of about 5.337° at the inner reflector. The chief rays and four solar limb rays in the system view follow the law of reflection for a plane mirror. The limb rays illustrate the effect of a finite receiving aperture. In one example, the distances from the field centre to the ray intersections span about 0.08992–0.09054 au, so part of the beam misses the aperture. Colours and line widths distinguish the paths.

Surface colours, metallic finishes and lighting help identify parts. Spectral response, electromagnetic fields in the coatings, diffraction, frequency doubling and thermal feedback require separate physical calculations. The baseline mirror temperature uses a representative cosine of incidence of 0.62932, whereas the illustrated mirror orientation gives 0.5. Replace the illustrative thicknesses, cross sections and material properties before using the meshes to estimate mass or stress.

## Rebuild the models

Use Python 3.10 or later. Geometry generation requires NumPy, and atlas composition also requires Pillow. Run these commands from the repository root.

```bash
python3 -m pip install -r code/visualization/requirements.txt
python3 code/visualization/build.py --check
```

Alternatively, run the module from `code/`.

```bash
python3 -m visualization.build --check
```

The default output directory is `results/visualization/`. Use `--output` to choose another directory. The build stores cached geometry, metadata and intermediate renders in `code/visualization/build/`, which is ignored by Git. Viewing the supplied atlas and GLB files requires neither Python nor Blender.

The `--check` option validates GLB vertices and indices, finite coordinates, unit normals, root scaling, both scenes and the reflection law for three representative chief rays. For an independent import check, run the following command from the repository root with Blender installed.

```bash
blender --background --factory-startup --python code/visualization/check_glb.py -- results/visualization
```

## Render the static atlas

With Blender 4.x installed, generate three views from the same meshes and compose the atlas.

```bash
python3 code/visualization/build.py --check --render --samples 64
```

Use `--blender` to specify the executable and `--samples` to set the Cycles sample count. The layout script looks for local DejaVu, Arial and Georgia fonts. To select font files, set `YULI_FONT_REGULAR`, `YULI_FONT_BOLD`, `YULI_FONT_SERIF` and `YULI_FONT_MONO`. To reuse existing renders, run `python3 code/visualization/plate.py`.

## [Source files](../../code/visualization/)

| File | Purpose |
| --- | --- |
| `geo.py` | Mesh primitives, beams, surfaces, spheres and display materials |
| `nodegen.py` | Parametric reflector geometry |
| `far.py` and [receiver_center_orbits.json](../../rawdata/configs/receiver_center_orbits.json) | Conversion unit, orbital layout and initial conditions |
| `package_geometry.py` | GLB export, gzip compression and standalone HTML assembly |
| `viewer.html` | Interface, WebGL shaders, orbit camera, layers and service snapshots |
| `render_model.py` and `plate.py` | Blender rendering and atlas layout |
| `build.py`, `validate.py` and `check_glb.py` | Build and validation commands |
