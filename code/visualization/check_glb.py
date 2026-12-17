import bpy,sys
from mathutils import Vector
from pathlib import Path
p = Path(sys.argv[sys.argv.index('--') + 1]).resolve() if '--' in sys.argv else Path(__file__).resolve().parents[2] / 'results' / 'visualization'
for file in sorted(p.glob('*.glb')):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(file),import_pack_images=False)
    scenes=[s for s in bpy.data.scenes if any(o.type=='MESH' for o in s.objects)]
    assert scenes, (file,'no imported meshes')
    report=[]
    for s in scenes:
        meshes=[o for o in s.objects if o.type=='MESH']
        vs=[o.matrix_world@Vector(v) for o in meshes for v in o.bound_box]
        ext=[round(max(v[i] for v in vs)-min(v[i] for v in vs),1) for i in range(3)]
        report.append((s.name,len(meshes),ext))
    assert [o for o in bpy.data.objects if o.type=='CAMERA']
    print('GEOMETRY_CHECK',file.name,report,flush=True)
