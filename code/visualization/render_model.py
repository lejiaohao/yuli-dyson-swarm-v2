"""Code-rendered studio plate made from the identical engineering meshes."""
import sys, math, json
from pathlib import Path
import bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from visualization.geo import materials
import numpy as np
scene_id, angle, out, w, h, quality = sys.argv[sys.argv.index('--')+1:]
if scene_id=='near':
    from visualization.nodegen import build_near
    geometry=build_near()
else:
    from visualization.far import build_far
    geometry=build_far()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='CYCLES';scene.cycles.samples=int(quality)
scene.cycles.use_denoising=False;scene.cycles.max_bounces=5;scene.cycles.glossy_bounces=3
scene.render.threads_mode='FIXED';scene.render.threads=7
scene.world=bpy.data.worlds.new('Reflection studio');scene.world.use_nodes=True
nodes=scene.world.node_tree.nodes; links=scene.world.node_tree.links
# A cool, broad silk with two long off-axis sources gives the planar coating a legible reflection.
world=nodes.get('Background')
tex=nodes.new('ShaderNodeTexCoord')
sep=nodes.new('ShaderNodeSeparateXYZ');links.new(tex.outputs['Generated'],sep.inputs[0])
ramp=nodes.new('ShaderNodeValToRGB');links.new(sep.outputs[2],ramp.inputs[0])
cr=ramp.color_ramp;cr.elements[0].color=(.14,.21,.27,1);cr.elements[-1].color=(.68,.77,.87,1)
for t,c in [(.21,(.32,.41,.48,1)),(.33,(.66,.75,.80,1)),(.5,(.30,.40,.49,1)),(.78,(.75,.79,.83,1))]:
    cr.elements.new(t).color=c
links.new(ramp.outputs[0],world.inputs[0]);world.inputs[1].default_value=.68
# Reflection studio is invisible to the camera so engineering render can be composed on black.
scene.render.film_transparent=True
def reflection_card(name, center, ax, ay, dims, swatches):
    # Only glossy tracing sees these simulated photographic softboxes. Their
    # off-axis reflections vary coherently across physically parallel mirrors.
    ax=Vector(ax).normalized();ay=Vector(ay).normalized()
    origin=Vector(center)
    co=[origin+i*dims[0]*ax+j*dims[1]*ay for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(co,[],[(0,1,2,3)]);mesh.update()
    uv=mesh.uv_layers.new()
    for i,uvcoord in enumerate(((0,0),(1,0),(1,1),(0,1))):uv.data[i].uv=uvcoord
    obj=bpy.data.objects.new(name,mesh);scene.collection.objects.link(obj)
    obj.visible_camera=False;obj.visible_shadow=False;obj.visible_diffuse=False;obj.visible_transmission=False
    mat=bpy.data.materials.new(name);mat.use_nodes=True; obj.data.materials.append(mat)
    nd=mat.node_tree.nodes;lk=mat.node_tree.links
    a=nd.new('ShaderNodeTexCoord');b=nd.new('ShaderNodeSeparateXYZ');lk.new(a.outputs['UV'],b.inputs[0])
    ramps=nd.new('ShaderNodeValToRGB');lk.new(b.outputs['X'],ramps.inputs[0]);rr=ramps.color_ramp
    rr.elements[0].color=(*swatches[0][1],1);rr.elements[1].color=(*swatches[-1][1],1)
    for t,cl in swatches[1:-1]:rr.elements.new(t).color=(*cl,1)
    em=nd.new('ShaderNodeEmission');lk.new(ramps.outputs[0],em.inputs[0]);lk.new(em.outputs[0],nd.get('Material Output').inputs['Surface'])
if scene_id=='near' and angle=='main':
    reflection_card('Long silver silk',(-550,625,529),(.87,.493,0),(-.493,.87,0),(256,370),
        [(0,(.05,.09,.13)),(.18,(.22,.34,.4)),(.40,(.06,.13,.19)),(.47,(.14,.22,.26)),(.55,(.62,.78,.82)),(.60,(1.,1.04,1.02)),(.70,(.18,.27,.35)),(1,(.06,.095,.15))])

def linear(v): return v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4
def buildmat(k,m):
    mat=bpy.data.materials.new(k);mat.use_nodes=True
    bs=mat.node_tree.nodes.get('Principled BSDF')
    color=tuple(linear(v) for v in m['color'])+(1,)
    bs.inputs['Base Color'].default_value=color
    bs.inputs['Roughness'].default_value=m['rough']; bs.inputs['Metallic'].default_value=m['metal']
    bs.inputs['Emission Color'].default_value=color;bs.inputs['Emission Strength'].default_value=m['emit']
    if k in ('mirror','mirrorLight','mirrorDark','pv'):
        # Narrow deposited-film bus/fiducial stripes. Entire optical plane retains its specified normal.
        coord=mat.node_tree.nodes.new('ShaderNodeTexCoord')
        xyz=mat.node_tree.nodes.new('ShaderNodeSeparateXYZ');mat.node_tree.links.new(coord.outputs['Object'],xyz.inputs[0])
        amp=mat.node_tree.nodes.new('ShaderNodeMath');amp.operation='MULTIPLY';amp.inputs[1].default_value=3.0 if k=='pv' else .61
        mat.node_tree.links.new(xyz.outputs['X'],amp.inputs[0])
        frac=mat.node_tree.nodes.new('ShaderNodeMath');frac.operation='PINGPONG';frac.inputs[1].default_value=1.
        mat.node_tree.links.new(amp.outputs[0],frac.inputs[0])
        mix=mat.node_tree.nodes.new('ShaderNodeValToRGB')
        mix.color_ramp.elements[0].position=.03;mix.color_ramp.elements[0].color=tuple(v*(.45 if k=='pv' else .86) for v in color[:3])+(1,)
        mix.color_ramp.elements[1].position=.065;mix.color_ramp.elements[1].color=color
        mat.node_tree.links.new(frac.outputs[0],mix.inputs[0]);mat.node_tree.links.new(mix.outputs[0],bs.inputs['Base Color'])
    return mat
mats={k:buildmat(k,m) for k,m in materials.items()}
def axes(vec):return np.asarray(vec)[[0,2,1]] * [1,-1,1]
points=[]
for (grp,mat), values in geometry.data.items():
    if grp=='rays': continue
    arr=np.frombuffer(values,dtype='f4').reshape(-1,6)
    pts=np.ascontiguousarray(arr[:,[0,2,1]]*[1,-1,1],dtype='f4')
    norms=np.ascontiguousarray(arr[:,[3,5,4]]*[1,-1,1],dtype='f4')
    mesh=bpy.data.meshes.new(grp+' / '+mat)
    num=len(pts);tris=num//3
    mesh.vertices.add(num);mesh.vertices.foreach_set('co',pts.ravel())
    mesh.loops.add(num);mesh.loops.foreach_set('vertex_index',np.arange(num,dtype='i4'))
    mesh.polygons.add(tris);mesh.polygons.foreach_set('loop_start',np.arange(0,num,3,dtype='i4'));mesh.update()
    mesh.polygons.foreach_set('use_smooth',np.ones(tris,dtype=bool))
    mesh.normals_split_custom_set_from_vertices(norms.tolist())
    obj=bpy.data.objects.new(grp+' / '+mat,mesh);scene.collection.objects.link(obj);mesh.materials.append(mats[mat])
    points.append(pts)
pts=np.concatenate(points)
camdir=axes(geometry.meta['camera']);look=axes(geometry.meta['target'])
if scene_id=='near':
    if angle=='main':camdir=np.array([.72,-.82,.69])
    elif angle=='back':camdir=np.array([.64,-1.,-.43])
    elif angle=='detail':camdir=np.array([.68,-1.,-.38]);look=np.array([38.,-30.,-5.])
span=float(geometry.meta['span'])
camdir/=np.linalg.norm(camdir)
camdata=bpy.data.cameras.new('Engineering camera');cam=bpy.data.objects.new('Engineering camera',camdata)
scene.collection.objects.link(cam);scene.camera=cam
cam.location=look+camdir*span*2
cam.rotation_euler=(-Vector(camdir)).to_track_quat('-Z','Y').to_euler()
camdata.type='ORTHO';camdata.clip_start=.01;camdata.clip_end=span*12
right=np.cross([0,0,1],camdir);right/=np.linalg.norm(right)
up=np.cross(camdir,right)
xx=pts@right;yy=pts@up
if angle!='detail':
    dx=(xx.max()+xx.min())/2 - look@right;dy=(yy.max()+yy.min())/2-look@up
    cam.location+=Vector(dx*right+dy*up)
    camdata.ortho_scale=max(float(np.ptp(xx))*1.095,float(np.ptp(yy))*1.13*int(w)/int(h))
else:
    camdata.ortho_scale=137
def add_sun(name,direction,energy,color,angle=.13):
    data=bpy.data.lights.new(name,'SUN');data.energy=energy;data.color=color;data.angle=angle
    obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj);obj.rotation_euler=(-Vector(direction)).to_track_quat('-Z','Y').to_euler()
add_sun('Broad key',(1.2,-.95,1.5),3.1,(1,.88,.69))
add_sun('Edge light',(-1.4,-.32,1.02),1.8,(.70,.85,1.))
add_sun('Underside fill',(-.55,-.65,-.8),1.1,(.75,.82,1.))
scene.view_settings.exposure=-.28
scene.render.resolution_x=int(w);scene.render.resolution_y=int(h);scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA'
output_path = Path(out).resolve()
output_path.parent.mkdir(parents=True, exist_ok=True)
scene.render.filepath = str(output_path)
bpy.ops.render.render(write_still=True)
