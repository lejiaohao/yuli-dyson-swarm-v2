"""Parametric near-Sun reflector. Local design coordinates (u,v,h) map to world (X,Z,Y)."""
import math
from .geo import Scene

def xyz(u, v, h):
    return (u, h, v)

def clipped_rect(cx, cy, w, d, clip):
    x, y = w * 0.5, d * 0.5
    return [(cx+i, cy+j) for i,j in [
        (-x+clip,-y),(x-clip,-y),(x,-y+clip),(x,y-clip),
        (x-clip,y),(-x+clip,y),(-x,y-clip),(-x,-y+clip)]]

def polygon_area(points):
    return abs(sum(x0*y1-y0*x1 for (x0,y0),(x1,y1) in zip(points, points[1:] + points[:1]))) * 0.5

class Yard:
    def __init__(self, scene):
        self.s = scene
    def box(self, group, mat, u, v, h, w, d, t):
        self.s.box(group,mat,xyz(u,v,h),(w,t,d))
    def beam(self, group, mat, a, b, r, sides=5):
        self.s.beam(group,mat,xyz(*a),xyz(*b),r,sides)
    def face(self, group, mat, points, h):
        # CCW in the drawing system yields -Y, so reverse for the skyward face.
        pts = [xyz(u,v,h) for u,v in reversed(points)]
        for i in range(1,len(pts)-1):
            self.s.tri(group,mat,pts[0],pts[i],pts[i+1])
    def path(self, group, mat, points, radius):
        self.s.path(group,mat,[xyz(*p) for p in points],radius,5)
    def panel(self, group, mat, pts, htop, depth, side):
        self.face(group,mat,pts,htop)
        self.face(group,side,list(reversed(pts)),htop-depth)
        for (u0,v0),(u1,v1) in zip(pts,pts[1:]+pts[:1]):
            self.s.quad(group,side,xyz(u0,v0,htop),xyz(u1,v1,htop),
                        xyz(u1,v1,htop-depth),xyz(u0,v0,htop-depth))
    def line_truss(self, a, b, width, depth, spacing, radius, group='frame'):
        u0,v0,h0 = a
        du,dv,dh = (b[i]-a[i] for i in range(3))
        length = math.hypot(du,dv)
        pu,pv = -dv/length*width/2, du/length*width/2
        count = max(1,round(length/spacing))
        def section(t):
            u,v,h=u0+du*t,v0+dv*t,h0+dh*t
            return [(u-pu,v-pv,h),(u+pu,v+pv,h),(u,v,h-depth)]
        first,last = section(0),section(1)
        for i in range(3):
            self.beam(group,'silver' if i<2 else 'copper',first[i],last[i],radius,6)
        for k in range(count):
            q,n=section(k/count),section((k+1)/count)
            self.beam(group,'gold',q[k%2],n[2],radius*0.68)
            self.beam(group,'frame',q[2],n[(k+1)%2],radius*0.72)
            self.beam(group,'silver',q[0],q[1],radius*0.58)
            if k%2==0:
                self.beam(group,'gold',q[0],n[1],radius*0.48)
    def arrow(self, mat, a, d, length, radius=0.38):
        # Arrowhead rotationally symmetric about the propagation vector in the v/h plane.
        u,v,h=a
        dv,dh=d
        base=xyz(u,v,h)
        tip=xyz(u,v+length*dv,h+length*dh)
        for it in range(8):
            aa=2*math.pi*it/8
            bb=2*math.pi*(it+1)/8
            def ring(angle):
                rho=2.8*radius
                return xyz(u+rho*math.cos(angle),v-rho*dh*math.sin(angle),h+rho*dv*math.sin(angle))
            self.s.tri('rays',mat,ring(aa),ring(bb),tip)
            self.s.tri('rays',mat,ring(bb),ring(aa),base)

def mirror_field(yard, sx, sy):
    """A raft of parallel two-leaf cassettes. Pitch explicitly represents the 0.90 row fill."""
    ncols=(5,6,6,6,5,4)
    step=30.
    pitch=19.
    vroot=15.5
    uroot=17.
    shear=0.19
    def transform(u,v):
        return (sx*(uroot+u+shear*v),sy*(vroot+v))
    def shape(cx,cy,w,d,c):
        pts=[transform(x,y) for x,y in clipped_rect(cx,cy,w,d,c)]
        return pts if sx*sy>0 else list(reversed(pts))
    # A pair of backbone pipes follows each swept root, then joins the corresponding
    # supply/return header at the spine. Both circuits lie on the shaded structural side.
    branch_z=(-1.35,1.35)
    for j,dv in enumerate(branch_z):
        um=7+2.25*(2*j-1)
        p0=transform(um,-vroot+sy*dv)
        p1=transform(um,pitch*len(ncols)-2)
        line='teal' if j==0 else 'copper'
        yard.beam('thermal',line,(*p0,-6.2),(*p1,-6.2),0.32,6)
        yard.beam('thermal',line,(*p0,-6.2),(p0[0],(-3.2,3.2)[j],-5.6),0.32,6)
    area=0.0
    for row, cols in enumerate(ncols):
        v=(row+0.5)*pitch
        # A launch and retrieval truss runs down every row behind the illuminated skin.
        a,b=transform(0.8,v),transform(cols*step-1,v)
        yard.line_truss((*a,-2.45),(*b,-2.45),2.0,2.25,21.,0.24)
        for j,dv in enumerate(branch_z):
            um=7+2.25*(2*j-1)
            p0=transform(um,v+dv); p1=transform(cols*step-3.0,v+dv)
            line='teal' if j==0 else 'copper'
            yard.beam('thermal',line,(*p0,-3.05),(*p1,-3.05),0.19,5)
            yard.beam('thermal',line,(*p0,-6.2),(*p0,-3.05),0.23,6)
        for col in range(cols):
            u=(col+0.5)*step
            tray=shape(u,v,step-0.95,0.90*pitch+0.52,1.8)
            yard.panel('frame','frame',tray,-0.10,0.64,'dark')
            for half in range(2):
                leaf=shape(u+(half-0.5)*(step-1.64)/2,v,
                           (step-1.64)/2-0.22,0.90*pitch,1.18)
                # A few replaceable optical cassettes use a slightly different display tint.
                k=(row*11+col*3+half+int(sx>0)*3+int(sy>0))%17
                mat='mirrorLight' if k<3 else 'mirrorDark' if k==9 else 'mirror'
                yard.face('optics',mat,leaf,0.)
                area+=polygon_area(leaf)
            # Two narrow perimeter lugs seat in the structural strips below the skin.
            if (col+row)%2==0:
                for dv in [-1,1]:
                    xx,zz=transform(u+0.5,v+dv*(0.45*pitch+0.18))
                    yard.box('frame','copper',xx,zz,-0.30,2.5,0.24,0.33)
            # A two-foot underside yoke couples every mirror cassette to its row carrier.
            # Flexible heat straps bridge the hinge rather than crossing the optical plane.
            for j,dv in enumerate(branch_z):
                xx,zz=transform(u,v)
                foot=transform(u-2.6+5.2*j,v+3.8*(2*j-1))
                joint=transform(u,v+dv)
                yard.beam('frame','silver',(*foot,-0.70),(xx,zz,-2.35),0.38,6)
                yard.beam('thermal',('teal','copper')[j],(*foot,-0.68),(*joint,-3.05),0.19,5)
            if col%2==0:
                xx,zz=transform(u,v)
                yard.box('service','dark',xx,zz,-1.62,4.5,3.5,1.7)
                yard.beam('service','gold',(xx-2.6,zz,-2.4),(xx+2.6,zz,-2.4),0.54,8)
    # Inclined columns are in-plane swept, so every reflecting leaf retains the same normal.
    for u,rows in [(7,6),(89,6),(145,5)]:
        a=transform(u,-vroot+3); b=transform(u,pitch*rows-2)
        yard.line_truss((*a,-5.),(*b,-5.),4.1,3.7,17.,0.42)
    # The two hinged root bearings fit below the transport spine.
    for u in (22,103):
        xx,z=transform(u,0)
        yard.beam('frame','silver',(xx,z,-5.),(xx,sy*6.,-6.3),0.95,9)
        yard.beam('frame','gold',(xx-3.3,z,-5.),(xx+3.3,z,-5.),1.55,12)
    return area

def thermal_wing(yard, sx, sy):
    """One edge-on slatted radiator; an upstream rectangular shield covers the full solar disk."""
    uc=sx*216.; vc=sy*36.; hc=-23.
    length=36.; width=11.5; angle=math.radians(30.)
    c,s=math.cos(angle),math.sin(angle)
    # j follows incident photons, k is perpendicular to the mean sunlight in the v/h plane.
    def p(i,j,k):
        return (uc+i,vc+j*c+k*s,hc-j*s+k*c)
    def quad(mat,pts):
        yard.s.quad('thermal',mat,*[xyz(*v) for v in pts])
    for sign in (-1,1):
        yard.beam('thermal','silver',p(sign*(width/2+0.14),-length/2-0.8,0),
                  p(sign*(width/2+0.14),length/2+0.7,0),0.47,7)
    for j in (-length/2-0.4,length/2+0.5):
        yard.beam('thermal','copper',p(-width/2,j,0),p(width/2,j,0),0.62,8)
    blades=12
    delta=length/blades
    # A louver is an angled opaque plate on a cross-shaft, distinctly separated from its neighbors.
    # The slats are schematic heat-rejection elements. Aperture and blade angle are a snapshot.
    tilt=math.radians(21.)
    for n in range(blades):
        jm=(n-(blades-1)/2)*delta
        half=0.445*delta
        uj,uk=half*math.cos(tilt),half*math.sin(tilt)
        w=width*0.47
        top=[p(-w,jm-uj,-uk),p(w,jm-uj,-uk),p(w,jm+uj,uk),p(-w,jm+uj,uk)]
        quad('louver' if n%3 else 'thermal',top)
        yard.beam('thermal','copper',p(-w,jm-uj,-uk),p(w,jm-uj,-uk),0.12,5)
    # At ~38 km standoff the limb displaces the shadow by <3.6 km. A 5 km border covers this plus louver relief.
    sj=-length/2-1.7; half_w=width*0.5+5; half_k=5.4
    cap=[p(-half_w,sj,-half_k),p(half_w,sj,-half_k),p(half_w,sj,half_k),p(-half_w,sj,half_k)]
    quad('white',cap)
    for i in range(4):
        yard.beam('thermal','gold',cap[i],cap[(i+1)%4],0.30,6)
    yard.beam('thermal','frame',p(-half_w,sj,-half_k),p(half_w,sj,half_k),0.26,5)
    anchor=(sx*202,sy*7,-8.)
    # The two headers represent separate supply and return plumbing; the path is closed at its far end.
    a0=(anchor[0],anchor[1]-1.4,anchor[2]-0.4)
    a1=(anchor[0],anchor[1]+1.4,anchor[2]-0.4)
    b0=p(-width/2-0.14,0,0); b1=p(+width/2+0.14,0,0)
    for a,b,off,mat,rail in [(a0,b0,-1.25,'copper',3.2),(a1,b1,+1.25,'teal',-3.2)]:
        via=(a[0]+sx*8.,a[1]+sy*4.+off,a[2]-2.5)
        yard.path('thermal',mat,[(a[0],rail,-5.6),a,via,b],0.43)
    yard.line_truss((sx*198,sy*4,-7.5),(uc,vc,hc),3.0,2.2,9.0,0.35,'thermal')
    return blades*width*0.94*(0.89*delta)

def service_spine(yard):
    # The two Warren girders leave an open logistics and metrology channel below the optical plane.
    for z in (-7.1,7.1):
        yard.line_truss((-224,z,-2),(224,z,-2),3.5,5.,15.,0.49)
    for i in range(-11,12):
        u=18*i
        yard.beam('frame','silver',(u,-7.0,-5.3),(u,7.0,-5.3),0.63)
        if i<11:
            yard.beam('frame','gold',(u,(-1)**i*6.9,-4.4),(u+18,-(-1)**i*6.9,-4.4),0.42)
    for sign in [-1,1]:
        u0,u1=sign*216,sign*15
        for j,z in enumerate((-3.2,3.2)):
            yard.beam('thermal',('teal','copper')[j],(u0,z,-5.6),(u1,z,-5.6),0.48,8)
        # Formed buckling collars and replaceable maintenance pallets as separate, faceted modules.
        for i in (1,3,5,7,9):
            x=sign*(14.+i*18)
            tray=clipped_rect(x,0.,10.8,7.0,1.85)
            yard.panel('service','silver',tray,-2.3,2.5,'frame')
            for offs in [-2.6,2.6]:
                yard.box('service','dark',x+offs,0,-1.55,1.25,5.2,1.32)
        for z in (-4.5,4.5):
            yard.box('service','copper',sign*213.,z,-4.,5.8,3.4,2.8)
            yard.beam('service','silver',(sign*213.,z,-5.5),(sign*227.,z,-5.5),0.78,8)
    # Node core: hollow stepped service deck, headers beneath, sensor wells flush with the upper deck.
    base=clipped_rect(0,0,44,17.,4.6)
    yard.panel('service','silver',base,-1.15,4.2,'dark')
    sub=clipped_rect(0,0,28.,12.3,3.5)
    yard.panel('service','frame',sub,-0.8,0.5,'copper')
    for x in [-8,0,8]:
        yard.box('service','white',x,0,-0.75,5.1,6.3,0.5)
        yard.box('service','black',x,0,-0.4,3.8,4.8,0.18)
    for u in [-18.,18.]:
        for sy in [-1,1]:
            yard.beam('service','gold',(u,sy*3.,-1.1),(u,sy*8.,-2.1),0.57,8)
    # A central truss allows isolated rafts to be accessed from the v side.
    for sy in [-1,1]:
        yard.line_truss((0.,sy*8.,-3.6),(0.,sy*117.,-6.7),4.1,3.6,13.,0.43)
        for v in [36,75,109]:
            p=(0,sy*v,-7)
            yard.box('service','frame',*p,5.7,7.0,2.9)
            yard.box('service','white',0.,sy*v,-5.3,3.8,4.2,0.65)
            ureach=18+0.19*(v-15.5)
            for sx in [-1,1]:
                yard.beam('frame','silver',(sx*1.8,sy*v,-6.4),(sx*(ureach+6.),sy*(v+4.5),-5.5),0.50)

def add_ray_example(yard):
    """Uniform central directions at three present cassettes; two limb rays at a fourth."""
    center=math.radians(30.)
    half=math.asin(695700./(0.05*149597870.7))
    # Coordinates are actual facet centers, with optical-plane y=0.
    # Distinct samples are sparse and intentionally omit specular scattering tails.
    seeds=[(-61.65,25.),(66.,82.),(-140.,-82.),(155.,-44.)]
    # Rays are clipped to a local study volume; their lengths are graphical only.
    for n,(u,v) in enumerate(seeds):
        angles=[center] if n!=1 else [center-half,center,center+half]
        for angle in angles:
            cv,sh=math.cos(angle),math.sin(angle)
            L=57. if n!=1 else 80.
            for sign,mat in [(-1,'rayIn'),(1,'rayOut')]:
                end=(u,v+sign*L*cv,L*sh)
                r=0.32 if angle==center else 0.19
                yard.beam('rays',mat,(u,v,0.),end,r,7)
                # For incoming photon, propagation points toward decreasing h; in both cases v increases.
                d=(cv,sign*sh)
                frac=0.64 if sign<0 else 0.71
                start=(u,v+sign*(frac*L)*cv,frac*L*sh)
                yard.arrow(mat,start,d,4.0 if angle==center else 3.0,r*1.8)
    return half

def build_near():
    scene=Scene('near')
    yard=Yard(scene)
    area=sum(mirror_field(yard,sx,sy) for sx in [-1,1] for sy in [-1,1])
    service_spine(yard)
    rad=sum(thermal_wing(yard,sx,sy) for sx in [-1,1] for sy in [-1,1])
    half=add_ray_example(yard)
    scene.meta.update(dict(
        camera=[0.92,0.78,0.94],target=[0,-4,0],span=465.,
        optical_face_normal=[0.,1.,0.], central_incident=[0.,-0.5,math.sqrt(0.75)],
        central_reflected=[0.,0.5,math.sqrt(0.75)],
        turn_deg=60.,star_half_angle_deg=math.degrees(half),lamella_row_fill=0.90,
        cassette_count=128,leaf_count=256,reflective_face_km2=round(area,3),
        projected_aperture_km2=round(area*0.5,3),
        radiator_blade_one_side_km2=round(rad,3),
        geometry_scope="Four illustrative planar service rafts at 0.05 au; macro-cassette seams, structural widths, plumbing and radiator package are display-scale assumptions. Rays are meridional center and limb samples in vacuum, not visible light fog.",
        thermal_scope="Two hydraulic headers and a blade array illustrate a closed cooling circuit. Four separate upstream sunshields subtend the 5.34° disk over the length of a radiator. Their coating and heat load need separate design closure.",
        node_envelope_km=[454.1,32.87,257.7],equivalent_macrocell=True,
        mirror_hint="The solar-disk angle, local incidence and loss factors come from the baseline; surface tints are for inspection. The 0.90 fill is longitudinal within each raft, not fleet coverage."))
    return scene
