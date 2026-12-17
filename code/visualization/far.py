"""Conversion field edge cell (km) and the eight-field reference epoch (au)."""
import json
from math import asin, cos, pi, sin, sqrt
from pathlib import Path

from .geo import Scene, basis, cross, offset, sub, unit

TAU = 2 * pi
PITCH = 100.0
PV_FILL = 0.98
APERTURE_TOTAL = 4.55591594e21
RAD_EMITTING_TOTAL = 3.12499196e22
STAR_RADIUS = 0.00465047
NEAR_ORBIT = 0.05
FIELD_RADIUS = 0.09


def plus(a, b):
    return tuple(x + y for x, y in zip(a, b))


def scale(a, k):
    return tuple(x * k for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def at(p, u, x, v, y):
    return tuple(p[k] + x * u[k] + y * v[k] for k in range(3))


def circle(p, u, v, r, n):
    return [at(p, u, r*cos(i*TAU/n), v, r*sin(i*TAU/n)) for i in range(n+1)]


def ring(s, group, mat, center, axis, radius, thickness, n=24):
    """Flat annulus with explicit section thickness as its radial width."""
    u, v = basis(unit(axis))
    r1, r2 = circle(center, u, v, radius, n), circle(center, u, v, radius-thickness, n)
    for i in range(n):
        s.quad(group, mat, r1[i], r1[i+1], r2[i+1], r2[i])


def line_rect(s, g, m, vertices, thickness):
    s.path(g, m, vertices + [vertices[0]], thickness, 5)


def port(s, x, z, residual=False):
    """Representative output face below the receiver plane. All ports emit away from the Sun."""
    g = 'service'
    a, b = (x, -2.0, z), (x, -7.5, z)
    s.beam(g, 'dark', a, b, 2.1, 12)
    s.beam(g, 'gold', (x,-4.4,z), (x,-5.1,z), 2.23, 12)
    s.beam(g, 'frame', (x,-6.8,z), (x,-7.7,z), 2.38, 12)
    s.disk(g, 'glass' if residual else 'laser', (x,-7.72,z), (0,-1,0), 1.88, 24)
    ring(s,g,'copper' if residual else 'green',(x,-7.74,z),(0,-1,0),1.98,.17)
    for j in range(3):
        a = TAU*j/3 + pi/6
        s.beam(g,'silver',(x+2.65*cos(a),-4,z+2.65*sin(a)),(x+2.05*cos(a),-7.4,z+2.05*sin(a)),.17,5)


def receiver(s):
    # Exactly 98% of the gross cell in macro-patch area before drawn electrical-trace detail.
    count = 10
    pitch = PITCH/count
    width = pitch*sqrt(PV_FILL)
    for i in range(count):
        for j in range(count):
            x, z = (i+.5)*pitch-PITCH/2, (j+.5)*pitch-PITCH/2
            s.box('optics','pv',(x,-.11,z),(width,.22,width))
            # Fine fingers and a single edge bus on each macro-tile.
            for t in (-.3,-.1,.1,.3):
                s.box('optics','glass',(x+t*width,.015,z),(.065,.025,width*.96))
            s.box('optics','gold',(x,.025,z+width*.365),(width*.97,.035,.095))
    for edge in (-50,50):
        s.beam('frame','silver',(edge,-.45,-50),(edge,-.45,50),.31,6)
        s.beam('frame','silver',(-50,-.45,edge),(50,-.45,edge),.31,6)
    for z in (-45,-25,0,25,45):
        for y,m,r in ((-.8,'dark',.40),(-3.9,'frame',.38)):
            s.beam('frame',m,(-50,y,z),(50,y,z),r)
        for i in range(10):
            y0,y1=(-3.9,-.8) if i%2 else (-.8,-3.9)
            s.beam('frame','gold',(-50+i*10,y0,z),(-40+i*10,y1,z),.21)
    for x in (-45,-20,0,20,45):
        s.beam('frame','frame',(x,-2.,-50),(x,-2.,50),.33)
    # Underside DC trunks feed the much cooler optical deck. They do not cover the aperture.
    for z in (-32,-12,12,32):
        s.beam('service','copper',(-47,-4.4,z),(54,-4.4,z),.44)
    for x in (-25,25):
        s.beam('service','gold',(x,-4.8,-46),(x,-4.8,46),.47)
    for z in (-30,-10,10,30):
        s.box('service','dark',(-42,-4.55,z),(12.,3.0,8.3))
        s.box('service','white',(-42,-6.15,z),(12.4,.51,8.4))
        for k in range(3):
            s.box('service','copper',(-45+k*3.15,-6.55,z),(1.8,.28,7.4))
    # Edge optical bench. Source, SHG, split outlets are arrays at this scale.
    for z in (-32,-12,12,32):
        s.box('service','dark',(-53,-3.45,z),(15,3.65,10.5))
        s.box('service','gold',(-52,-1.53,z),(13,.32,9.8))
        s.box('service','white',(-53,-1.21,z),(5.,.34,8.4))
        for x in (-48,-58):
            s.beam('service','copper',(x,-3.9,z-5),(x,-3.9,z+5),.4)
        port(s,-58,z)
    for z in (-24,24):
        s.box('service','dark',(-53,-3.6,z),(10,2.0,5.5))
        port(s,-55,z,True)
    # Near-field annotations lie on the port axes.
    for x,z,r in [(-58,-32,.22),(-58,32,.22),(-55,24,.13)]:
        s.beam('rays','glass' if x==-55 else 'green',(x,-8.,z),(x,-38.,z),r,6)
    for x,z in [(-28,-27),(20,29)]:
        s.beam('rays','rayIn',(x,31.,z),(x,.2,z),.17,6)


def thermal(s):
    # Four non-overlapping coplanar radiator banks in an independently sited field-edge zone.
    # Installed open blade area excludes gaps between blades. Both faces count once.
    rad_area = (RAD_EMITTING_TOTAL/APERTURE_TOTAL)*PITCH**2/2
    length = 88.
    blades = 17
    # Chamfer the four exposed corners. Normalise by *actual* blade lengths.
    lengths = [length - max(0, k-10)*3.25 for k in range(blades)]
    strip_width = rad_area/(4*sum(lengths))
    width = strip_width*blades
    gap = 1.10
    breadth = width + (blades-1)*gap
    tilt = 22*pi/180
    u = (1.,0.,0.)
    root = (61.,-6.2,0.)
    row_gap = 7.8
    for row in range(2):
        for side in (-1,1):
            v = (0.,side*sin(tilt),cos(tilt))
            n = (0.,cos(tilt),-side*sin(tilt))
            start = at(root,u,row*(length+row_gap),v,side*(5.+breadth/2))
            def P(x,b,h=0):
                return offset(at(start,u,x,v,b),n,h)
            ends=[]
            for j in range(blades):
                k=j if side==1 else blades-1-j
                b = -breadth/2+j*(strip_width+gap)
                blade_length=lengths[k]
                xa=length-blade_length if row==0 else 0.
                xb=length if row==0 else blade_length
                # The emitter, edge stiffener, thermal circuit and pivot are separate geometry.
                verts=[P(xa,b),P(xa,b+strip_width),P(xb,b+strip_width),P(xb,b)]
                s.quad('thermal','thermal',*verts)
                s.beam('thermal','louver',P(xa+.06,b+.17,-.23),P(xb-.06,b+.17,-.23),.33,5)
                for frac in (.18,.50,.82):
                    x = xa+blade_length*frac
                    s.beam('thermal','louver',P(x,b+.08,-.18),P(x,b+strip_width-.08,-.18),.17,4)
                for x in (xa+.85,xb-.85):
                    s.beam('thermal','copper',P(x,b+.24,-.32),P(x,b+strip_width-.24,-.32),.29,6)
                    s.beam('thermal','silver',P(x-.5,b+.06,.04),P(x+.5,b+.06,.04),.40,6)
                ends.append((xa,xb,b+strip_width/2))
            # Two longitudinal manifolds follow the actual chamfered tips and leave service aisles.
            for i,sign in [(0,-1),(1,1)]:
                pts=[P(val[i]+sign*.66,val[2],-.53) for val in ends]
                pts.insert(0,P(ends[0][i]+sign*.66,-breadth/2,-.53))
                pts.append(P(ends[-1][i]+sign*.66,breadth/2,-.53))
                s.path('thermal','copper',pts,.69,6)
                s.path('frame','frame',[offset(pt,n,-1.22) for pt in pts],.38,5)
            for index,b in [(0,-breadth/2-.43),(-1,breadth/2+.43)]:
                xa,xb,_=ends[index]
                s.beam('frame','silver',P(xa-.52,b,-.40),P(xb+.52,b,-.40),.44)
            # Back-face combs pass behind the leaf array. Edge-to-edge 3D truss lends the
            # structure bending depth without imposing a continuous backing on emitting faces.
            for frac in (.14,.38,.62,.86):
                pts=[P(xa+(xb-xa)*frac,b,-2.85) for xa,xb,b in ends]
                s.path('frame','dark',pts,.45,5)
            for j in range(0,blades-1,4):
                xa,xb,b=ends[j]
                xc,xd,b2=ends[j+4]
                mid=P((xa+xb+xc+xd)/4,(b+b2)/2,-4.0)
                for x0,y0 in ((xa+1,b),(xb-1,b),(xc+1,b2),(xd-1,b2)):
                    s.beam('frame','gold',P(x0,y0,-1.25),mid,.24,5)
    # Central spine is clear of radiator faces; pipe diameters are indicative.
    xmax = 61+2*length+row_gap
    for z, m in [(-1.8,'copper'),(1.8,'gold')]:
        s.beam('thermal',m,(42,-4.65,z),(xmax,-4.65,z),.83,8)
        for i in range(15):
            x=53+i*(xmax-53)/15
            s.beam('thermal','silver',(x,-4.65,z),(x+.54,-4.65,z),.96,8)
    s.beam('frame','dark',(48.,-10,0),(xmax,-10,0),.64,8)
    for i in range(13):
        x=48+(xmax-48)*i/13
        xn=48+(xmax-48)*(i+1)/13
        s.beam('frame','frame',(x,-10,0),(xn,-4.8,-1.8),.27)
        s.beam('frame','frame',(x,-10,0),(xn,-4.8,1.8),.27)
    for x in (60.,61+length+row_gap/2,xmax-2.):
        s.box('thermal','dark',(x,-5.3,0),(6.8,5.6,8.6))
        s.box('thermal','white',(x,-2.35,0),(6.9,.42,8.8))
        for dx in (-2.4,2.4):
            for dz in (-2.6,2.6):
                s.beam('thermal','copper',(x+dx,-2.12,dz),(x+dx,-.62,dz),.76,8)
                s.sphere('thermal','silver',(x+dx,-.62,dz),.77,8,4)
        for sign in (-1,1):
            v0=(x,-6.2+sin(tilt)*5,sign*cos(tilt)*5)
            s.beam('thermal','copper',(x,-4.65,sign*1.8),v0,.45,6)
    return rad_area, lengths, width, breadth


def build_far():
    s=Scene('far')
    receiver(s)
    area,lengths,width,breadth=thermal(s)
    s.meta.update(dict(
        camera=[-.59,.78,1.10],target=[87.,-1.,0.],span=342.,
        receiver_pitch_km=PITCH,receiver_active_area_km2=PITCH**2*PV_FILL,
        radiator_two_sided_emitting_area_km2=2*area,
        radiator_open_leaf_plan_area_km2=area,
        bank_count=4,leaves_per_bank=17,radiator_leaf_lengths_inner_to_outer_km=lengths,
        open_leaf_width_per_bank_km=width,installed_bank_width_km=breadth,
        radiator_bank_tilt_abs_deg=22,pv_normal=[0,1,0],output_direction=[0,-1,0],
        note='Example at the edge of a receiver field. Photovoltaics cover 98% of a 100 km cell. Four banks of two-sided blades provide the allocated emitting area on a separate site. Tilt, frames, pipes and optics are specific to this layout. Field-wide heat transport and view factors remain to be calculated.'
    ))
    return s


def field_aperture(s, q):
    """Circular registered field in its tangent plane; grids stand for unresolved tiles."""
    inward = scale(q,-1)
    u,v=basis(inward)
    s.disk('optics','pv',q,inward,FIELD_RADIUS,48)
    # Both sides are only fractions of the physical disc radius thick.
    for frac in (-.75,-.50,-.25,0.,.25,.50,.75):
        a=frac*FIELD_RADIUS
        b=sqrt(FIELD_RADIUS**2-a*a)
        for ua,va in [(u,v),(v,u)]:
            s.beam('optics','glass',at(q,ua,a,va,-b),at(q,ua,a,va,b),.00048,4)
    s.path('optics','teal',circle(q,u,v,FIELD_RADIUS,48),.00082,5)
    rear=offset(q,q,.0014)
    for angle in (0,pi/3,2*pi/3):
        axis=plus(scale(u,cos(angle)),scale(v,sin(angle)))
        s.beam('frame','gold',offset(rear,axis,-FIELD_RADIUS),offset(rear,axis,FIELD_RADIUS),.00045,4)


def near_node_mark(s, p, normal, size, physical=False):
    u,v=basis(unit(normal))
    # Cross-section here is a population glyph, not the five-hundred-kilometre node.
    for shift in (-.52,.52):
        center=offset(p,u,shift*size)
        vs=[at(center,u,a*size,v,b*size) for a,b in [(-.46,-.81),(.46,-.81),(.46,.81),(-.46,.81)]]
        s.quad('optics','mirrorLight' if physical else 'mirrorDark',*vs)
    s.beam('frame','gold',offset(p,u,-size),offset(p,u,size),size*.10,4)


def sample_path(s,q,edge=False,tangent_angle=.63):
    """A ray bundle from actual solar limb to one near reflector and receiver tangent plane."""
    u,v=basis(q)
    along=plus(scale(u,cos(tangent_angle)),scale(v,sin(tangent_angle)))
    sep=pi/4
    radial=unit(plus(scale(q,cos(sep)),scale(along,sin(sep))))
    p=scale(radial,NEAR_ORBIT)
    out=unit(sub(q,p))
    normal=unit(sub(radial,out))
    near_node_mark(s,p,normal,.0027,True)
    s.beam('rays','rayIn',scale(radial,STAR_RADIUS),p,.00138,6)
    s.beam('rays','rayOut',p,q,.00138,6)
    # Orthogonal radial × transverse cuts capture the two half widths of the projected solar image.
    misses=[]
    if edge:
        a=asin(STAR_RADIUS/NEAR_ORBIT)
        distance=sqrt(NEAR_ORBIT**2-STAR_RADIUS**2)
        u0,v0=basis(radial)
        for transverse in (u0,scale(u0,-1),v0,scale(v0,-1)):
            incident=plus(scale(radial,cos(a)),scale(transverse,sin(a)))
            solar_limb=offset(p,incident,-distance)
            outgoing=sub(incident,scale(normal,2*dot(incident,normal)))
            t=dot(sub(q,p),q)/dot(outgoing,q)
            intercept=offset(p,outgoing,t)
            s.beam('rays','rayIn',solar_limb,p,.00083,5)
            s.beam('rays','rayOut',p,intercept,.00083,5)
            misses.append(sqrt(dot(sub(intercept,q),sub(intercept,q))))
    return dict(node_au=p, field_au=q, normal=normal,turn_cos=dot(radial,out),
                intercepted_limb_radii_au=misses)


def build_system():
    s=Scene('system')
    orbit_data=json.loads((Path(__file__).resolve().parents[2] / 'rawdata' / 'configs' / 'receiver_center_orbits.json').read_text(encoding='utf-8'))
    qs=orbit_data['initial_unit_position']
    vs=orbit_data['initial_unit_velocity']
    s.sphere('service','sun',(0,0,0),STAR_RADIUS,32,16)
    # Antipodal pairs share four circular orbital planes. Display one complete trace per plane.
    for q,velocity in zip(qs[:4],vs[:4]):
        s.path('frame','orbit',circle((0,0,0),q,velocity,1.,192),.00215,6)
    for q in qs:
        field_aperture(s,q)
    # Band samples at the real r. Tracks describe representative bands only.
    golden_angle=pi*(3.-sqrt(5.))
    for i in range(145):
        y=1.-2.*(i+.5)/145
        angle=i*golden_angle
        vec=(sqrt(1-y*y)*cos(angle),y,sqrt(1-y*y)*sin(angle))
        p=scale(vec,NEAR_ORBIT)
        bestq=max(qs,key=lambda q:dot(vec,q) if dot(vec,q)<.84 else -2)
        normal=unit(sub(vec,unit(sub(bestq,p))))
        near_node_mark(s,p,normal,.00220)
    for ang in (pi*.16,pi*.47,pi*.79):
        u=(cos(ang),0,sin(ang))
        v=unit((-.7*sin(ang),.715,.7*cos(ang)))
        s.path('frame','gold',circle((0,0,0),u,v,NEAR_ORBIT,72),.00037,5)
    samples=[sample_path(s,qs[3],True,1.54),sample_path(s,qs[6],False,.12)]
    s.meta.update(dict(
        camera=[1.36,.87,.27],target=[0.,0.,0.],span=2.28,
        star_radius_au=STAR_RADIUS, near_radius_au=NEAR_ORBIT,
        field_centre_radius_au=1.,field_aperture_radius_au=FIELD_RADIUS,
        field_count=8,displayed_circular_orbit_planes=4,
        near_population_sample=145, shown_ray_bundles=samples,
        field_min_separation_deg=orbit_data['analytic_min_separation_over_orbit_deg'],
        note='Initial orbital epoch. The star, orbital radii and eight receiver discs are to scale in au. The 145 enlarged silver markers sample the inner reflectors. Opposite fields share a circular orbit in each of four planes. Blue rays show chief rays and a solar limb ray. Line widths are exaggerated for visibility.'
    ))
    return s
