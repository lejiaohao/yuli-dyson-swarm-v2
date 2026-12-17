"""Small deterministic Y-up mesh builder. Local engineering scenes use kilometres."""
from array import array
from collections import defaultdict
from math import cos, sin, pi, sqrt

# RGB display swatches, PBR metallic/roughness and self-lighting. Swatches
# distinguish surface families in inspection views; they are not optical constants.
def material(rgb, metal, rough, emit=0):
    return dict(color=[int(rgb[i:i+2],16)/255 for i in (0,2,4)],
                metal=metal, rough=rough, emit=emit)

materials = {
    'silver':material('bacad1',.78,.24),
    'mirror':material('c1d8df',.93,.16),
    'mirrorLight':material('d4e2e4',.94,.15),
    'mirrorDark':material('9cbac9',.90,.19),
    'gold':material('c59961',.70,.29),
    'copper':material('cb855b',.70,.26),
    'frame':material('879ca5',.72,.32),
    'dark':material('303c49',.52,.41),
    'white':material('e0dfd7',.32,.33),
    'black':material('1f2731',.30,.37),
    'thermal':material('434749',.33,.47),
    'louver':material('777877',.52,.38),
    'amber':material('edb15c',.35,.27,.15),
    'teal':material('73b9bc',.38,.29,.08),
    'rayIn':material('fac774',.08,.38,.83),
    'rayOut':material('99deed',.08,.38,.88),
    'green':material('b6ec69',.06,.22,.85),
    'glass':material('628b9a',.70,.15),
    'sun':material('ffcd81',.02,.47,1.),
    'orbit':material('637d91',.08,.59,.13),
    'pv':material('344e6c',.47,.23),
    'laser':material('819868',.43,.17,.15),
}
def sub(a,b): return (a[0]-b[0],a[1]-b[1],a[2]-b[2])
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def unit(v):
    d=sqrt(sum(x*x for x in v))
    if d==0: raise ValueError("Direction has zero length")
    return tuple(x/d for x in v)
def basis(n):
    u=unit(cross(n,(0,1,0) if abs(n[1])<.87 else (1,0,0)))
    return u,cross(n,u)
def offset(p,axis,r):
    return tuple(p[i]+axis[i]*r for i in range(3))

class Scene:
    def __init__(self,name):
        self.name=name
        self.meta={'unit': 'au' if name=='system' else 'km'}
        self.data=defaultdict(lambda:array('f'))
    def _face(self,g,m,verts,norms):
        arr=self.data[(g,m)]
        for v,n in zip(verts,norms):
            arr.extend(v)
            arr.extend(n)
    def tri(self,g,m,a,b,c):
        raw=cross(sub(b,a),sub(c,a))
        if raw==(0.,0.,0.): return
        n=unit(raw)
        self._face(g,m,(a,b,c),(n,n,n))
    def quad(self,g,m,a,b,c,d):
        self.tri(g,m,a,b,c)
        self.tri(g,m,a,c,d)
    def box(self,g,m,center,size):
        cx,cy,cz=center
        x,y,z=[v*.5 for v in size]
        vs=[(cx+i*x,cy+j*y,cz+k*z) for i,j,k in
            [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
        for ix in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(3,7,6,2),(1,2,6,5),(0,4,7,3)]:
            self.quad(g,m,*(vs[i] for i in ix))
    def beam(self,g,m,a,b,r,sides=6):
        v=sub(b,a)
        if sum(k*k for k in v)<1e-30 or r<=0: return
        n=unit(v)
        u,w=basis(n)
        ns=[tuple(u[k]*cos(t*2*pi/sides)+w[k]*sin(t*2*pi/sides) for k in range(3)) for t in range(sides)]
        lo=[offset(a,h,r) for h in ns]
        hi=[offset(b,h,r) for h in ns]
        for i in range(sides):
            j=(i+1)%sides
            self._face(g,m,(lo[i],lo[j],hi[j],lo[i],hi[j],hi[i]),(ns[i],ns[j],ns[j],ns[i],ns[j],ns[i]))
        for i in range(1,sides-1):
            self._face(g,m,(hi[0],hi[i],hi[i+1]),(n,)*3)
            self._face(g,m,(lo[0],lo[i+1],lo[i]),(tuple(-v for v in n),)*3)
    def path(self,g,m,points,r,sides=6):
        for a,b in zip(points,points[1:]): self.beam(g,m,a,b,r,sides)
    def disk(self,g,m,center,normal,r,segments=36):
        n=unit(normal);u,w=basis(n)
        rim=[tuple(center[j]+r*(cos(t*2*pi/segments)*u[j]+sin(t*2*pi/segments)*w[j]) for j in range(3)) for t in range(segments)]
        for i in range(segments): self._face(g,m,(center,rim[i],rim[(i+1)%segments]),(n,)*3)
    def sphere(self,g,m,center,r,segments=16,rings=8):
        def surface(i,j):
            t=2*pi*i/segments
            p=pi*j/rings
            n=(sin(p)*cos(t),cos(p),sin(p)*sin(t))
            return offset(center,n,r),n
        for j in range(rings):
            for i in range(segments):
                a,b,c,d=surface(i,j),surface(i+1,j),surface(i+1,j+1),surface(i,j+1)
                for verts in ([a,b,c] if j else [], [a,c,d] if j<rings-1 else []):
                    if verts: self._face(g,m,[v[0] for v in verts],[v[1] for v in verts])
