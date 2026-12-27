"""BloomShift STEP authoring. Use after running build.py. Cubic angular interpolation, piecewise linear radial sections (mm)."""
import numpy as np, collections, pathlib, sys
from build import N
lines=[]
def entity(s):
    lines.append('#%d=%s;\n'%(len(lines)+1,s))
    return '#%d'%len(lines)
def group(values):return '('+','.join(map(str,values))+')'
def real(x):
    t=('%.8f'%float(x)).rstrip('0')
    return '0.' if t=='-0.' else t
def xyz(p):return group(real(x) for x in p)
def point(p):return entity("CARTESIAN_POINT('',"+xyz(p)+")")
def vec(v):return entity("DIRECTION('',"+xyz(v)+")")
def axis(o):return entity("AXIS2_PLACEMENT_3D('',"+o+','+vertical+','+east+')')
def vertex(o):return entity("VERTEX_POINT('',"+o+")")
def edge(a,b,ctrl,degree=3):
    knots=kv(len(ctrl),degree)
    curve=entity("B_SPLINE_CURVE_WITH_KNOTS('',%d,%s,.UNSPECIFIED.,.F.,.F.,%s)"%(degree,group(ctrl),knots))
    return entity("EDGE_CURVE('',%s,%s,%s,.T.)"%(a,b,curve))
def face(s,edges,normal=True,inner=None):
    def loop(e,outer):
        seq=[]
        for i,fwd in e:
            use[i].append(fwd)
            seq.append(entity("ORIENTED_EDGE('',*,*,%s,%s)"%(i,'.T.' if fwd else '.F.')))
        w=entity("EDGE_LOOP('',%s)"%group(seq))
        return entity(("FACE_OUTER_BOUND" if outer else "FACE_BOUND")+"('',%s,.T.)"%w)
    bounds=[loop(edges,True)]
    if inner:bounds.append(loop(inner,False))
    return entity("ADVANCED_FACE('',%s,%s,%s)"%(group(bounds),s,'.T.' if normal else '.F.'))
def kv(n,d):
    return group([d+1]+[1]*(n-d-1)+[d+1])+','+group(str(i)+'.' for i in range(n-d+1))+',.UNSPECIFIED.'
app=entity("APPLICATION_CONTEXT('automotive design')")
entity("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,"+app+")")
pc=entity("PRODUCT_CONTEXT('',%s,'mechanical')"%app)
pr=entity("PRODUCT('BloomShift','BloomShift','Kinetic rosette',(%s))"%pc)
df=entity("PRODUCT_DEFINITION_FORMATION('1','',%s)"%pr)
dc=entity("PRODUCT_DEFINITION_CONTEXT('part definition',%s,'design')"%app)
d=entity("PRODUCT_DEFINITION('design','',%s,%s)"%(df,dc))
pds=entity("PRODUCT_DEFINITION_SHAPE('','',%s)"%d)
mm=entity("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
ra=entity("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
sr=entity("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
tol=entity("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-5),%s,'distance_accuracy_value','')"%mm)
ctx=entity("(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((%s))GLOBAL_UNIT_ASSIGNED_CONTEXT((%s,%s,%s))REPRESENTATION_CONTEXT('Model','3D'))"%(tol,mm,ra,sr))
vertical=vec([0,0,1]);east=vec([1,0,0])
origin=axis(point([0,0,0]))
def skin(p):
    # periodic cubic, clamped at each quarter turn
    n=p.shape[0];length=n//4
    eig=(4+2*np.cos(np.arange(n)*2*np.pi/n))/6.
    pool=np.fft.ifft(np.fft.fft(p,axis=0)/eig[:,None,None],axis=0).real
    der=(np.roll(pool,-1,axis=0)-np.roll(pool,1,axis=0))*.5
    out=[]
    for i in range(4):
        a=i*length;b=(i+1)*length
        out.append(np.concatenate((p[a:a+1],(p[a]+der[a]/3)[None],pool[a+1:b],(p[b%n]-der[b%n]/3)[None],p[b%n][None])))
    return out
def patch(cp):
    r,c=cp.shape
    return entity("B_SPLINE_SURFACE_WITH_KNOTS('',3,1,%s,.UNSPECIFIED.,.F.,.F.,.F.,%s,%s,%s,%s,.UNSPECIFIED.)"%(group(group(row) for row in cp),group([4]+[1]*(r-4)+[4]),group([2]+[1]*(c-2)+[2]),group(str(i)+'.' for i in range(r-2)),group(str(i)+'.' for i in range(c))))
def solid(v,k):
    loops=v.astype(float).reshape(-1,N,3)
    # outer sole -> petal -> inner track, swept CCW gives outward normal
    surf=loops[1:] if not k else np.vstack((loops[7:],loops[:7]))
    if k==0:surf[-1,:,2]=surf[-1,:,2].mean()
    a=skin(surf.transpose(1,0,2))
    net=[np.array([[point(c) for c in row] for row in ar]) for ar in a]
    for i in range(4):net[i][-1]=net[(i+1)%4][0]
    lower=[vertex(n[0,0]) for n in net];upper=[vertex(n[0,-1]) for n in net]
    joins=[edge(lower[i],upper[i],n[0],1) for i,n in enumerate(net)]
    basal=[edge(lower[i],lower[(i+1)%4],n[:,0]) for i,n in enumerate(net)]
    cap=[edge(upper[i],upper[(i+1)%4],n[:,-1]) for i,n in enumerate(net)]
    faces=[]
    for i,n in enumerate(net):
        faces.append(face(patch(n),[(basal[i],True),(joins[(i+1)%4],True),(cap[i],False),(joins[i],False)]))
    # Plane boundaries CCW in the plane basis; underside faces use opposite orientation.
    plane=entity("PLANE('',%s)"%origin)
    if not k:
        up=axis(point([0,0,surf[-1,0,2]]))
        faces.append(face(entity("PLANE('',%s)"%up),[(e,True) for e in cap]))
        faces.append(face(plane,[(e,True) for e in basal],False))
    else:faces.append(face(plane,[(e,True) for e in basal],False,[(e,False) for e in cap[::-1]]))
    shell=entity("CLOSED_SHELL('',%s)"%group(faces))
    return entity("MANIFOLD_SOLID_BREP('%s',%s)"%(['Seed','Inner petals','Middle petals','Outer petals'][k],shell))
data=np.load('work/BloomShift.npz')
use=collections.defaultdict(list)
solids=[solid(data['v'+str(k)][:-(2 if not k else 0) or None],k) for k in range(4)]
assert all(len(l)==2 for l in use.values())
shape=entity("ADVANCED_BREP_SHAPE_REPRESENTATION('BloomShift',%s,%s)"%(group([origin]+solids),ctx))
entity('SHAPE_DEFINITION_REPRESENTATION(%s,%s)'%(pds,shape))
header="""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('BloomShift | four concentric bodies | millimetres'),'2;1');
FILE_NAME('BloomShift.step','2026-12-25T23:30:00',(''),(''),'BloomShift','Spline export','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
"""
pathlib.Path('outputs/BloomShift.step').write_text(header+''.join(lines)+'ENDSEC;\nEND-ISO-10303-21;\n',encoding='ascii')
print(len(lines),'entities;',len(use),'edges;',solids)
