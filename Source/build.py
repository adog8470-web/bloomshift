"""BloomShift | Generate in mm, flat face down. Requires Python 3 and numpy.
Change GAP for a specific printer. Do not scale down in a slicer.
The concentric retaining tracks share one z profile; no fixed angular stops.
"""
from pathlib import Path
import numpy as np
from math import pi
OUT=Path('outputs')
GAP=.48
N=432
PETALS=12
TRACK=[(0,-.24),(.36,0),(.76,0),(2.48,1.44),(2.88,1.44),(4.6,0),(4.92,0)]
RADII=[11.4,19.7,28.4,41.5]
def mesh(k,test=False):
    # The section travels out along the sole, up the outside, and inward over the crown.
    n=N if not test else 216
    a=np.arange(n)*2*pi/n
    def arc(r,z,offset=0):
        return np.stack((r*np.cos(a+offset),r*np.sin(a+offset),z+0*a),axis=1)
    lo=RADII[k-1]+GAP/2 if k else 0.
    hi=RADII[k]-(GAP/2 if k!=3 else 0)
    if test: hi=[11.4-GAP/2,15.8][k];lo=7.4 if k==0 else lo
    loops=[]
    if lo:
        if k>0: loops.extend(arc(lo+d if z>0 else lo+.24,z) for z,d in TRACK[::-1])
        else: loops.extend([arc(lo,5.0),arc(lo,.36),arc(lo+.24,0)])
    else: loops.append(arc(8.0,0))
    def bloom(u):return (.5+.5*np.cos(PETALS*u))**.58
    scallop=5.9*(1-bloom(a)) if k==3 else 0
    if k==3:
        for z,d in [(0,-.42),(.44,0),(3.98,0),(4.7,-.28),(5.2,-.76)]:
            loops.append(arc(hi-scallop+d,z))
    elif test and k==1:
        loops.extend([arc(hi-.24,0),arc(hi,.36),arc(hi,5.0)])
    else:
        loops.extend(arc(hi+d,z) for z,d in TRACK)
    if test:
        loops.append(arc(hi-(.35 if k==1 else .22),5.4))
        loops.append(arc(lo+.25,5.4))
    else:
        if k==0:
            # Fluted seed, dished thumb pad and softly rolled rim.
            for u in np.linspace(1,0,40,endpoint=False):
                w=PETALS*(a+.42*(1-u))
                s=(.5+.5*np.cos(w))**.7
                height=14.8+1.65*np.exp(-((u-.63)/.26)**2)-2.0*u**8
                height+=1.18*(s-.6)*np.sin(u*pi/2)**2
                loops.append(arc(hi*u,height))
        else:
            zmin=[0,8.65,6.9,5.2][k]
            lift=[0,5.72,5.0,4.6][k]
            for u in np.linspace(1,0,29):
                # Helical sweeps meet each other at the circular boundaries.
                angle=a+(u-1)*.285 if k!=3 else a+(u-1)*.255
                r=lo+.33+(hi-(.76+scallop if k==3 else .32)-lo-.33)*u
                t=.5+.5*np.cos(PETALS*a)
                lobe=t**.58
                bulge=np.sin(pi*u)**.69
                crown=(.10+.90*lobe)*(.27+.73*bulge)
                fold=.36*np.exp(-((t-1)/.114)**2)*bulge
                h=zmin+lift*crown+fold+.58*(1-u)
                loops.append(arc(r,h,angle-a))
            # lower edge of the high inside wall has no angular offset; reindex to avoid twisted geometry
            # use the continuous seam of the interior boundary at the top of the track
            shift=int(round((.255 if k==3 else .285)*n/(2*pi)))
            for j in range(len(TRACK)):
                loops[j]=np.roll(loops[j],shift,axis=0)
    m=len(loops)
    v=np.concatenate(loops)
    ix=np.arange(n)
    jx=(ix+1)%n
    ii=ix[None,:]+np.arange(m-1)[:,None]*n
    jj=jx[None,:]+np.arange(m-1)[:,None]*n
    f=[np.stack((ii,jj,ii+n),axis=-1).reshape(-1,3),np.stack((jj,jj+n,ii+n),axis=-1).reshape(-1,3)]
    if lo:
        o=(m-1)*n
        f.extend([np.stack((o+ix,o+jx,ix),axis=-1),np.stack((o+jx,jx,ix),axis=-1)])
    else:
        o=(m-1)*n
        v=np.vstack((v,[0.,0.,0.],[0.,0.,14.8+1.65*np.exp(-(.63/.26)**2)]))
        f.extend([np.stack((jx,ix,ix*0+m*n),axis=-1),np.stack((o+ix,o+jx,ix*0+m*n+1),axis=-1)])
    return v.astype('f'),np.concatenate(f).astype('i')
def validate(v,f):
    e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    ep=e[:,0].astype(np.int64)*len(v)+e[:,1]
    assert np.array_equal(np.sort(ep),np.sort(e[:,1].astype(np.int64)*len(v)+e[:,0]))
    assert len(np.unique(ep))==len(ep)
    assert np.unique(v,axis=0).shape==v.shape and np.isfinite(v).all()
    p,q,r=v[f].transpose(1,0,2).astype(float)
    normal=np.cross(q-p,r-p)
    length=np.linalg.norm(normal,axis=1)
    assert length.min()>1e-7
    volume=np.einsum('ij,ij->',normal,p)/6
    assert volume>0
    norm=normal/length[:,None]
    print('V/F',len(v),len(f),'Euler',len(v)-len(f)//2,'cc',round(volume/1000,3),'top',v[:,2].max(),'worst non-bed overhang',np.degrees(np.arcsin(-norm[p[:,2]+q[:,2]+r[:,2]>.0001,2].min())))
    return norm
def write(path,parts):
    stl=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('b','<u2')])
    with open(path,'wb') as h:
        h.write(b'BloomShift | mm'.ljust(80,b' '));h.write(sum(len(f) for v,f in parts).to_bytes(4,'little'))
        for v,f in parts:
            d=np.zeros(len(f),stl);d['n']=validate(v,f);d['v']=v[f]; h.write(d.tobytes())
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    Path('work').mkdir(exist_ok=True)
    for test,name in [(False,'BloomShift'),(True,'TrackCheck')]:
        parts=[mesh(k,test) for k in range(2 if test else 4)]
        # Test the rotational envelope on horizontal slices with an arbitrary relative twist.
        for i,((v1,f1),(v2,f2)) in enumerate(zip(parts,parts[1:])):
            for v,f,sign in [(v1,f1,-1),(v2,f2,1)]:
                z=v[:,2].astype(float);r=np.hypot(v[:,0],v[:,1])
                theo=RADII[i]+np.interp(z,*np.array(TRACK).T,left=0,right=0)
                sel=z<.36
                theo[sel]=RADII[i]
                assert ((r-theo)*sign).min()>GAP/2-.0001
        write(OUT/(name+'.stl'),parts)
        np.savez('work/'+name+'.npz',**{s+str(k):x for k,pair in enumerate(parts) for s,x in zip('vf',pair)})

