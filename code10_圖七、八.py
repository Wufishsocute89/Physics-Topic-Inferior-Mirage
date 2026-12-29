import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Illustrative assumptions, not measured weather data.
TA = 303.15
TS = 333.15
H = 0.05
NREF = 1.000277
TREF = 288.15
EYE = 1.5
XMAX = 500.0

def temp(z, ts=TS, h=H):
    return TA + (ts-TA)*np.exp(-np.maximum(z,0)/h)

def refr(z, ts=TS, h=H):
    return 1+(NREF-1)*TREF/temp(z,ts,h)

def grad(z, ts=TS, h=H):
    t=temp(z,ts,h)
    return (NREF-1)*TREF*(ts-TA)*np.exp(-max(z,0)/h)/(h*t*t)

# Ray equation: dtheta/dx = (n'/n)*(1+tan(theta)^2); dz/dx=tan(theta).
def ray(angle, ts=TS, eye=EYE, h=H, max_step=0.2):
    def rhs(x,y):
        z,theta=y
        return [np.tan(theta),grad(z,ts,h)/refr(z,ts,h)/(np.cos(theta)**2)]
    def ground(x,y): return y[0]
    ground.terminal=True
    ground.direction=-1
    sol=solve_ivp(rhs,(0,XMAX),(eye,-np.deg2rad(angle)),rtol=2e-9,atol=1e-11,max_step=max_step,events=ground)
    return sol.t,sol.y[0],sol.y[1],len(sol.t_events[0])>0

# Discrete-layer Snell model via conserved n*cos(theta); numerical integration in x.
# At each x step, evaluate index at quantized layer midpoint.
def layer_ray(angle, layers, ztop=2., dx=.05, ts=TS, eye=EYE):
    dz=ztop/layers
    z=eye; theta=-np.deg2rad(angle)
    c=refr(eye,ts)*np.cos(theta)
    xx=[0.]; zz=[z]; hit=False
    for x in np.arange(dx,XMAX+dx,dx):
        zi=np.clip((np.floor(max(z,0)/dz)+.5)*dz,0,ztop)
        n=refr(zi,ts)
        q=1-(c/n)**2
        if q<=0:
            theta=abs(theta)
            # Discrete Snell turning point is approximated at the layer interface.
            z=max(z,dz*np.floor(max(z,0)/dz))
        else:
            theta=np.sign(theta)*np.arccos(np.clip(c/n,-1,1))
        z+=dx*np.tan(theta)
        xx.append(x);zz.append(z)
        if z<=0:hit=True;break
    return np.array(xx),np.array(zz),hit

# Use near-grazing rays launched close to the hot layer to display visible curvature.
fig,axes=plt.subplots(2,2,figsize=(12,8))
for a in [.1,.2,.3,.4]:
    x,z,_,hit=ray(a,eye=.08)
    axes[0,0].plot(x,z,label=f'{a} deg'+(' (road)' if hit else ''))
axes[0,0].set(xlim=(0,150),ylim=(0,.16),title='A. Launch angle (eye = 0.08 m)',xlabel='Distance (m)',ylabel='Height (m)');axes[0,0].legend(fontsize=8)
for dt in [0,10,20,30,50]:
    x,z,_,hit=ray(.2,ts=TA+dt,eye=.08)
    axes[0,1].plot(x,z,label=f'dT={dt} K')
axes[0,1].set(xlim=(0,150),ylim=(0,.16),title='B. Temperature contrast',xlabel='Distance (m)',ylabel='Height (m)');axes[0,1].legend(fontsize=8)

# Error against continuous reference: compare z at common x for a ray within hot layer.
a=.2; eye=.08
xr,zr,_,_=ray(a,eye=eye,max_step=.02)
counts=[20,50,100,200,500,1000,2000]
errors=[]
for count in counts:
    xd,zd,_=layer_ray(a,count,ztop=.2,dx=.02,eye=eye)
    xmax=min(xr[-1],xd[-1],100)
    grid=np.linspace(0,xmax,1001)
    err=np.max(np.abs(np.interp(grid,xd,zd)-np.interp(grid,xr,zr)))
    errors.append(err)
axes[1,0].loglog(counts,errors,'o-');axes[1,0].set(title='C. Layer approximation vs continuous model',xlabel='Number of layers (0 to 0.2 m)',ylabel='Maximum height difference (m)')
for eye in [.05,.1,.3,1.5]:
    x,z,_,hit=ray(.2,eye=eye)
    axes[1,1].plot(x,z,label=f'eye={eye} m')
axes[1,1].set(xlim=(0,500),ylim=(0,1.6),title='D. Observer height',xlabel='Distance (m)',ylabel='Height (m)');axes[1,1].legend(fontsize=8)
for ax in axes.flat: ax.grid(alpha=.25)
fig.tight_layout();fig.savefig('/mnt/data/mirage_results.png',dpi=170)

print('layers, max absolute height discrepancy (m)')
for c,e in zip(counts,errors):print(c, f'{e:.7g}')
print('near-surface n, ambient n:',refr(0),refr(2))
print('critical grazing angle (degrees):',np.rad2deg(np.arccos(refr(0)/refr(2))))
