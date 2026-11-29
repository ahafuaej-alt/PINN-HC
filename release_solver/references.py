"""Sphere initial condition and radial reference, including the center limit."""
import numpy as np

def sphere_initial(r,R):
    return np.sinc(np.asarray(r,dtype=float)/R)

def sphere_transient(r,t,R=.5,a=.5,q=1.,initial_eigenmode=True,modes=150):
    r,t=np.broadcast_arrays(np.asarray(r,float),np.asarray(t,float)); n=np.arange(1,modes+1); k=n*np.pi/R; lam=a*k*k
    bn=2*q*R*(-1.)**(n+1)/(n*np.pi)
    tr=bn/lam*(-np.expm1(-t[...,None]*lam))
    if initial_eigenmode: tr[...,0]+=R/np.pi*np.exp(-t*lam[0])
    return np.sum(tr*np.sinc(r[...,None]*n/R)*k,axis=-1)

def radial_temperature(v,r):
    """Recover u=v/r; centered limit via 2nd-order forward derivative at r=0."""
    v,r=np.asarray(v,float),np.asarray(r,float)
    if v.shape!=r.shape or r.ndim!=1 or len(r)<3 or r[0]!=0 or not np.allclose(np.diff(r),r[1]): raise ValueError('Uniform radial grid including zero required')
    u=np.empty_like(v);u[1:]=v[1:]/r[1:];u[0]=(-3*v[0]+4*v[1]-v[2])/(2*r[1]);return u
