# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 18:30:08 2025

@author: Ye Li
"""

from ngsolve import *
from ngsolve.webgui import Draw
import ngsolve
import numpy as np
import importlib
import matplotlib.pyplot as plt

nf = 5
mesh = Mesh(unit_square.GenerateMesh(maxh=2))
for i in range(nf):
    mesh.Refine()
    
V = VectorH1(mesh,order=3, dirichlet="bottom|right|top|left")
Q = H1(mesh,order=2)
X = V*Q
u,p = X.TrialFunction()
v,q = X.TestFunction()


stokes = InnerProduct(grad(u), grad(v))-div(u)*q-div(v)*p - 1e-10*p*q 
a = BilinearForm(X)
a += stokes*dx
a += (grad(u) * u) * v * dx  #nonlinear term.
a.Assemble()

stokes = InnerProduct(grad(u), grad(v))-div(u)*q-div(v)*p - 1e-10*p*q 
a_linear = BilinearForm(X)
a_linear += stokes*dx
a_linear.Assemble()

# =============================================================================
# uin = CoefficientFunction((sin(2*np.pi*y)*sin(np.pi*x)**2,
#                           -sin(2*np.pi*x)*sin(np.pi*y)**2))
# pin = CoefficientFunction(cos(np.pi*x)*sin(np.pi*y))
# true_sol = GridFunction(X)
# true_sol.components[0].Set(uin)
# true_sol.components[1].Set(pin)
# 
# fc = -uin.Diff(x).Diff(x)-uin.Diff(y).Diff(y)+(pin.Diff(x),pin.Diff(y))+(uin[0]*uin[0].Diff(x)+uin[1]*uin[0].Diff(y),uin[0]*uin[1].Diff(x)+uin[1]*uin[1].Diff(y))
# 
# f = LinearForm(X)   
# f += fc*v*dx
# f.Assemble()
# 
# u = GridFunction(X)
# u.vec[:] = 0
# res = u.vec.CreateVector()
# w = u.vec.CreateVector()
# 
# for it in range(5):
#     print ("Newton iteration", it)
#     a.Apply(u.vec, res)
#     res.data[:] -= f.vec
#     a.AssembleLinearization(u.vec)
#     inv = a.mat.Inverse(X.FreeDofs()) 
#     w.data = inv*res
#     print ("err^2 = ", InnerProduct (w,res))
#     u.vec.data -= w
#     
# mip = mesh(0.2, 0.2)
# print("velocity and pressure at the point is:",u.components[0](mip),u.components[1](mip))
# print("ground truth is:",uin(mip),pin(mip))
# =============================================================================






import generate_f_2d 
from scipy.interpolate import RegularGridInterpolator as RGI

# Nsamples = 2  #function samples
# N_f_dim = 41   #dimension of function f1,f2
# N_m_dim = 41  #dimension of function u,v,p
# l_scale = 0.2 #determine the smooth of f1,f2,u,v,p, [0.2,1]
# f1_data = generate_f_2d.generate(samples=Nsamples,random_dim=N_f_dim, out_dim=N_f_dim,length_scale=l_scale)
# f2_data = generate_f_2d.generate(samples=Nsamples,random_dim=N_f_dim, out_dim=N_f_dim,length_scale=l_scale)
# xx = np.linspace(0,1,N_m_dim)
# yy = np.linspace(0,1,N_m_dim)
# XX,YY = np.meshgrid(xx,yy)
# U_data = np.zeros((Nsamples,N_m_dim,N_m_dim))
# V_data = np.zeros((Nsamples,N_m_dim,N_m_dim))
# P_data = np.zeros((Nsamples,N_m_dim,N_m_dim))

def ngsolve_nonlinear_NS_2d(f1_data, f2_data, l_scale, N_m_dim):
    N_f_dim = f1_data.shape[1]
    N_m_dim = N_m_dim
    Nf = f1_data.shape[0]
    xx = np.linspace(0,1,N_m_dim)
    yy = np.linspace(0,1,N_m_dim)
    XX,YY = np.meshgrid(xx,yy)
    U_data = np.zeros((Nf,N_m_dim,N_m_dim))
    V_data = np.zeros((Nf,N_m_dim,N_m_dim))
    P_data = np.zeros((Nf,N_m_dim,N_m_dim))
    xy = np.zeros((mesh.nv,2))
#     f_data = np.vstack((f1_data,f2_data))
    f_data = np.stack((f1_data, f2_data), axis=1)
    f_data = f_data.reshape(-1, N_f_dim, N_f_dim)
    space = generate_f_2d.GRF(begin=0, end=1, length_scale=l_scale, N=N_f_dim, interp="linear")
    for vv in mesh.vertices:
        xy[vv.nr,:] = vv.point
    for i in range(Nf):
        features = f_data[2*i:2*i+2]
        dd = space.eval_u(features,xy[:,0],xy[:,1])
        f1 = GridFunction(V)
        for vv in mesh.vertices:
            d1,d2=V.GetDofNrs(vv)
            f1.vec.data[d1] = dd[0,vv.nr] ## fx
            f1.vec.data[d2] = dd[1,vv.nr] ## fy
        f = LinearForm(X)   
        f += f1*v*dx
        f.Assemble()
        u = GridFunction(X)
        u.vec[:] = 0
        res = u.vec.CreateVector()
        w = u.vec.CreateVector()
        for it in range(5):
            #print ("Newton iteration", it)
            a.Apply(u.vec, res)
            res.data[:] -= f.vec
            a.AssembleLinearization(u.vec)
            inv = a.mat.Inverse(X.FreeDofs()) 
            w.data = inv*res
            #print ("err^2 = ", InnerProduct (w,res))
            u.vec.data -= w
        for ki in range(N_m_dim):
            for kj in range(N_m_dim):
                mip = mesh(XX[ki,kj],YY[ki,kj])
                U_data[i,ki,kj] = u.components[0](mip)[0]
                V_data[i,ki,kj] = u.components[0](mip)[1]
                P_data[i,ki,kj] = u.components[1](mip)
#         print('The ',i,'-th function solved for nonlinear NS.')
    return U_data,V_data,P_data

# U_linear_data = np.zeros((Nsamples,N_m_dim,N_m_dim))
# V_linear_data = np.zeros((Nsamples,N_m_dim,N_m_dim))
# P_linear_data = np.zeros((Nsamples,N_m_dim,N_m_dim))

def ngsolve_linear_NS_2d(f1_data, f2_data, l_scale, N_m_dim):
    N_f_dim = f1_data.shape[1]
    N_m_dim = N_m_dim
    Nf = f1_data.shape[0]
    xx = np.linspace(0,1,N_m_dim)
    yy = np.linspace(0,1,N_m_dim)
    XX,YY = np.meshgrid(xx,yy)
    U_linear_data = np.zeros((Nf,N_m_dim,N_m_dim))
    V_linear_data = np.zeros((Nf,N_m_dim,N_m_dim))
    P_linear_data = np.zeros((Nf,N_m_dim,N_m_dim))
    Nf = f1_data.shape[0]
    xy = np.zeros((mesh.nv,2))
#     f_data = np.vstack((f1_data,f2_data))
    f_data = np.stack((f1_data, f2_data), axis=1)
    f_data = f_data.reshape(-1, N_f_dim, N_f_dim)
    space = generate_f_2d.GRF(begin=0, end=1, length_scale=l_scale, N=N_f_dim, interp="linear")
    for vv in mesh.vertices:
        xy[vv.nr,:] = vv.point
    for i in range(Nf):
        features = f_data[2*i:2*i+2]
        dd = space.eval_u(features,xy[:,0],xy[:,1])
        f1 = GridFunction(V)
        for vv in mesh.vertices:
            d1,d2=V.GetDofNrs(vv)
            f1.vec.data[d1] = dd[0,vv.nr] ## fx
            f1.vec.data[d2] = dd[1,vv.nr] ## fy
        f = LinearForm(X)   
        f += f1*v*dx
        f.Assemble()
        u = GridFunction(X)
        u.vec[:] = 0
        res = u.vec.CreateVector()
        w = u.vec.CreateVector()
        for it in range(5):
            #print ("Newton iteration", it)
            a_linear.Apply(u.vec, res)
            res.data[:] -= f.vec
            a_linear.AssembleLinearization(u.vec)
            inv = a_linear.mat.Inverse(X.FreeDofs()) 
            w.data = inv*res
            #print ("err^2 = ", InnerProduct (w,res))
            u.vec.data -= w
        for ki in range(N_m_dim):
            for kj in range(N_m_dim):
                mip = mesh(XX[ki,kj],YY[ki,kj])
                U_linear_data[i,ki,kj] = u.components[0](mip)[0]
                V_linear_data[i,ki,kj] = u.components[0](mip)[1]
                P_linear_data[i,ki,kj] = u.components[1](mip)
#         print('The ',i,'-th function solved for linear NS.')
    return U_linear_data,V_linear_data,P_linear_data


# U_data,V_data,P_data = ngsolve_nonlinear_NS_2d(f1_data, f2_data)
# U_linear_data,V_linear_data,P_linear_data = ngsolve_linear_NS_2d(f1_data, f2_data)

# plt.figure(1)
# plt.pcolor(XX, YY, U_data[0], cmap='jet')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('u nonlinear')
# plt.colorbar()
# plt.tight_layout()
# plt.show()

# plt.figure(2)
# plt.pcolor(XX, YY, U_linear_data[0], cmap='jet')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('u linear')
# plt.colorbar()
# plt.tight_layout()
# plt.show()

# plt.figure(3)
# plt.pcolor(XX, YY, P_data[0], cmap='jet')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('p nonlinear')
# plt.colorbar()
# plt.tight_layout()
# plt.show()

# plt.figure(4)
# plt.pcolor(XX, YY, P_linear_data[0], cmap='jet')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('p linear')
# plt.colorbar()
# plt.tight_layout()
# plt.show()
