import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import interpolate
from sklearn import gaussian_process as gp

# 参数设置
# Nd = 1  # Nd为函数个数
L = 1.0  # 空间长度
T = 1.0  # 时间长度
# Nx = 100  # 空间网格数
# Nt = 1000  # 时间步数，注意Nt一定要远大于Nx
# nu1 = 0.01  # 粘性系数
# nu2 = 1.0  # 反应系数
# dx = L / Nx
# dt = T / Nt
# x = np.linspace(0, L, Nx+1)

# f.shape=(Nd,Nt+1,Nx+1) 用generate_data_2d中函数生成时，注意第三维下采样以保证Nt远大于Nx
# u_t = nu1*u_xx + nu2*u^2 + f，初边值为0，称为Reaction-Diffusion方程
def FD_RD_nonlinear(f,Nd, Nt, Nx, nu1 = 0.01, nu2 = 1.0):
    # 初始条件   
    dx = L / Nx
    dt = T / Nt
    u = np.zeros((Nd,Nt+1,Nx+1))  
    for k in range(Nd):
        # 时间迭代
        for n in range(Nt):
            un = u[k,n]
            u_new = np.zeros(Nx+1)
            for j in range(1, Nx):
                reac = nu2 * un[j]**2
                diff = nu1 * (un[j+1] - 2*un[j] + un[j-1]) / (dx**2)
                u_new[j] = un[j] + dt * reac + dt * diff + dt * f[k, n, j]
            # 更新边界条件
            u_new[0] = u_new[-1] = 0  # 例如固定边界条件
            u[k,n+1] = u_new
    return u


# f.shape=(Nd,Nt+1,Nx+1) 
# u_t = nu1*u_xx + f，初边值为0，称为heat equation
def FD_RD_linear(f, Nd, Nt, Nx, nu1 = 0.01):
    # 初始条件  
    dx = L / Nx
    dt = T / Nt
    u = np.zeros((Nd,Nt+1,Nx+1))  
    for k in range(Nd):
        # 时间迭代
        for n in range(Nt):
            un = u[k,n]
            u_new = np.zeros(Nx+1)
            for j in range(1, Nx):
                diff = nu1 * (un[j+1] - 2*un[j] + un[j-1]) / (dx**2)
                u_new[j] = un[j] + dt * diff + dt * f[k, n, j]
            # 更新边界条件
            u_new[0] = u_new[-1] = 0  # 例如固定边界条件
            u[k,n+1] = u_new
    return u


def vec_to_grid(x, N):  # 返回size为(N,N)的数组
    res = np.zeros((N, N))
    if N ** 2 == x.shape[0]:
        for i in range(N):
            res[i] = x[i * N:(i + 1) * N].T
    elif N ** 2 > x.shape[0]:
        for i in range(1, N - 1):
            res[i, 1:-1] = x[(i - 1) * (N - 2):i * (N - 2)].T
    else:
        for i in range(N):
            res[i] = x[(i + 1) * (N + 2) + 1:(i + 2) * (N + 2) - 1].T
    return res

def generate(samples=10, begin=0, end=1, random_dim=11, Nt=100, Nx=20, length_scale=1, interp="cubic", A=0):
    space = GRF(begin, end, length_scale=length_scale, N=random_dim, interp=interp)
    features = space.random(samples, A)  # 生成 GRF 特征
    features = np.array([vec_to_grid(y, N=random_dim) for y in features])  # 变成 (samples, random_dim, random_dim)
    
    t_grid = np.linspace(begin, end, Nt)  # 时间维度
    x_grid = np.linspace(begin, end, Nx)  # 空间维度
    
    x_data = space.eval_u(features, t_grid, x_grid)  # 计算插值
    return x_data  # (samples, Nt, Nx)

class GRF(object):
    def __init__(self, begin=0, end=1, length_scale=1, N=1000, interp="cubic"):
        self.N = N
        self.interp = interp
        self.x = np.linspace(begin, end, num=N)
        self.z = np.zeros((self.N ** 2, 2))
        for j in range(self.N):
            for i in range(self.N):
                self.z[j * self.N + i] = [self.x[i], self.x[j]]
        self.K = np.exp(-0.5 * self.distance_matrix(self.z, length_scale))
        self.L = np.linalg.cholesky(self.K + 1e-12 * np.eye(self.N ** 2))  # 计算协方差矩阵的 Cholesky 分解

    def distance_matrix(self, x, length_scale):
        n = x.shape[0]
        grid = np.zeros((n, n))
        for i in range(n):
            for j in range(i):
                grid[i][j] = ((x[i][0] - x[j][0]) ** 2 + (x[i][1] - x[j][1]) ** 2) / length_scale ** 2
                grid[j][i] = grid[i][j]
        return grid

    def random(self, n, A):
        u = np.random.randn(self.N ** 2, n)
        return np.dot(self.L, u).T + A

    def eval_u(self, ys, t, x):
        res = np.zeros((ys.shape[0], t.shape[0], x.shape[0]))  # (samples, Nt, Nx)
        for i in range(ys.shape[0]):  # 遍历每个样本
            f_interp = interpolate.RectBivariateSpline(self.x, self.x, ys[i], kx=3, ky=3)  # 2D 样条插值
            res[i] = f_interp(t, x)
        return res
