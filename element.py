import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sol
import matplotlib.pyplot as plt

n = 5; L = 1

def f(x):
    return -1

def make_mesh(n, L):
    '''
    Produkuje mesh rozmiaru n elementów z punktami pośrednimi, na odcinku rozmiaru L.
    '''
    mesh = np.empty((n, 3))
    division = np.linspace(0, L, n*2 + 1)
    for i in range(n):
        mesh[i] = division[2*i:2*i+3]
    return mesh

def assemA(mesh : np.ndarray):
    '''
    Konstruuje macierz sztywności.
    '''
    n = mesh.shape[0]
    A = np.zeros((2*n+1, 2*n+1))
    fi_prim_0 = np.array([-3, 4, -1])
    fi_prim_1 = np.array([1, -4, 3])
    for k in range(0,n):
        K = mesh[k]
        phi_prim_0 = K @ fi_prim_0.T
        phi_prim_1 = K @ fi_prim_1.T
        for i in range(3):
            for j in range(3):
                # wyliczone formuły wcześniej
                A[2*k+i][2*k+j] += 0.5*(fi_prim_0[i]*fi_prim_0[j]/phi_prim_0 + fi_prim_1[i]*fi_prim_1[j]/phi_prim_1)
    A = sp.csr_matrix(A)
    return A

def assemb(mesh : np.ndarray, f : callable):
    n = mesh.shape[0]
    b = np.zeros(2*n+1)
    fi_prim_0 = np.array([-3, 4, -1])
    fi_prim_1 = np.array([1, -4, 3])
    fi_prim_half = np.array([-1, 0, 1])
    for k in range(n):
        K = mesh[k]
        phi_prim_0 = K @ fi_prim_0.T
        phi_prim_1 = K @ fi_prim_1.T
        phi_prim_half = K @ fi_prim_half
        b[2*k] += phi_prim_0*0.5*f(K[0])
        b[2*k+1] += phi_prim_half*f(K[1])
        b[2*k+2] += phi_prim_1*0.5*f(K[2])
    return b

mesh = make_mesh(n, L)
A = assemA(mesh)
b = assemb(mesh, f)

A_hat = A[1:, 1:]

b_hat = b[1:]

b_hat -= b[0]


x = np.zeros(2*n+1)

x[1:] = sol.spsolve(A_hat, b_hat)
