#! /usr/bin/python3
from math import pi

import numpy as np
na = np.newaxis
import numpy.linalg as la
import scipy.sparse.linalg as spla
from scipy.sparse import csr_matrix, csc_matrix

from matplotlib import cm
import matplotlib.pyplot as plt
import matplotlib.tri as mtri


global_sol = False


def mesh(nx,ny,Lx,Ly):
   i = np.arange(0,nx)[na,:] * np.ones((ny,1), np.int64)
   j = np.arange(0,ny)[:,na] * np.ones((1,nx), np.int64)
   p = np.zeros((2,ny-1,nx-1,3), np.int64)
   q = i+nx*j
   p[:,:,:,0] = q[:-1,:-1]
   p[0,:,:,1] = q[1: ,1: ]
   p[0,:,:,2] = q[1: ,:-1]
   p[1,:,:,1] = q[:-1,1: ]
   p[1,:,:,2] = q[1: ,1: ]
   v = np.concatenate(((Lx/(nx-1)*i)[:,:,na], (Ly/(ny-1)*j)[:,:,na]), axis=2)
   vtx = np.reshape(v, (nx*ny,2))
   elt = np.reshape(p, (2*(nx-1)*(ny-1),3))
   return vtx, elt


def local_mesh(nx,ny,Lx,Ly, j, J):
    """
    Build a local mesh for the given subdomain
    :param nx: global N_x
    :param ny: global N_y
    :param Lx: length of the global mesh in x
    :param Ly: length of the global mesh in y
    :param j:  index of the required subdomain
    :param J:  total number of subdomains
    :return:   vetices of the mesh (global coordinartes), adjeciency list for the vertices
    """
    assert j < J
    assert (ny - 1) % J == 0

    ny = (ny - 1) // J + 1
    Ly_start = Ly / J * j

    vtx, elt = mesh(nx, ny, Lx, Ly)
    vtx[:, 1] = vtx[:, 1] / J + Ly_start

    return vtx, elt


"""
Returns beltj_phys, beltj_artf
beltj_phys edges belonging to the physical boundary
beltj_artf edges belonging to the artificial boundary

Numbering of vertices is local, [0, nx * ny_loc)
"""
def local_boundary(nx, ny_glob, j, J):
    assert j < J
    assert (ny_glob - 1) % J == 0
    ny = (ny_glob - 1) // J + 1

    bottom = np.hstack((np.arange(0, nx - 1, 1)[:, na],
                        np.arange(1, nx, 1)[:, na]))
    top = np.hstack((np.arange(nx * (ny - 1), nx * ny - 1, 1)[:, na],
                     np.arange(nx * (ny - 1) + 1, nx * ny, 1)[:, na]))
    left = np.hstack((np.arange(0, nx * (ny - 1), nx)[:, na],
                      np.arange(nx, nx * ny, nx)[:, na]))
    right = np.hstack((np.arange(nx - 1, nx * (ny - 1), nx)[:, na],
                       np.arange(2 * nx - 1, nx * ny, nx)[:, na]))

    if j == 0:
        beltj_phys = np.vstack((bottom, left, right))
        beltj_artf = top
    elif j == J - 1:
        beltj_phys = np.vstack((left, right, top))
        beltj_artf = bottom
    else:
        beltj_phys = np.vstack((left, right))
        beltj_artf = np.vstack((bottom, top))

    return beltj_phys, beltj_artf


"""
Restriction matrix from global vector x to local vector x_j
"""
def Rj_matrix(nx, ny_glob, j, J):
    assert j < J
    assert (ny_glob - 1) % J == 0
    ny = ny_glob // J + 1

    first_vertex_in_omega_j = nx * (ny - 1) * j
    tot_vertex_in_omega_j = nx * ny

    Rj = np.zeros((tot_vertex_in_omega_j, nx * ny_glob))

    row = 0
    col = first_vertex_in_omega_j
    while row < Rj.shape[0]:
        Rj[row, col] = 1
        col += 1
        row += 1

    return Rj


"""
Maps a local solution to the artificial boundary
"""
def Bj_matrix(nx, ny_glob, j, J, beltj_artf):
    assert (ny_glob - 1) % J == 0
    assert j < J
    ny = ny_glob // J + 1

    # assume local numbering in beltj_artf
    assert np.max(beltj_artf) < nx * ny

    idx_to_keep = set()
    for edge in beltj_artf:
        idx_to_keep.add(edge[0])
        idx_to_keep.add(edge[1])

    indices_in_beltj = len(idx_to_keep)

    Bj = np.zeros((indices_in_beltj, nx * ny))

    row = 0
    for idx in idx_to_keep:
        Bj[row, idx] = 1
        row += 1

    return Bj


"""
Maps from global artificial skeleton to local skeleton
"""
def Cj_matrix(nx, ny_glob, j, J):
    """
    Extract local interface unknowns for subdomain j from global skeleton

    :param nx: number of points in x direction
    :param ny_glob: global number of points in y direction
    :param j: subdomain index (0 to J-1)
    :param J: total number of subdomains
    :return: Cj matrix that extracts local skeleton from global skeleton
    """
    assert 0 <= j < J

    global_size = 2 * nx * (J - 1)

    # Figure out which interfaces this subdomain has
    has_bottom_interface = (j > 0)
    has_top_interface = (j < J - 1)

    num_local_interfaces = has_bottom_interface + has_top_interface
    local_size = num_local_interfaces * nx

    Cj = np.zeros((local_size, global_size))

    local_offset = 0  # Where to write in the local vector

    # Bottom interface (if it exists)
    if has_bottom_interface:
        interface_number = j - 1  # Interface between subdomain (j-1) and j

        # Subdomain j is ABOVE this interface, so we want the "view from above"
        # which is stored in the second half of this interface's global data
        global_start = 2 * interface_number * nx + nx  # Second block

        for i in range(nx):
            Cj[local_offset + i, global_start + i] = 1

        local_offset += nx

    # Top interface (if it exists)
    if has_top_interface:
        interface_number = j  # Interface between subdomain j and (j+1)

        # Subdomain j is BELOW this interface, so we want the "view from below"
        # which is stored in the first half of this interface's global data
        global_start = 2 * interface_number * nx  # First block

        for i in range(nx):
            Cj[local_offset + i, global_start + i] = 1

        local_offset += nx

    return Cj


"""
Return the matrix Aj, defines the problem on the subdomain j
"""
def Aj_matrix(vtxj, eltj, belt_phys_j, wn_k):
    Mj = mass(vtxj, eltj)
    Mbj = mass(vtxj, belt_phys_j)
    Kj = stiffness(vtxj, eltj)
    Aj = Kj - wn_k ** 2 * Mj - 1j * wn_k * Mbj

    return Aj


"""
Return local transmission matrix i.e. local mass matrix scaled by wave number k
"""
def Tj_matrix(vtxj, beltj_artf, Bj, wn_k):
    M_local = mass(vtxj, beltj_artf)
    Tj = wn_k * (Bj @ M_local @ Bj.T)
    return Tj


"""
Return local problem matrix Sj = Aj - i * Bj.T @ Tj @ Bj
"""
def Sj_factorization(Aj, Tj, Bj):
    Sj = Aj - 1j * (Bj.T @ Tj @ Bj)
    Sj_fact = spla.splu(csc_matrix(Sj))

    return Sj_fact


"""
Assemble the local part of the vector RHS bj
"""
def bj_vector(vtxj, eltj, ps, wn_k):
    Mj = mass(vtxj, eltj)
    bj = Mj @ point_source(ps, wn_k)(vtxj)
    return bj


"""
Return the linear operator that simulates the application of S to a global vector x of interface unknowns
"""
def S_operator(Sj_fact, Bj, Tj, Cj, nx, J):
    vector_size = 2 * nx * (J - 1) # size of the vector of interface unknowns

    def matvec(x):
        x_loc = Cj @ x

        tmp = Bj.T @ Tj @ x_loc
        tmp_sol = Sj_fact.solve(tmp)

        res_loc = x_loc + 2j * (Bj @ tmp_sol)

        return Cj.T @ res_loc

    return spla.LinearOperator((vector_size, vector_size), matvec=matvec)


def S_operator_global(nx, J, Bj_list, Tj_list, Cj_list, Sj_fact_list):
    vector_size = 2 * nx * (J - 1)  # Each interface seen from both sides

    def matvec(x):
        result = np.zeros_like(x, dtype=np.complex128)

        for j in range(J):
            x_local_interface = Cj_list[j] @ x
            x_local_full = Bj_list[j].T @ Tj_list[j] @ x_local_interface

            y = Sj_fact_list[j].solve(x_local_full)
            y_interface = 2j * Bj_list[j] @ y
            result += Cj_list[j].T @ y_interface

        return result + x

    return spla.LinearOperator((vector_size, vector_size), matvec=matvec)


"""
Apply the Pi operator that exchanges information between neighboring subdomains
For horizontal slab decomposition, this simply swaps values at shared interfaces
"""
def Pi_operator_with_swap(nx, J):
    """
    Each interface stores values from both neighboring subdomains
    """
    vector_size = 2 * nx * (J - 1)  # Each interface seen from both sides

    def matvec(x):
        result = np.zeros_like(x)

        for interface_idx in range(J - 1):
            # Each interface has 2*nx values (nx from each side)
            idx1_start = 2 * interface_idx * nx
            idx1_end = idx1_start + nx
            idx2_start = idx1_end
            idx2_end = idx2_start + nx

            # Swap the two halves
            result[idx1_start:idx1_end] = x[idx2_start:idx2_end]
            result[idx2_start:idx2_end] = x[idx1_start:idx1_end]

        return result

    return spla.LinearOperator((vector_size, vector_size), matvec=matvec)


def g_vector(Sj_fact, Bj, Cj, bj, pi_operator):
    tmp_sol = Sj_fact.solve(bj)
    sigma_j_sol = Bj @ tmp_sol

    sigma_sol = Cj.T @ sigma_j_sol

    return -2j * pi_operator.matvec(sigma_sol)


"""
This function is called by a single process and requires the local matrices of all subdomains
"""
def g_vector_global(Sj_fact, Bj, Cj, bj, pi_operator, J):

    g = None

    for j in range(J):
        tmp = Sj_fact[j].solve(bj[j])
        tmp = Bj[j] @ tmp

        if g is None:
            g = tmp
        else:
            g = np.hstack((g, tmp))

    g = pi_operator.matvec(g)

    return - 2j * g


def from_pp_to_uu(Sj_fact, Bj, Cj, Tj, bj, pp, J):
    uu = None

    for j in range(J):
        l_u = Sj_fact[j].solve(Bj[j].T @ Tj[j] @ (Cj[j] @ pp) + bj[j])

        if uu is None:
            uu = l_u
        else:
            uu = np.hstack((uu, l_u))

    return uu


def fixed_point_global(omega, pp_0, gg, pi_op, ss_op, max_it=1000, tol=1e-6):

    pp = pp_0

    res_hist = []
    res = tol * 2
    it = 0
    while res > tol and it < max_it:
        dist = (gg - pp - pi_op.matvec(ss_op.matvec(pp)))
        pp = pp + omega * dist

        res = np.linalg.norm(dist)
        res_hist.append(res)
        it += 1

    return pp, res_hist


def boundary(nx, ny):
    bottom = np.hstack((np.arange(0,nx-1,1)[:,na],
                        np.arange(1,nx,1)[:,na]))
    top    = np.hstack((np.arange(nx*(ny-1),nx*ny-1,1)[:,na],
                        np.arange(nx*(ny-1)+1,nx*ny,1)[:,na]))
    left   = np.hstack((np.arange(0,nx*(ny-1),nx)[:,na],
                        np.arange(nx,nx*ny,nx)[:,na]))
    right  = np.hstack((np.arange(nx-1,nx*(ny-1),nx)[:,na],
                        np.arange(2*nx-1,nx*ny,nx)[:,na]))
    return np.vstack((bottom, top, left, right))

def get_area(vtx, elt):
    d = np.size(elt, 1)
    if d == 2:
        e = vtx[elt[:, 1], :] - vtx[elt[:, 0], :]
        areas = la.norm(e, axis=1)
    else:
        e1 = vtx[elt[:, 1], :] - vtx[elt[:, 0], :]
        e2 = vtx[elt[:, 2], :] - vtx[elt[:, 0], :]
        areas = 0.5 * np.abs(e1[:,0] * e2[:,1] - e1[:,1] * e2[:,0])
    return areas

def mass(vtx, elt):
    nv = np.size(vtx, 0)
    d = np.size(elt, 1)
    areas = get_area(vtx, elt)
    M = csr_matrix((nv, nv), dtype=np.float64)
    for j in range(d):
        for k in range(d):
           row = elt[:,j]
           col = elt[:,k]
           val = areas * (1 + (j == k)) / (d*(d+1))
           M += csr_matrix((val, (row, col)), shape=(nv, nv))
    return M

def stiffness(vtx, elt):
    nv = np.size(vtx, 0)
    d = np.size(elt, 1)
    areas = get_area(vtx, elt)
    ne, d = np.shape(elt)
    E = np.empty((ne, d, d-1), dtype=np.float64)
    E[:,0,:] = 0.5 * (vtx[elt[:,1],0:2] - vtx[elt[:,2],0:2])
    E[:,1,:] = 0.5 * (vtx[elt[:,2],0:2] - vtx[elt[:,0],0:2])
    E[:,2,:] = 0.5 * (vtx[elt[:,0],0:2] - vtx[elt[:,1],0:2])
    K = csr_matrix((nv, nv), dtype=np.float64)
    for j in range(d):
        for k in range(d):
           row = elt[:,j]
           col = elt[:,k]
           val = np.sum(E[:,j,:] * E[:,k,:], axis=1) / areas
           K += csr_matrix((val, (row, col)), shape=(nv, nv))
    return K

def point_source(sp, k):
    def ps(x):
        v = np.zeros(np.size(x,0), float)
        for s in sp:
            v += s[2]*np.exp(-10*(k/(2.0*pi))**2 * la.norm(x - s[na,0:2], axis=1)**2)
        return v
    return ps 

def plot_mesh(vtx, elt, val=None, **kwargs):
    trig = mtri.Triangulation(vtx[:,0], vtx[:,1], elt)
    if val is None:
        plt.triplot(trig, **kwargs)
    else:
        plt.tripcolor(trig, val,
                      shading='gouraud',
                      cmap=cm.jet, **kwargs)
    plt.axis('equal')



# Problem parameters
np.random.seed(3434)
Lx = 1  # Length in x direction
Ly = 2  # Length in y direction
subdiv_per_unit_length = 32
nx = 1 + Lx * subdiv_per_unit_length  # Number of points in x direction
ny = 1 + Ly * subdiv_per_unit_length  # Number of points in y direction
k = 16  # Wavenumber of the problem
ns = 8  # Number of point sources + random position and weight below
sp = [np.random.rand(3) * [Lx, Ly, 50.0] for _ in np.arange(ns)]
J = 4   # number of subdomains

# Fixed point relaxation parameter
omega = 0.6969

# Mesh assembly
g_vtx, g_elt = mesh(nx, ny, Lx, Ly)
g_belt = boundary(nx, ny)


if global_sol:
    # Mass(Omega), Mass(dOmega), Stifness(Omega)
    g_M = mass(g_vtx, g_elt)
    g_Mb = mass(g_vtx, g_belt)
    g_K = stiffness(g_vtx, g_elt)

    # System assembly
    g_A = g_K - k ** 2 * g_M - 1j * k * g_Mb    # matrix of linear system
    g_b = g_M @ point_source(sp, k)(g_vtx)      # linear system RHS (source term)
    g_x = spla.spsolve(g_A, g_b)                # solution of linear system via direct solver

    # GMRES
    residuals = []                              # storage of GMRES residual history


    def callback(x):
        residuals.append(x)


    g_y, _ = spla.gmres(g_A, g_b, rtol=1e-12, callback=callback, callback_type='pr_norm', maxiter=200)
    print("Total number of GMRES iterations = ", len(residuals))
    print("Direct vs GMRES error            = ", la.norm(g_y - g_x))

    # Plots
    plot_mesh(g_vtx, g_elt)
    plt.show()
    plot_mesh(g_vtx, g_elt, np.real(g_x))
    plt.colorbar()
    plt.show()
    plot_mesh(g_vtx, g_elt, np.abs(g_x))
    plt.colorbar()
    plt.show()
    plt.semilogy(residuals)
    plt.show()

else:
    Aj = []         # List of local problem matrices
    bj = []         # List of local problem rhs
    Bj = []         # List of artificial boundaries matrices
    Tj = []         # List of transmission matrices
    Cj = []         # List of Cj matrices
    Rj = []         # List of restriction matrices
    Sj_fact = []    # List of problem fact

    R = None        # Full matrix of restrictions

    for j in range(J):
        # Local mesh
        l_vtx, l_elt = local_mesh(nx, ny, Lx, Ly, j, J)
        l_phis, l_art = local_boundary(nx, ny, j, J)

        l_A = Aj_matrix(l_vtx, l_elt, l_phis, k)
        Aj.append(l_A)

        l_B = Bj_matrix(nx, ny, j, J, l_art)
        Bj.append(l_B)

        Cj.append(Cj_matrix(nx, ny, j, J))

        l_R = Rj_matrix(nx, ny, j, J)
        Rj.append(l_R)

        l_T = Tj_matrix(l_vtx, l_art, l_B, k)
        Tj.append(l_T)

        bj.append(bj_vector(l_vtx, l_elt, sp, k))

        l_S_fact = Sj_factorization(l_A, l_T, l_B)
        Sj_fact.append(l_S_fact)


        # Compute local restriction matrix
        if R is None:
            R = l_R.T
        else:
            R = np.hstack((R, l_R.T))

    # Compute R matrix as defined in paper
    R = R.T

    pi_op = Pi_operator_with_swap(nx, J)
    gg = g_vector_global(Sj_fact, Bj, Cj, bj, pi_op, J)

    ss_op = S_operator_global(nx, J, Bj, Tj, Cj, Sj_fact)
    pp_0 = 0.6969 * np.ones_like(gg)
    pp_n, res_hist_fixed_point = fixed_point_global(omega, pp_0, gg, pi_op, ss_op, max_it=5000)

    uu = from_pp_to_uu(Sj_fact, Bj, Cj, Tj, bj, pp_n, J)

    Rt_uu = R.T @ uu
    d = np.sum(R * R, axis=0)  # diagonal of R.T @ R
    u = Rt_uu / d  # elementwise division

    plt.semilogy(res_hist_fixed_point)
    plt.show()

    plot_mesh(g_vtx, g_elt, np.real(u))
    plt.colorbar()
    plt.show()
    plot_mesh(g_vtx, g_elt, np.abs(u))
    plt.colorbar()
    plt.show()

    def I_PI_S_op(nx, J, pi_operator, ss_operator):
        vector_size = 2 * nx * (J - 1)
        def matvec(x):
            return x + pi_operator.matvec(ss_operator.matvec(x))
        return spla.LinearOperator((vector_size, vector_size), matvec=matvec)

    system_op = I_PI_S_op(nx, J, pi_op, ss_op)
    res_hist_gmres = []
    def callback(x):
        res_hist_gmres.append(x)
    pp, _ = spla.gmres(system_op, gg, atol=1e-8, restart=50, maxiter=500, callback=callback, callback_type='pr_norm')

    print(len(res_hist_gmres))
    plt.semilogy(res_hist_gmres)
    plt.show()

    uu = from_pp_to_uu(Sj_fact, Bj, Cj, Tj, bj, pp, J)

    Rt_uu = R.T @ uu
    d = np.sum(R * R, axis=0)   # diagonal of R.T @ R
    u = Rt_uu / d               # elementwise division

    # Visualize solution
    plot_mesh(g_vtx, g_elt, np.real(u))
    plt.colorbar()
    plt.show()
    plot_mesh(g_vtx, g_elt, np.abs(u))
    plt.colorbar()
    plt.show()