#! /usr/bin/python3
from mpi4py import MPI
import os

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

from math import pi

import numpy as np
na = np.newaxis
import numpy.linalg as la
import scipy.sparse.linalg as spla
from scipy.sparse import csr_matrix, csc_matrix

from matplotlib import cm
import matplotlib.pyplot as plt
import matplotlib.tri as mtri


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

    idx_to_keep = np.unique(beltj_artf)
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
def S_operator_parallel(nx, J, Bj, Tj, Sj_fact):
    if j == 0 or j == J - 1:
        local_vector_size = nx
    else:
        local_vector_size = nx * 2

    def matvec(x):

        sys_rhs_j = Bj.T @ Tj @ x
        res = Sj_fact.solve(sys_rhs_j)

        return x + 2j * Bj @ res

    return spla.LinearOperator((local_vector_size, local_vector_size), matvec=matvec)


"""
Apply the Pi operator that exchanges information between neighboring subdomains
For horizontal slab decomposition, this simply swaps values at shared interfaces
"""
def Pi_operator_parallel(nx, Cj, J):
    if j == 0 or j == J-1:
        local_vector_size = nx
    else:
        local_vector_size = nx * 2

    global_vector_size = 2 * nx * (J - 1)

    def matvec(xj):
        PI_xj = np.zeros_like(xj, dtype=np.complex128)

        #bottom swap (with rank-1)
        if rank > 0:
            # my bottom interface is at index [0:nx]
            bottom = xj[0:nx]
            neighbor_below = rank - 1
            recv_buffer = np.zeros(nx, dtype=np.complex128)

            # 1 for top->bottom, 2 for bottom->top
            comm.Sendrecv(
                sendbuf=bottom,dest=neighbor_below,sendtag=1,
                recvbuf=recv_buffer, source=neighbor_below, recvtag=2,)
            PI_xj[0:nx] = recv_buffer

        #top swap (with rank+1)
        if rank < size - 1:
            # If I have a bottom, my top starts at nx
            start_idx = nx if rank > 0 else 0
            top = xj[start_idx : start_idx + nx]
            neighbor_above = rank + 1
            recv_buffer = np.zeros(nx, dtype=np.complex128)

            comm.Sendrecv(
                sendbuf=top,dest=neighbor_above,sendtag=2,
                recvbuf=recv_buffer,source=neighbor_above,recvtag=1,)
            PI_xj[start_idx : start_idx + nx] = recv_buffer

        return PI_xj

    return spla.LinearOperator((local_vector_size, local_vector_size), matvec=matvec)


"""
This function is called by a single process and requires the local matrices of all subdomains
"""
def g_vector_parallel(Sj_fact, Bj, bj, pi_operator):

    tmp = Sj_fact.solve(bj)
    tmp = Bj @ tmp

    gj = pi_operator.matvec(tmp)

    return - 2j * gj


def from_pj_to_uj(Sj_fact, Bj, Tj, bj, pj):
    uj = Sj_fact.solve(Bj.T @ Tj @ pj + bj)
    return uj


def fixed_point_parallel(omega, pj_0, gj, pi_op, ss_op, max_it=5000, tol=1e-12, check_every=150):
    pj = pj_0.copy()
    it = 0
    converged = False
    res_hist = []

    while it < max_it and not converged:
        # Fixed-point update
        dist = gj - pj - pi_op.matvec(ss_op.matvec(pj))
        pj += omega * dist
        it += 1

        # Periodic convergence check
        if it % check_every == 0:
            # Local contribution to residual (for complex valued vector)
            local_res_sq = np.vdot(dist, dist).real
            assert np.vdot(dist, dist).imag < 1e-12     # make sure the complex part is 0

            # Reduce to rank 0
            global_res_sq = comm.reduce(
                local_res_sq, op=MPI.SUM, root=0,
            )

            if rank == 0:
                global_res = np.sqrt(global_res_sq)
                res_hist += ([global_res] * check_every)
                converged = global_res <= tol
            else:
                converged = None

            # Broadcast termination flag
            converged = comm.bcast(converged, root=0)

    return pj, res_hist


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

def plot_mesh(vtx, elt, val=None, title=None, xlabel=None, ylabel=None, filename=None, **kwargs):
    """
    Plot mesh with optional colormap and save to file.
    
    :param vtx: vertices
    :param elt: elements
    :param val: values to plot (if None, just plot mesh)
    :param title: title of the plot
    :param xlabel: label for x-axis
    :param ylabel: label for y-axis
    :param filename: filename to save (without extension), saved in plots/ folder
    :param kwargs: additional arguments passed to triplot/tripcolor
    """
    trig = mtri.Triangulation(vtx[:,0], vtx[:,1], elt)
    if val is None:
        plt.triplot(trig, **kwargs)
    else:
        plt.tripcolor(trig, val,
                      shading='gouraud',
                      cmap=cm.jet, **kwargs)
    plt.axis('equal')
    
    if title is not None:
        plt.title(title)
    if xlabel is not None:
        plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)
    
    if filename is not None:
        os.makedirs('plots', exist_ok=True)
        filepath = f'plots/{filename}.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_residuals(residuals, title=None, xlabel=None, ylabel=None, filename=None, **kwargs):
    """
    Plot residuals on a semilogy scale and save to file.
    
    :param residuals: array of residual values
    :param title: title of the plot
    :param xlabel: label for x-axis
    :param ylabel: label for y-axis
    :param filename: filename to save (without extension), saved in plots/ folder
    :param kwargs: additional arguments passed to semilogy
    """
    plt.semilogy(residuals, **kwargs)
    
    if title is not None:
        plt.title(title)
    if xlabel is not None:
        plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)
    else:
        plt.ylabel('Residual Norm')
    
    if filename is not None:
        os.makedirs('plots', exist_ok=True)
        filepath = f'plots/{filename}.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


# Problem parameters
np.random.seed(6969)
Lx = 1  # Length in x direction
Ly = 2  # Length in y direction
subdiv_per_unit_length = 64

nx = 1 + Lx * subdiv_per_unit_length  # Number of points in x direction
ny = 1 + Ly * subdiv_per_unit_length  # Number of points in y direction
k = 16  # Wavenumber of the problem
ns = 8  # Number of point sources + random position and weight below
sp = [np.random.rand(3) * [Lx, Ly, 50.0] for _ in np.arange(ns)]
J = size   # number of subdomains
j = rank

assert (ny - 1) % J == 0

# Fixed point relaxation parameter
omega = 0.6969

# Mesh assembly
if rank == 0:
    g_vtx, g_elt = mesh(nx, ny, Lx, Ly)
    g_belt = boundary(nx, ny)
else:
    g_vtx = None
    g_elt = None
    g_belt = None

# Local mesh
l_vtx, l_elt = local_mesh(nx, ny, Lx, Ly, j, J)
l_phis, l_art = local_boundary(nx, ny, j, J)

Aj = Aj_matrix(l_vtx, l_elt, l_phis, k)
Bj = Bj_matrix(nx, ny, j, J, l_art)
Cj = Cj_matrix(nx, ny, j, J)
Tj = Tj_matrix(l_vtx, l_art, Bj, k)
bj = bj_vector(l_vtx, l_elt, sp, k)
Sj_fact = Sj_factorization(Aj, Tj, Bj)

pi_op = Pi_operator_parallel(nx, Cj, J)
gj = g_vector_parallel(Sj_fact, Bj, bj, pi_op)
ss_op = S_operator_parallel(nx, J, Bj, Tj, Sj_fact)

pj_0 = 0.6969 * np.ones_like(gj)

pj_n, res_hist_fixed_point = fixed_point_parallel(omega, pj_0, gj, pi_op, ss_op, max_it=5000, tol=1e-6, check_every=1)
uj = from_pj_to_uj(Sj_fact, Bj, Tj, bj, pj_n)

# gather uj on rank 0
local_n = uj.size
counts = comm.gather(local_n, root=0)

if rank == 0:
    counts = np.array(counts)
    displs = np.zeros(len(counts), dtype=int)
    displs[1:] = np.cumsum(counts[:-1])
    uu = np.empty(np.sum(counts), dtype=uj.dtype)
else:
    uu = None
    displs = None
    counts = None

comm.Gatherv(
    uj,
    (uu, counts, displs, MPI.COMPLEX16),
    root=0
)

# Turn uu in u = (R.T @ R)^-1 @ R.T @ uu
if rank == 0:
    R = None

    # generate all restriction matrices
    for i in range(J):

        if R is None:
            R = Rj_matrix(nx, ny, i, J).T
        else:
            R = np.hstack((R, Rj_matrix(nx, ny, i, J).T))
    R = R.T

    Rt_uu = R.T @ uu
    d = np.sum(R * R, axis=0)  # diagonal of R.T @ R
    u = Rt_uu / d

plot = True
if rank == 0:
    print(f"Fixed point method iterations: {len(res_hist_fixed_point)}")
    print(f"Final residual: {res_hist_fixed_point[-1]}")

    if not plot:
        exit()

    plot_residuals(res_hist_fixed_point, title=f'Fixed Point Convergence - DD - MPI - N {size}', xlabel='Iteration', ylabel='Residual Norm', filename='MPI_DD_fixed_point_residuals')
    plot_mesh(g_vtx, g_elt, np.real(u), title=f'Fixed Point Solution - Real Part - DD - MPI - N {size}', xlabel='x', ylabel='y', filename='MPI_DD_fixed_point_u_real')
    plot_mesh(g_vtx, g_elt, np.abs(u), title=f'Fixed Point Solution - Magnitude - DD - MPI - N {size}', xlabel='x', ylabel='y', filename='MPI_DD_fixed_point_u_abs')