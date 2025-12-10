#%%
import sys
import os
import numpy as np
sys.path.append(os.path.abspath('../CUQIpy-UMBridge'))
from cuqipy_umbridge.server import serve_model
from cuqi.model import PDEModel
from cuqi.geometry import MappedGeometry, Discrete, Continuous1D, Continuous2D
from cuqi.pde import TimeDependentLinearPDE
from matplotlib import pyplot as plt


# %% Create CUQIpy PDE model 
# ----------------------------
def build_grids(L, coarsening_factor, n_grid_c):
    # PDE grid
    n_grid =int(L/coarsening_factor)   # Number of solution nodes
    h = L/(n_grid+1)   # Space step size
    grid = np.linspace(h, L-h, n_grid)
    # Coefficients grid
    h_c = L/(n_grid_c+1) 
    grid_c = np.linspace(0, L, n_grid_c+1, endpoint=True)
    grid_c_fine = np.linspace(0, L, n_grid+1, endpoint=True)
    assert np.isclose(grid_c[-1], L)
    return grid, grid_c, grid_c_fine, h, n_grid

def create_time_steps(h, cfl, tau_max, adaptive):
    """Function to create time steps array. """
    dt_approx = cfl*h**2 # Defining approximate time step size
    n_tau = int(tau_max/dt_approx)+1 # Number of time steps
    tau = np.linspace(0, tau_max, n_tau)
    if adaptive:
        # insert 4 time steps between the first two time steps
        additional_timesteps = np.array(
            [tau[0]+(tau[1]-tau[0])*frac for frac in [0.2, 0.4, 0.6, 0.8]])
        tau = np.concatenate((tau[:1], additional_timesteps, tau[1:]))
    return tau

def create_domain_geometry(grid, inference_type):
    """Function to create domain geometry. """
    _map = lambda x: x**2
    if inference_type == 'constant':
        geometry = MappedGeometry( Discrete(1), map=_map)
    elif inference_type == 'heterogeneous':
        geometry = MappedGeometry( Continuous1D(grid),  map=_map)
    elif inference_type == 'advection_diffusion':
        # advection diffusion map is x^2 except for the last element which is x
        def _map_advection_diffusion(x):
            output = np.zeros_like(x)
            output[:-1] = x[:-1]**2
            output[-1] = x[-1]
            x = output
            return x
        geometry = MappedGeometry( Discrete(len(grid)+1),
                                  map=_map_advection_diffusion)
    return geometry

def create_PDE_form(real_bc_l, real_bc_r,
                    grid, grid_c, grid_c_fine, n_grid, h,
                    times, inference_type, u0=None):
    """Function to create PDE form. """
    ## Initial condition
    if u0 is None:
        u0 = np.zeros(n_grid)
        u0[0] = real_bc_l[0]
        if real_bc_r is not None:
            u0[-1] = real_bc_r[0]
    initial_condition = u0

    if inference_type == 'constant':
        ## Source term (constant diffusion coefficient case)
        def g_const(c, tau_current):
            f_array = np.zeros(n_grid)
            f_array[0] = c/h**2*np.interp(tau_current, times, real_bc_l)
            if real_bc_r is not None:
              f_array[-1] = c/h**2*np.interp(tau_current, times, real_bc_r)
            return f_array
        
        ## Differential operator (constant diffusion coefficient case)
        D_c_const = lambda c: c * ( np.diag(-2*np.ones(n_grid), 0) +
        np.diag(np.ones(n_grid-1), -1) +
        np.diag(np.ones(n_grid-1), 1) ) / h**2
        
        ## PDE form (constant diffusion coefficient case)
        def PDE_form(c, tau_current):
            return (D_c_const(c), g_const(c, tau_current), initial_condition)
        
    elif inference_type == 'heterogeneous':
        ## Source term (varying in space diffusion coefficient case)
        def g_var(c, tau_current):
            f_array = np.zeros(n_grid)
            f_array[0] = c[0]/h**2*np.interp(tau_current, times, real_bc_l)
            if real_bc_r is not None:
              f_array[-1] = c[-1]/h**2*np.interp(tau_current, times, real_bc_r)
            return f_array
        
        ## Differential operator (varying in space diffusion coefficient case)
        Dx = - np.diag(np.ones(n_grid), 0)+ np.diag(np.ones(n_grid-1), 1) 
        vec = np.zeros(n_grid)
        vec[0] = 1
        Dx = np.concatenate([vec.reshape([1, -1]), Dx], axis=0)
        Dx /= h # FD derivative matrix
        
        D_c_var = lambda c: - Dx.T @ np.diag(c) @ Dx
        
        ## PDE form (varying in space diffusion coefficient case)
        def PDE_form(c, t):
            c = np.interp(grid_c_fine, grid_c, c)
            return (D_c_var(c), g_var(c, t), initial_condition)

    elif inference_type == 'advection_diffusion':
        ## Source term (varying in space diffusion coefficient case)
        def g_var(c, tau_current):
            f_array = np.zeros(n_grid)
            u_0_mplus1 = np.interp(tau_current, times, real_bc_l) 
            f_array[0] += u_0_mplus1*c[0]/h**2 + c[-1]*u_0_mplus1/(2*h)
            if real_bc_r is not None:
                u_L_m = np.interp(tau_current, times, real_bc_r)
                f_array[-1] += c[-2]/h**2*u_L_m - c[-1]*u_L_m/(2*h)
            return f_array
        
        ## Differential operator (varying in space diffusion coefficient case)
        Dx = - np.diag(np.ones(n_grid), 0)+ np.diag(np.ones(n_grid-1), 1) 
        vec = np.zeros(n_grid)
        vec[0] = 1
        Dx = np.concatenate([vec.reshape([1, -1]), Dx], axis=0)
        Dx /= h # FD derivative matrix
 
        def DA_a(a):
            if True:
                # centered difference
                DA =  (np.diag(np.ones(n_grid-1), 1) +\
            -np.diag(np.ones(n_grid-1), -1)) * (a/(2*h))
                return DA

        def D_c_var(c):
            Mat = - Dx.T @ np.diag(c) @ Dx 
            return Mat
        
        ## PDE form (varying in space diffusion coefficient case)
        def PDE_form(x, tau_current):
            c = np.interp(grid_c_fine, grid_c, x[:-1])
            return (D_c_var(c) - DA_a(x[-1]), g_var(x, tau_current), initial_condition)   

    return PDE_form


# PDE and coefficients grids
factor_L = 1.4
L = 300*factor_L
coarsening_factor = 5
n_grid_c = 20
grid, grid_c, grid_c_fine, h, n_grid = build_grids(L, coarsening_factor, n_grid_c)
times = np.array([0, 5, 10, 15, 20, 25, 30])*60  # Observation time points in sec
locations = [0, L/4, L/2, 3*L/4, L]  # Observation locations

# Create u0
u0 = None

# Create the PDE time steps array
tau_max = 30*60 # Final time in sec
cfl = 5 # The cfl condition to have a stable solution
         # the method is implicit, we can choose relatively large time steps 
tau = create_time_steps(h, cfl, tau_max, True)

# Create the domain geometry
G_c = create_domain_geometry(grid_c, "heterogeneous")

# Create the PDE form
bc_l = np.array([241, 2488, 4303, 3101, 1809, 1388, 1221]) # Left boundary condition (from data)
bc_r = np.zeros_like(times)  # Right boundary condition function values at time steps

PDE_form = create_PDE_form(bc_l, bc_r,
                           grid, grid_c, grid_c_fine, n_grid, h, times,
                           "heterogeneous",
                           u0=u0)
# Create the CUQIpy PDE object
PDE = TimeDependentLinearPDE(PDE_form,
                             tau,
                             grid_sol=grid,
                             method='backward_euler', 
                             grid_obs=locations,
                             time_obs=times) 

# Create the range geometry
G_cont2D = Continuous2D((locations, times))

# Create the CUQIpy PDE model
A = PDEModel(PDE, range_geometry=G_cont2D, domain_geometry=G_c)

# %% Serve CUQIpy PDE model via UM-Bridge
# ----------------------------
serve_model(A)
