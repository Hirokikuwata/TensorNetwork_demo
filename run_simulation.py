import numpy as np
import os
import sys

try:
    import matplotlib.pyplot as plt
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False
    print("Warning: matplotlib not found. Plotting will be skipped, but data will be saved to CSV.")

from ctmrg_ising import Ising2D_CTMRG
from dmrg_finite import TFIM_FiniteDMRG

def run_ctmrg_comparison():
    print("Running CTMRG Comparison...")
    # Parameters
    chis = [2, 4, 6, 8, 10, 12, 16, 24, 32]
    
    # Critical Ising (Tc approx 2.269)
    T_crit = 2.269185
    # Non-Critical Ising (T=1.5 - Ordered)
    T_noncrit = 1.5
    
    err_crit = []
    err_noncrit = []
    
    print("Non-Critical CTMRG (T=1.5):")
    for chi in chis:
        model = Ising2D_CTMRG(T_noncrit, chi)
        model.run(max_steps=5000, tol=1e-10)
        mag = model.calculate_free_energy()
        mag_ex = model.exact_magnetization()
        err = abs(abs(mag) - mag_ex)
        err_noncrit.append(err)
        print(f"Chi={chi}, M_calc={mag:.6f}, M_exact={mag_ex:.6f}, Err={err:.3e}")
        
    print("Critical CTMRG (T=Tc):")
    for chi in chis:
        model = Ising2D_CTMRG(T_crit, chi)
        model.run(max_steps=5000, tol=1e-10)
        mag = model.calculate_free_energy()
        mag_ex = 0.0 
        err = abs(abs(mag) - mag_ex)
        err_crit.append(err)
        print(f"Chi={chi}, M_calc={mag:.6f}, M_exact={mag_ex:.6f}, Err={err:.3e}")
    
    return chis, err_crit, err_noncrit

def run_dmrg_comparison():
    print("\nRunning Finite DMRG Comparison (TFIM)...")
    # Parameters
    chis = [2, 4, 6, 8, 10, 12, 16, 24, 32]
    L = 200 # Finite size (Increased to see critical scaling)
    
    # Critical TFIM (h=1)
    h_crit = 1.0
    # Non-Critical TFIM (h=0.5)
    h_noncrit = 0.5
    
    err_crit = []
    err_noncrit = []
    
    print(f"Non-Critical Finite DMRG (h=0.5, L={L}):")
    for chi in chis:
        model = TFIM_FiniteDMRG(L, h_noncrit, chi)
        E_calc = model.run(sweeps=6) # Slightly reduced sweeps for speed
        E_ex = model.exact_energy()
        err = abs(E_calc - E_ex)
        err_noncrit.append(err)
        print(f"Chi={chi}, E_calc={E_calc:.6f}, E_ex={E_ex:.6f}, Err={err:.3e}")
        
    print(f"Critical Finite DMRG (h=1.0, L={L}):")
    for chi in chis:
        model = TFIM_FiniteDMRG(L, h_crit, chi)
        E_calc = model.run(sweeps=6)
        E_ex = model.exact_energy()
        err = abs(E_calc - E_ex)
        err_crit.append(err)
        print(f"Chi={chi}, E_calc={E_calc:.6f}, E_ex={E_ex:.6f}, Err={err:.3e}")
        
    return chis, err_crit, err_noncrit

def plot_results(chis, ctm_err_c, ctm_err_nc, dmrg_err_c, dmrg_err_nc):
    if not PLOT_AVAILABLE:
        print("Skipping plot generation.")
        return

    plt.figure(figsize=(12, 5))
    
    # CTMRG Plot
    plt.subplot(1, 2, 1)
    plt.plot(chis, ctm_err_nc, 'o-', label='Non-Critical (T=1.5)')
    plt.plot(chis, ctm_err_c, 's-', label='Critical (T=Tc)')
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel(r'Bond Dimension $\chi$')
    plt.ylabel('Error (Magnetization)')
    plt.title('CTMRG: Classical 2D Ising')
    plt.legend()
    plt.grid(True, which="both", ls="-")
    
    # DMRG Plot
    plt.subplot(1, 2, 2)
    plt.plot(chis, dmrg_err_nc, 'o-', label='Non-Critical (h=0.5)')
    plt.plot(chis, dmrg_err_c, 's-', label='Critical (h=1.0)')
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel(r'Bond Dimension $\chi$')
    plt.ylabel('Error (Ground State Energy)')
    plt.title(r'Finite DMRG (L=200): Quantum 1D TFIM')
    plt.legend()
    plt.grid(True, which="both", ls="-")
    
    plt.tight_layout()
    plt.savefig('error_scaling.png')
    print("Plot saved to error_scaling.png")

if __name__ == "__main__":
    if not os.path.exists("simulation"):
        # Just in case run from parent
        pass
        
    # Run
    # Adjust max chi if too slow
    chis_c, c_err_c, c_err_nc = run_ctmrg_comparison()
    chis_d, d_err_c, d_err_nc = run_dmrg_comparison()
    
    plot_results(chis_c, c_err_c, c_err_nc, d_err_c, d_err_nc)
    
    # Generate CSV for reference
    np.savetxt("results.csv", np.column_stack((chis_c, c_err_c, c_err_nc, d_err_c, d_err_nc)), 
               header="Chi, CTM_Crit, CTM_NonCrit, DMRG_Crit, DMRG_NonCrit", delimiter=",")
