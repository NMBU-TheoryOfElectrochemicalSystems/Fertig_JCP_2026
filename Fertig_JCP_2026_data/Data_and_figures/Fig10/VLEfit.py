import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib.cm as cm


# -----------------------------------------
# Model functions
# -----------------------------------------
def scaling_law(T, Tc, B, beta):
    return B * (1 - T / Tc) ** beta

def rectilinear_diameters(T, rho_c, A, Tc):
    return rho_c + A * (Tc - T)

def quadratic_pressure(T, a0, a1, a2):
    return a0 + a1*T + a2*T*T


# -----------------------------------------
# Fit routine for a SINGLE dataset
# -----------------------------------------
def fit_dataset(T, rho_v, rho_v_err, rho_l, rho_l_err, p_v, p_v_err):

    # ----- Order parameter -----
    delta_rho = rho_l - rho_v
    delta_rho_err = np.sqrt(rho_l_err**2 + rho_v_err**2)

    Tc_guess = max(T) + 0.1
    B_guess  = delta_rho[0]
    beta_guess = 0.325

    popt, pcov = curve_fit(
        scaling_law, T, delta_rho,
        sigma=delta_rho_err, absolute_sigma=True,
        p0=[Tc_guess, B_guess, beta_guess],
        bounds=([max(T), 0, 0],[10.0, 10.0, 1.0])
    )
    Tc_fit, B_fit, beta_fit = popt
    Tc_err, B_err, beta_err = np.sqrt(np.diag(pcov))

    # ----- Rectilinear diameters -----
    rho_avg = 0.5 * (rho_v + rho_l)
    rho_avg_err = 0.5 * np.sqrt(rho_v_err**2 + rho_l_err**2)

    popt_avg, pcov_avg = curve_fit(
        lambda TT, rho_c, A: rectilinear_diameters(TT, rho_c, A, Tc_fit),
        T, rho_avg, sigma=rho_avg_err, absolute_sigma=True,
        p0=[0.3, 0.1]
    )

    rho_c_fit, A_fit = popt_avg
    rho_c_err, A_err = np.sqrt(np.diag(pcov_avg))

    # ----- Pressure fit (quadratic) -----
    p_popt, p_pcov = curve_fit(
        quadratic_pressure, T, p_v,
        sigma=p_v_err, absolute_sigma=True,
        p0=[0.1, 0.1, 0.01]
    )
    a0, a1, a2 = p_popt
    pa0_err, pa1_err, pa2_err = np.sqrt(np.diag(p_pcov))

    # Critical pressure and uncertainty
    p_c_fit = quadratic_pressure(Tc_fit, a0, a1, a2)
    J = np.array([1.0, Tc_fit, Tc_fit**2])    # Jacobian
    p_c_err = np.sqrt(J @ p_pcov @ J.T)

    # ----- Smooth coexistence curve -----
    Ts = np.linspace(T.min(), Tc_fit, 200)
    rho_avg_fit = rectilinear_diameters(Ts, rho_c_fit, A_fit, Tc_fit)
    delta_rho_fit = scaling_law(Ts, Tc_fit, B_fit, beta_fit)
    rho_l_fit = rho_avg_fit + 0.5 * delta_rho_fit
    rho_v_fit = rho_avg_fit - 0.5 * delta_rho_fit

    return {
        "Tc": Tc_fit, "Tc_err": Tc_err,
        "rho_c": rho_c_fit, "rho_c_err": rho_c_err,
        "B": B_fit, "B_err": B_err,
        "beta": beta_fit, "beta_err": beta_err,
        "p_coeffs": p_popt,
        "p_coeffs_err": np.array([pa0_err, pa1_err, pa2_err]),
        "p_c": p_c_fit, "p_c_err": p_c_err,
        "Ts": Ts, "rho_l_fit": rho_l_fit, "rho_v_fit": rho_v_fit
    }


# -----------------------------------------
# Load datasets
# -----------------------------------------
old = np.array([
[0.95, 0.02394365,0.001974002,0.707317,0.005622502,0.01978728,0.0006888959],
[1.00, 0.03439210,0.003896054,0.678662857,0.006780007,0.028617128,0.0013882630],
[1.05, 0.05142869,0.004508562,0.64232,0.007962355,0.041346114,0.0010914762],
[1.10, 0.0718125,0.006630964,0.610098571,0.003381112,0.056082728,0.0016629906],
[1.15, 0.09198593,0.015587282,0.569077142,0.013680097,0.070034457,0.0036856770],
[1.20, 0.12306128,0.017246116,0.520382857,0.010932556,0.088164414,0.0027655328],
[1.25, 0.17058514,0.032237154,0.453185928,0.008957298,0.110572571,0.0030216517],
])

new = np.array([
[1.30, 0.01996279,0.001629999,0.709285625,0.003772162,0.022963912,0.0007715260],
[1.40, 0.03758637,0.003908358,0.668173125,0.005257304,0.04182650,0.0013377836],
[1.50, 0.05597812,0.005959694,0.6197475,0.006472111,0.062403962,0.0021526686],
[1.55, 0.07141962,0.006626565,0.593146875,0.009439111,0.077098925,0.0017467628],
[1.60, 0.09153033,0.013367312,0.565878333,0.010598933,0.094595133,0.0028566218],
[1.65, 0.10304600,0.015563208,0.529790625,0.012652541,0.106646750,0.0036958894],
[1.70, 0.14352000,0.019501756,0.490022625,0.014751372,0.131633125,0.0025282608],
])

third = np.array([
[1.70,0.0040124285,0.0009618083,0.5134957142,0.0019504480,0.0065942571,0.0007926600],
[1.80,0.0078695285,0.0020780278,0.4984587857,0.0014800498,0.0130880428,0.0016270726],
[1.90,0.0096657000,0.0016156187,0.4822138333,0.0030895148,0.0166510444,0.0011906427],
[2.00,0.0147563500,0.0019689402,0.4659881875,0.0038506303,0.0255816500,0.0015906032],
[2.10,0.0207350750,0.0021611031,0.4469365625,0.0063709778,0.0363930875,0.0017017337],
[2.20,0.0294730187,0.0031218138,0.4274723125,0.0046922115,0.0509094875,0.0022885868],
[2.25,0.0357895000,0.0040484722,0.4165526250,0.0038359780,0.0605298125,0.0025479579],
[2.30,0.0423350812,0.0054727413,0.4054634375,0.0042680990,0.0700562875,0.0031973401],
[2.35,0.0529972500,0.0061677331,0.3919647500,0.0059093557,0.0836033750,0.0018380364],
[2.40,0.0608307500,0.0097784475,0.3784388750,0.0096065877,0.0932592125,0.0043132812],
])

datasets = {"Old": old, "New": new, "Third": third}

# -----------------------------------------
# Fit all datasets
# -----------------------------------------
results = {}
for name, arr in datasets.items():
    T = arr[:,0]
    rho_v, rho_v_err = arr[:,1], arr[:,2]
    rho_l, rho_l_err = arr[:,3], arr[:,4]
    p_v, p_v_err   = arr[:,5], arr[:,6]
    results[name] = fit_dataset(T, rho_v, rho_v_err, rho_l, rho_l_err, p_v, p_v_err)


# -----------------------------------------
# Print results with uncertainties
# -----------------------------------------
print("\n==== FITTED CRITICAL PARAMETERS ====\n")
for name, R in results.items():
    print(f"{name}:")
    print(f"  Tc     = {R['Tc']:.5f} ± {R['Tc_err']:.5f}")
    print(f"  rho_c  = {R['rho_c']:.5f} ± {R['rho_c_err']:.5f}")
    print(f"  Pc     = {R['p_c']:.5f} ± {R['p_c_err']:.5f}\n")


# -----------------------------------------
# Plot: first datasets, then fits
# -----------------------------------------
plt.figure(figsize=(5.5,5.5))
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["text.usetex"] = True
plt.xlabel(r'$\rho\sigma^{3}$', fontsize=16)
plt.ylabel(r'$Tk_{\mathrm{B}}/\epsilon$', fontsize=16)
plt.tick_params(axis='both', labelsize=16)

cmap = cm.get_cmap("viridis", 9)
colors = [cmap(0),cmap(4), cmap(7)]

labels = ["FA", "MA", "FS"]

markers = ['s', 'o', 'D']  # square, circle, diamond

for idx, (name, arr) in enumerate(datasets.items()):
    T = arr[:,0]
    rho_v, rho_v_err = arr[:,1], arr[:,2]
    rho_l, rho_l_err = arr[:,3], arr[:,4]

    marker = markers[idx % len(markers)]  # cycle through markers if more than 3 datasets

    # Raw data
    plt.errorbar(rho_l, T, xerr=rho_l_err, fmt=marker, capsize=3, color=colors[idx], label=labels[idx])
    plt.errorbar(rho_v, T, xerr=rho_v_err, fmt=marker, capsize=3, color=colors[idx])

    # Fitted curves
    Ts = results[name]["Ts"]
    plt.plot(results[name]["rho_l_fit"], Ts, color=colors[idx])
    plt.plot(results[name]["rho_v_fit"], Ts, color=colors[idx])

plt.xlim(0.0, 0.75)
plt.yticks([1.0, 1.5, 2.0, 2.5])       # fewer ticks
plt.legend(frameon=False, fontsize=14)
plt.tight_layout()
plt.savefig("VLE.pdf", transparent=True)
plt.show()
