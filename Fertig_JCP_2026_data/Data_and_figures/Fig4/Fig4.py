import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumtrapz
import matplotlib.cm as cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset


# --- PARAMETERS ---
n_blocks = 6
n_lines_per_block = 868
skip_header = 3
use_blocks = range(1, 5)  # average blocks 2–6 (0-based indexing)
skip_first_line_in_block = True

# Define your simulation folders
folders = [
    "zeta_0_01",
    "zeta_0_10",
    "zeta_0_20",
    "zeta_0_30",
    "zeta_0_50",
    "zeta_0_70"
]

results = {}

def read_and_average(filename):
    """
    Robustly read block-structured data (6 blocks × 868 lines)
    and average blocks 2–6 (lines 2–868 per block).
    Uses columns 2 and 4 if available.
    """
    data_raw = []
    with open(filename) as f:
        for i, line in enumerate(f):
            if i < skip_header:
                continue  # skip the first 3 header lines
            parts = line.split()
            if len(parts) < 2:
                continue  # skip empty/broken lines
            try:
                # column 2 = z (index 1)
                z = float(parts[1])
                # column 4 = value (index 3) if it exists, else last column
                val = float(parts[3]) if len(parts) > 3 else float(parts[-1])
                data_raw.append([z, val])
            except ValueError:
                # skip any non-numeric or malformed line
                continue

    data = np.array(data_raw)
    total_lines = n_blocks * n_lines_per_block
    if len(data) < total_lines:
        print(f"Warning: {filename} shorter than expected ({len(data)} < {total_lines})")

    block_arrays = []
    for i in range(n_blocks):
        start = i * n_lines_per_block
        end = (i + 1) * n_lines_per_block
        block = data[start:end]
        if len(block) == 0:
            continue
        if skip_first_line_in_block:
            block = block[1:]
        block_arrays.append(block)

    # Average over blocks 2–6 → indices 1–5
    selected_blocks = [block_arrays[i] for i in use_blocks if i < len(block_arrays)]
    avg_blocks = np.mean(selected_blocks, axis=0)
    z = avg_blocks[:, 0]-3.604
    val = avg_blocks[:, 1]
    return z, val

for folder in folders:
    # Load and average charge and density
    z, chg = read_and_average(f"{folder}/all_charge_profile.dat")
    _, rho = read_and_average(f"{folder}/all_density_profile.dat")
    
    chg = chg/(0.03*12.416**2)
    # Integrations
    E = cumtrapz(chg, z, initial=0)
    phi = -cumtrapz(E, z, initial=0)

    # Region statistics
    mask = (z >= 12) & (z <= 24)
    phi_sub = phi[mask]
    rho_sub = rho[mask]
    phi_avg = np.mean(phi_sub)
    phi_std = np.std(phi_sub)
    rho_avg = np.mean(rho_sub)

    # Shifted rho
    rho_shifted = rho - rho_avg

    # Zero crossing (first sign change)
    zero_cross_index = np.where(np.diff(np.sign(rho_shifted)))[0][0]
    z0, z1 = z[zero_cross_index], z[zero_cross_index + 1]
    rho0, rho1 = rho_shifted[zero_cross_index], rho_shifted[zero_cross_index + 1]

    # Linear interpolation of zero crossing
    z_interp = z0 - rho0 * (z1 - z0) / (rho1 - rho0)

    # Trim and integrate shifted density
    z_trimmed = np.insert(z[zero_cross_index + 1:], 0, z_interp)
    rho_trimmed = np.insert(rho_shifted[zero_cross_index + 1:], 0, 0.0)
    integral = cumtrapz(rho_trimmed, z_trimmed, initial=0)
    final_value = integral[-1]

    # Store results
    results[folder] = {
        "z": z,
        "chg": chg,
        "rho": rho,
        "rho_shifted": rho_shifted/2,
        "E": E,
        "phi": phi,
        "phi_avg": phi_avg,
        "phi_std": phi_std,
        "final_value": final_value
    }
    
print(max(z))    

# --- OUTPUT ---
for folder, res in results.items():
    print(f"\n=== {folder} ===")
    print(f"Final integral value: {res['final_value']:.5e}")
    print(f"Average φ(z) [15-25]: {res['phi_avg']:.5e}")
    print(f"Std dev φ(z) [15-25]: {res['phi_std']:.5e}")

# --- PLOTTING ---
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["text.usetex"] = True

cmap = cm.get_cmap('viridis')
n = len(folders)
colors = [cmap(0.0 + 0.95 * i/(n-1)) for i in range(n)]

plt.figure(figsize=(6, 8))
#temps = [float(f.split("_")[1] + "." + f.split("_")[2]) for f in folders]

temps = [0.01, 0.1, 0.2, 0.3, 0.5, 0.7]
ft=16
plt.subplot(3, 1, 2)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["chg"],
             label=temps[idx],
             color=colors[idx])
plt.ylabel(r"$q \sigma^3\,/\,Q_{\mathrm{LJ}}$", fontsize=ft)
plt.tick_params(axis='both', which='major', labelsize=ft)
plt.tick_params(axis='x', labelbottom=False)
plt.xlim(-1, 12)
plt.ylim(-0.12, 0.25)
plt.text(0.175, 0.61, '(b)', fontsize=ft, transform=plt.gcf().transFigure)
ax2 = plt.gca()
axins = inset_axes(ax2, width="40%", height="40%", loc="upper right",bbox_to_anchor=(-0.03, -0.08, 1, 1),bbox_transform=ax2.transAxes,
    borderpad=0.0)
for idx, (folder, res) in enumerate(results.items()):
    if idx<2:
        axins.plot(res["z"], res["chg"], color=colors[idx])
    x1, x2, y1, y2 = -0.8, 3, -0.025, 0.025  # example limits — adjust to your region of interest

axins.set_xlim(x1, x2)
axins.set_ylim(y1, y2)
#plt.yticks([-0.1,0.1])       # fewer ticks

axins.tick_params(axis='both', which='major', labelsize=14)

# Draw connecting lines between inset and main axes
mark_inset(ax2, axins, loc1=2, loc2=4, fc="none", ec="0.5")
plt.tight_layout()

plt.subplot(3, 1, 3)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["phi"], label=temps[idx], color=colors[idx])
plt.ylabel(r"$\psi Q_{\mathrm{LJ}}\,/\,\varepsilon$", fontsize=ft)
plt.axhline(y=0, color='black', linestyle='--', linewidth=1.0)
plt.tick_params(axis='both', which='major', labelsize=ft)
plt.xlabel(r"$z\,/\,\sigma$", fontsize=ft)
plt.yticks([0, 0.005, 0.010])       # fewer ticks

plt.xlim(-1, 12)
#plt.ylim(-0.005,0.005 )

plt.text(0.175, 0.28, '(c)', fontsize=15, transform=plt.gcf().transFigure)

from matplotlib.patches import FancyArrowPatch
arrow = FancyArrowPatch((10, -0.0001), (10, 0.0058), arrowstyle='->',
                        mutation_scale=12, color='black', linewidth=1.0)
plt.gca().add_patch(arrow)
plt.text(10.3, 0.0032, r'$\chi$', fontsize=ft, va='center', ha='left')

plt.subplot(3, 1, 1)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["rho_shifted"], label=temps[idx], color=colors[idx])
plt.ylabel(r"$\rho_{\mathrm{ex}} \sigma^{3}$", fontsize=ft)
plt.tick_params(axis='x', labelbottom=False)
plt.legend(ncol=2,title="$\zeta$",title_fontsize=ft,fontsize=ft-1, frameon=False)

plt.tick_params(axis='both', which='major', labelsize=ft)
plt.xlim(-1, 12)
plt.text(0.175, 0.95, '(a)', fontsize=ft, transform=plt.gcf().transFigure)

plt.savefig("zeta_dep.pdf", bbox_inches='tight', transparent=True)
plt.show()

#plt.show()
