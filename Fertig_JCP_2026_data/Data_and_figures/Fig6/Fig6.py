import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumtrapz
import matplotlib.cm as cm

n_blocks = 6
n_lines_per_block = 868
skip_header = 3
use_blocks = range(1, 5)  # average blocks 2–6 (0-based indexing)
skip_first_line_in_block = True

# Define your simulation folders
folders = [
    "T_0_975",
    "../MS/T_1_350",
    "../FS/T_1_875"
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

value = [1.0,1.5,1.5]

for i,folder in enumerate(folders):
    # Load and average charge and density
    z, chg = read_and_average(f"{folder}/all_charge_profile.dat")
    _, rho = read_and_average(f"{folder}/all_density_profile.dat")
    
    chg = chg/(0.03*12.416**2)
    rho = rho / value[i]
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
        "phi": phi,
        "phi_avg": phi_avg,
        "phi_std": phi_std,
        "final_value": final_value
    }

# Print results
#for folder, res in results.items():
#    print(f"\n=== {folder} ===")
#    print(f"Final integral value: {res['final_value']:.5e}")
#    print(f"Average φ(z) [15-25]: {res['phi_avg']:.5e}")
#    print(f"Std dev φ(z) [15-25]: {res['phi_std']:.5e}")

# Plotting
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["text.usetex"] = True

cmap = cm.get_cmap("viridis", 9)
colors = [cmap(0),cmap(4), cmap(7)]
labels = ["FA","MA","FS"]

plt.figure(figsize=(6, 8))

# Extract temperature values from folder names, e.g. "T_0_675_shake" → "0.675"
temps = [float(f.split("_")[1] + "." + f.split("_")[2]) for f in folders]
ft=17
plt.subplot(3, 1, 2)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["chg"],
             label=labels[idx],
             color=colors[idx])
plt.ylabel(r"$q\sigma^3\,/\,Q_{\mathrm{LJ}}$", fontsize=ft)
plt.tick_params(axis='both', which='major', labelsize=ft)
plt.tick_params(axis='x', labelbottom=False)
plt.xlim(-1, 12)
plt.ylim(-0.1, 0.17)
plt.xticks([ 0, 2, 4, 6, 8, 10, 12])       # fewer ticks
plt.yticks([-0.08, 0.00, 0.08, 0.16])       # fewer ticks
plt.text(0.2, 0.61, '(b)', fontsize=ft, transform=plt.gcf().transFigure)
plt.tight_layout()

plt.subplot(3, 1, 3)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["phi"], label=temps[idx], color=colors[idx])
plt.ylabel(r"$\psi Q_{\mathrm{LJ}}\,/\,\varepsilon$", fontsize=ft)
plt.xlabel(r"$z\,/\,\sigma$", fontsize=ft)
#plt.axhline(y=0, color='black', linestyle='--', linewidth=1.0)
plt.tick_params(axis='both', which='major', labelsize=ft)
plt.xlim(-1, 12)
plt.xticks([ 0, 2, 4, 6, 8, 10, 12])       # fewer ticks
plt.yticks([-0.004, 0.00, 0.004, 0.008])       # fewer ticks
plt.text(0.2, 0.28, '(c)', fontsize=ft, transform=plt.gcf().transFigure)

#from matplotlib.offsetbox import OffsetImage, AnnotationBbox
#import matplotlib.image as mpimg
#tikz_fig_path = "AS.pdf"  
#img = mpimg.imread(tikz_fig_path) 
#offset_img = OffsetImage(img, zoom=0.2)  # adjust zoom as needed

ax=plt.subplot(3, 1, 1)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["rho_shifted"], label=labels[idx], color=colors[idx])
plt.ylabel(r"$\rho_{\mathrm{ex}} \sigma^{3}$", fontsize=ft)
plt.tick_params(axis='x', labelbottom=False)
plt.legend(title_fontsize=ft,fontsize=15, frameon=False)
#ab = AnnotationBbox(offset_img, (8, 0.5), frameon=False, xycoords='data')  
#ax.add_artist(ab)
plt.tick_params(axis='both', which='major', labelsize=ft)
plt.xlim(-1, 12)
plt.xticks([ 0, 2, 4, 6, 8, 10, 12])       # fewer ticks

plt.ylim(-0.25, 0.25)

plt.text(0.2, 0.95, '(a)', fontsize=ft, transform=plt.gcf().transFigure)
plt.savefig("comparison_profiles.pdf", bbox_inches='tight', transparent=True)

plt.show()

# --- Plot integral of shifted density vs Temperature ---
#plt.figure(figsize=(6, 3))
#plt.plot(
#    temps, integral_values, "o", color=colors[0],
#    label=r"$\int (\rho - \rho_{\mathrm{avg}})\,dz$"
#)
#plt.xlabel(r"$T^*$", fontsize=15)
#plt.ylabel(r"$\Gamma^*$",fontsize=15)
#plt.tick_params(axis='both', which='major', labelsize=15)

#plt.tight_layout()
#plt.savefig("gamma_vs_T.pdf", bbox_inches='tight', transparent=True)

plt.show()
