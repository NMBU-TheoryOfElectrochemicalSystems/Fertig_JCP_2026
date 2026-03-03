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
    "T_dep/T_0_675",
    "T_dep/T_0_750",
    "T_dep/T_0_825",
    "T_dep/T_0_900",
    "T_dep/T_0_975",
    "T_dep/T_1_050",
    "T_dep/T_1_125",
    "T_dep/T_1_200",
    "T_dep/T_1_350",
    "T_dep/T_1_500",
    "T_dep/T_1_800",
    "T_dep/T_2_100"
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

vol1 = 0.03*12.416**2
vol2 = 0.03*31.04**2
scale = [vol1,vol1,vol1,vol1,vol1,vol1,vol1,vol1,vol2,vol2,vol2,vol2]


for i,folder in enumerate(folders):
    # Load and average charge and density
    z, chg = read_and_average(f"{folder}/all_charge_profile.dat")
    _, rho = read_and_average(f"{folder}/all_density_profile.dat")
    
    chg = chg/scale[i]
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
        "final_value": final_value,
        "rho_avg": rho_avg/2
    }
    
phi_avg_values = [results[f]["phi_avg"] for f in folders]
phi_std_values = [results[f]["phi_std"] for f in folders]
rho_avg_values = [results[f]["rho_avg"] for f in folders]

    
folders2 = [
    "MS/T_0_935",
    "MS/T_1_038",
    "MS/T_1_142",
    "MS/T_1_246",
    "MS/T_1_350",
    "MS/T_1_454",
    "MS/T_1_558",
    "MS/T_1_662",
    "MS/T_1_869",
    "MS/T_2_078",
    "MS/T_2_493",
    "MS/T_2_907"
]

results2 = {}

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

vol1 = 0.03*12.416**2
vol2 = 0.03*31.04**2
scale = [vol1,vol1,vol1,vol1,vol1,vol1,vol1,vol1,vol2, vol2,vol2,vol2]


for i,folder in enumerate(folders2):
    # Load and average charge and density
    z, chg = read_and_average(f"{folder}/all_charge_profile.dat")
    _, rho = read_and_average(f"{folder}/all_density_profile.dat")
    
    chg = chg/scale[i]
    # Integrations
    E = cumtrapz(chg, z, initial=0)
    phi = -cumtrapz(E, z, initial=0)

    # Region statistics
    mask = (z >= 12) & (z <= 24)
    phi_sub = phi[mask]
    rho_sub = rho[mask]
    phi_avg = np.mean(phi_sub)
    phi_std = np.std(phi_sub)
    rho_avg2 = np.mean(rho_sub)

    # Shifted rho
    rho_shifted = rho - rho_avg2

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
    results2[folder] = {
        "z2": z,
        "chg2": chg,
        "rho2": rho,
        "rho_shifted2": rho_shifted/2,
        "E2": E,
        "phi2": phi,
        "phi_avg2": phi_avg,
        "phi_std2": phi_std,
        "final_value2": final_value,
        "rho_avg2": rho_avg2/2
    }

phi_avg_values2 = [results2[f]["phi_avg2"] for f in folders2]
phi_std_values2 = [results2[f]["phi_std2"] for f in folders2]
rho_avg_values2 = [results2[f]["rho_avg2"] for f in folders2]

# --- PLOTTING ---
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["text.usetex"] = True

cmap = cm.get_cmap('inferno')
n = len(folders)
colors = [cmap(0.0 + 0.9 * i/(n-1)) for i in range(n)]


temps = [0.519, 0.577, 0.635, 0.692, 0.75, 0.808, 0.865, 0.923, 1.038, 1.154, 1.385, 1.615]
temps2 = [0.519, 0.577, 0.635, 0.692, 0.75, 0.808, 0.865, 0.923, 1.038, 1.154,1.385, 1.615]



cmap = cm.get_cmap("viridis", 9)
colors = [cmap(0),cmap(4)]

ft=16
plt.figure(figsize=(6, 3))

# --- MAIN AXES ---------------------------------------------------------------
plt.plot(
    temps, rho_avg_values,
    "s", color=colors[0], label="FA"
)
plt.plot(
    temps2, rho_avg_values2,
    "o", color=colors[1], label="MA"
)

plt.ylabel(r"$\rho_{\mathrm{bulk}}\,\sigma^3$", fontsize=ft)
plt.xlabel("$T\,/\,T_{\mathrm{c}}$", fontsize=ft)
plt.legend(fontsize=14, frameon=False, loc="upper right",bbox_to_anchor=(0.5, 0.43))

ax2 = plt.gca()

ax2.tick_params(axis='both', which='major', labelsize=16)

plt.tight_layout()

plt.sca(ax2)

plt.savefig("Fig11.pdf", bbox_inches='tight', transparent=True)
plt.show()

