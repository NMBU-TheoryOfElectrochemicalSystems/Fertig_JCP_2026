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
        "rho_avg": rho_avg
    }
    
phi_avg_values = [results[f]["phi_avg"] for f in folders]
phi_std_values = [results[f]["phi_std"] for f in folders]
    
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
        "rho_avg2": rho_avg2
    }

phi_avg_values2 = [results2[f]["phi_avg2"] for f in folders2]
phi_std_values2 = [results2[f]["phi_std2"] for f in folders2]

# --- PLOTTING ---
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["text.usetex"] = True

cmap = cm.get_cmap('inferno')
n = len(folders)
colors = [cmap(0.0 + 0.9 * i/(n-1)) for i in range(n)]


#temps = [float(f.split("_")[1] + "." + f.split("_")[2]) for f in folders]

temps = [0.519, 0.577, 0.635, 0.692, 0.75, 0.808, 0.865, 0.923, 1.038, 1.154, 1.385, 1.615]
temps2 = [0.519, 0.577, 0.635, 0.692, 0.75, 0.808, 0.865, 0.923, 1.038, 1.154,1.385, 1.615]

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
Tmin, Tmax = min(temps), max(temps)
my_color_norm = Normalize(vmin=Tmin, vmax=1.07*Tmax)
my_color_mappable = ScalarMappable(norm=my_color_norm, cmap="inferno")

fig, axs = plt.subplots(3, 2, figsize=(10, 8), constrained_layout=True)  # 3 rows, 2 columns
#plt.tight_layout(pad=1.08)

plt.subplot(3, 2, 1)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["rho_shifted"], 
             label=temps[idx], 
             color=colors[idx])
plt.ylabel(r"$\rho_{\mathrm{ex}} \sigma^{3}$",fontsize=14)
plt.xticks([0, 2, 4, 6, 8, 10, 12])       # fewer ticks

plt.tick_params(axis='x', labelbottom=False)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.text(0.095, 0.933, '(a)', fontsize=14, transform=plt.gcf().transFigure)

plt.xlim(-1, 12)
plt.ylim(-0.5, 0.65)

plt.subplot(3, 2, 3)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["chg"], 
             label=temps[idx], 
             color=colors[idx])
plt.ylabel(r"$q \sigma^{3}/Q_{\mathrm{LJ}}$",fontsize=14)
plt.xticks([0, 2, 4, 6, 8, 10, 12])       # fewer ticks

plt.tick_params(axis='x', labelbottom=False)

plt.text(0.095, 0.615, '(c)', fontsize=14, transform=plt.gcf().transFigure)
plt.xlim(-1, 12)
plt.ylim(-0.15,0.35)

plt.tick_params(axis='both', which='major', labelsize=14)
#plt.legend(ncol=2,title="$T/T_{\mathrm{c}}$",title_fontsize=15,fontsize=12, frameon=False)

plt.subplot(3, 2, 5)
for idx, (folder, res) in enumerate(results.items()):
    plt.plot(res["z"], res["phi"], label=temps[idx], color=colors[idx])
plt.ylabel(r"$\psi Q_{\mathrm{LJ}}\,/\,\varepsilon$",fontsize=14)
plt.xlabel(r"$z\, /\, \sigma$",fontsize=14)

plt.tick_params(axis='both', which='major', labelsize=14)
plt.xticks([0, 2, 4, 6, 8, 10, 12])       # fewer ticks
plt.yticks([0, 0.003, 0.006, 0.009])       # fewer ticks

plt.xlim(-1, 12)
plt.text(0.095, 0.32, '(e)', fontsize=14, transform=plt.gcf().transFigure)


#from matplotlib.patches import FancyArrowPatch
#arrow = FancyArrowPatch((8, 0.013), (8, 0.037), arrowstyle='<-',
#                        mutation_scale=12, color='black', linewidth=1.0)
#plt.gca().add_patch(arrow)



plt.subplot(3, 2, 2)
for idx, (folder, res) in enumerate(results2.items()):
    plt.plot(res["z2"], res["rho_shifted2"], 
             label=temps2[idx], 
             color=colors[idx])
#plt.ylabel(r"$\rho^*-\rho^*_{\mathrm{avg}}$",fontsize=15)
plt.tick_params(axis='x', labelbottom=False)
plt.legend(ncol=2,title="$T/T_{\mathrm{c}}$",title_fontsize=12,fontsize=10, frameon=False, loc='upper right')
plt.xticks([0, 2, 4, 6, 8, 10, 12])       # fewer ticks

plt.tick_params(axis='both', which='major', labelsize=14)
plt.xlim(-1, 12)
plt.ylim(-0.3, 0.65)
plt.text(0.587, 0.933, '(b)', fontsize=14, transform=plt.gcf().transFigure)

plt.subplot(3, 2, 4)
for idx, (folder, res) in enumerate(results2.items()):
    plt.plot(res["z2"], res["chg2"], label=temps2[idx], color=colors[idx])

plt.xticks([0, 2, 4, 6, 8, 10, 12])       # fewer ticks
plt.tick_params(axis='x', labelbottom=False)
plt.text(0.587, 0.615, '(d)', fontsize=15, transform=plt.gcf().transFigure)
plt.xlim(-1, 12)
plt.ylim(-0.15,0.35)

plt.tick_params(axis='both', which='major', labelsize=14)


plt.subplot(3, 2, 6)
for idx, (folder, res) in enumerate(results2.items()):
    plt.plot(res["z2"], res["phi2"], label=temps2[idx], color=colors[idx])
#plt.ylabel(r"$\psi^*$",fontsize=15)
plt.xlabel(r"$z\, /\, \sigma$",fontsize=14)
plt.xticks([0, 2, 4, 6, 8, 10, 12])       # fewer ticks

plt.tick_params(axis='both', which='major', labelsize=14)

plt.xlim(-1, 12)
#arrow = FancyArrowPatch((8, -0.0625), (8, 0.012), arrowstyle='->',
#                        mutation_scale=12, color='black', linewidth=1.0)
#plt.gca().add_patch(arrow)
plt.text(0.587, 0.32, '(f)', fontsize=14, transform=plt.gcf().transFigure)

#plt.legend()



#plt.legend()
plt.savefig("T_dep_all.pdf", dpi=300, bbox_inches='tight',transparent=True)

#plt.tight_layout()
plt.show()
#temps_arr = np.array(temps2)
#phi_arr = np.array(phi_avg_values2)

# Central finite difference derivative
#dphi_dT = np.gradient(phi_arr, temps_arr)
#plt.figure(figsize=(6,3))
#plt.plot(temps_arr, dphi_dT, "o-", color="black")
#plt.xlabel(r"$T/T_{\mathrm{c}}$")
#plt.ylabel(r"$d\chi/d(T/T_{\mathrm{c}})$")
#plt.tight_layout()
#plt.show()
cmap = cm.get_cmap("viridis", 9)
colors = [cmap(0),cmap(4)]

ft=16
# --- Plot φ_avg vs Temperature ---
#fig, axs = plt.subplots(2, 1, figsize=(6, 5), constrained_layout=True)  # 2 rows, 2 columns
plt.figure(figsize=(6, 3))

# --- MAIN AXES ---------------------------------------------------------------
plt.plot(
    temps, phi_avg_values,
    "s", color=colors[0], label="FA"
)
plt.plot(
    temps2, phi_avg_values2,
    "o", color=colors[1], label="MA"
)

plt.axhline(y=0, color='black', linestyle='--', linewidth=1.0)
plt.ylabel(r"$\chi Q_{\mathrm{LJ}}\,/\,\varepsilon$", fontsize=ft)
plt.xlabel("$T\,/\,T_{\mathrm{c}}$", fontsize=ft)
plt.legend(fontsize=14, frameon=False, loc="upper right",bbox_to_anchor=(0.5, 0.43))

ax2 = plt.gca()

# --- INSET AXES --------------------------------------------------------------
axins = inset_axes(
    ax2, width="40%", height="40%",
    loc="upper right",
    bbox_to_anchor=(-0.08, -0.45, 1, 1),
    bbox_transform=ax2.transAxes,
    borderpad=0.0
)

axins.plot(
    temps, phi_avg_values,
    "s", color=colors[0], label="FA"
)
axins.plot(
    temps2, phi_avg_values2,
    "o", color=colors[1], label="MA"
)
axins.axhline(y=0, color='black', linestyle='--', linewidth=1.0)

# inset limits
x1, x2, y1, y2 = 1.0, 1.65, -0.0002, 0.0016
axins.set_xlim(x1, x2)
axins.set_ylim(y1, y2)

# remove inset ticks
axins.set_xticks([])
axins.set_yticks([])

# --- TICKS FOR MAIN AXES ONLY -----------------------------------------------
ax2.set_yticks([-.01, 0.], minor=False)
ax2.set_yticks([-.005, .005], minor=True)

ax2.tick_params(axis='both', which='major', labelsize=16)
mark_inset(ax2, axins, loc1=2, loc2=4, fc="none", ec="0.5")

# --- LAYOUT AND SAVE --------------------------------------------------------
plt.tight_layout()

# (Optional) reactivate main axes before saving — avoids weird edge cases
plt.sca(ax2)

plt.savefig("chi_vs_T_all.pdf", bbox_inches='tight', transparent=True)
plt.show()

