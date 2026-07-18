import numpy as np
import matplotlib.pyplot as plt

gpus = {
    "AMD Radeon 890M ": {"peak_compute": 2.97, "bandwidth": 120.0, "color": "#FF7043"}
}

# Intensità operative
oi_compress = 47.51         # Kernel di compressione
oi_reduce_sliding = 97.62   # Kernel di riduzione

# Range dell'Intensità Operativa (scala logaritmica)
oi_range = np.logspace(-1, 3, 500)

plt.figure(figsize=(11, 7), facecolor="#1a1a2e")
ax = plt.gca()
ax.set_facecolor("#16213e")

for name, specs in gpus.items():
    # Ridge Point: Peak Compute (TIOPS) / Bandwidth (TB/s)
    bandwidth_tb = specs["bandwidth"] / 1000.0
    ridge_point = specs["peak_compute"] / bandwidth_tb
    print(f"Ridge Point Reale per {name}: {ridge_point:.2f} Ops/Byte")

    # Calcolo della Roofline
    roofline = np.minimum(bandwidth_tb * oi_range, specs["peak_compute"])
    plt.plot(oi_range, roofline, label=f"{name} Roofline", color=specs["color"], linewidth=2.5)

    # Ridge Point
    plt.scatter(ridge_point, specs["peak_compute"], color="white", marker='x', s=60, zorder=4, alpha=0.9)
    plt.text(ridge_point, specs["peak_compute"] * 1.3, f"Ridge Point ({ridge_point:.1f} Ops/B)", color="white", fontsize=9.5, fontweight='bold', alpha=0.9, ha='center')

    # Kernel di Compressione 
    perf_compress = np.minimum(bandwidth_tb * oi_compress, specs["peak_compute"])
    plt.scatter(oi_compress, perf_compress, color="#66BB6A", edgecolors='#0d0d1a', s=140, zorder=5, label=f"Streaming Compression (OI={oi_compress:.2f})")

    # 2. Posizionamento Kernel di Riduzione 
    perf_reduce = np.minimum(bandwidth_tb * oi_reduce_sliding, specs["peak_compute"])
    plt.scatter(oi_reduce_sliding, perf_reduce, color="#42A5F5", edgecolors='#0d0d1a', s=140, zorder=5, 
                label=f"Sliding Window Reduction (OI={oi_reduce_sliding:.2f})")

plt.axvline(oi_compress, color='#66BB6A', linestyle='--', alpha=0.4)
plt.axvline(oi_reduce_sliding, color='#42A5F5', linestyle='--', alpha=0.4)

plt.text(100, 1.2, "Compute-Bound Region\n(Flat Roof)", color='#cdd6f4', alpha=0.6, fontsize=10, fontweight='bold')
plt.text(0.3, 0.08, "Memory-Bound\nRegion (Slope)", color='#cdd6f4', alpha=0.6, fontsize=10, fontweight='bold', rotation=35)

plt.xscale('log')
plt.yscale('log')
plt.xlim(0.1, 1000)
plt.ylim(0.01, 10) 

plt.xlabel('Operational Intensity (Operations / Byte)', color='#cdd6f4', fontsize=11)
plt.ylabel('Attainable Performance (TIOPS / s)', color='#cdd6f4', fontsize=11)
plt.title('Theoretical Roofline Model & BLAKE3 Kernels Execution (Radeon 890M)', color='#cdd6f4', fontsize=13, fontweight='bold', pad=15)

plt.grid(True, which="both", linestyle="--", color="#2a2a4a", alpha=0.6)

ax.tick_params(colors='#cdd6f4', which='both', direction='out')
ax.tick_params(which='major', length=6, width=1.2)
ax.tick_params(which='minor', length=3.5, width=0.8)

plt.legend(facecolor="#1a1a2e", edgecolor="#333344", labelcolor='#cdd6f4', loc='lower right', framealpha=0.9)

plt.tight_layout()
plt.savefig('roofline.png', bbox_inches='tight')
plt.show()