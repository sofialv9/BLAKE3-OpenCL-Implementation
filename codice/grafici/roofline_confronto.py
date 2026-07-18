import numpy as np
import matplotlib.pyplot as plt

gpus = {
    "AMD Radeon 890M": {"peak_compute": 2.97, "bandwidth": 120.0, "color": "#EF5350"},          
    "NVIDIA RTX 4050 Mobile": {"peak_compute": 12.1, "bandwidth": 192.0, "color": "#FFA053"}   
}

oi_compress = 47.51         
oi_reduce_sliding = 97.62   
oi_range = np.logspace(-1, 3, 500)

plt.figure(figsize=(12, 8), facecolor="#1a1a2e")
ax = plt.gca()
ax.set_facecolor("#16213e")

for name, specs in gpus.items():
    bandwidth_tb = specs["bandwidth"] / 1000.0
    ridge_point = specs["peak_compute"] / bandwidth_tb
    print(f"Ridge Point Reale per {name}: {ridge_point:.2f} Ops/Byte")

    roofline = np.minimum(bandwidth_tb * oi_range, specs["peak_compute"])
    plt.plot(oi_range, roofline, label=f"{name} Roofline", color=specs["color"], linewidth=2.5)

    plt.scatter(ridge_point, specs["peak_compute"], color="white", marker='x', s=60, zorder=4, alpha=0.9)
    
    plt.text(ridge_point, specs["peak_compute"] * 1.25, f"Ridge ({ridge_point:.1f} Ops/B)", color="white", fontsize=9, fontweight='bold', alpha=0.8, ha='center')

    perf_compress = np.minimum(bandwidth_tb * oi_compress, specs["peak_compute"])
    plt.scatter(oi_compress, perf_compress, color="#66BB6A", edgecolors='#0d0d1a', s=100, zorder=5)

    perf_reduce = np.minimum(bandwidth_tb * oi_reduce_sliding, specs["peak_compute"])
    plt.scatter(oi_reduce_sliding, perf_reduce, color="#29B6F6", edgecolors='#0d0d1a', s=100, zorder=5)

plt.scatter([], [], color="#66BB6A", edgecolors='#0d0d1a', s=100, label=f"Streaming Compression (OI={oi_compress:.2f})")
plt.scatter([], [], color="#29B6F6", edgecolors='#0d0d1a', s=100, label=f"Sliding Window Reduction (OI={oi_reduce_sliding:.2f})")

plt.axvline(oi_compress, color='#66BB6A', linestyle='--', alpha=0.4)
plt.axvline(oi_reduce_sliding, color='#29B6F6', linestyle='--', alpha=0.4)

plt.text(120, 0.1, "Compute-Bound Region\n(Flat Roof)", color='#cdd6f4', alpha=0.6, fontsize=11, fontweight='bold')
plt.text(0.15, 0.05, "Memory-Bound Region (Slope)", color='#cdd6f4', alpha=0.6, fontsize=11, fontweight='bold', rotation=36)

plt.xscale('log')
plt.yscale('log')
plt.xlim(0.1, 1000)
plt.ylim(0.01, 20) 

plt.xlabel('Operational Intensity (Operations / Byte)', color='#cdd6f4', fontsize=11)
plt.ylabel('Attainable Performance (TIOPS / s)', color='#cdd6f4', fontsize=11)
plt.title('Theoretical Roofline Model: AMD Radeon 890M vs NVIDIA RTX 4050 Mobile', color='#cdd6f4', fontsize=13, fontweight='bold', pad=15)

plt.grid(True, which="both", linestyle="--", color="#2a2a4a", alpha=0.6)

ax.tick_params(colors='#cdd6f4', which='both', direction='out')
ax.tick_params(which='major', length=6, width=1.2)
ax.tick_params(which='minor', length=3.5, width=0.8)

plt.legend(facecolor="#1a1a2e", edgecolor="#333344", labelcolor='#cdd6f4', loc='lower right', framealpha=0.9)

plt.tight_layout()
plt.savefig('roofline_comparison.png', bbox_inches='tight')
plt.show()