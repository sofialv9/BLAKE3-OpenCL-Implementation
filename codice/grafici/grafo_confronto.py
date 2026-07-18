import matplotlib.pyplot as plt
import numpy as np

# Dimensioni del file analizzate
labels = ['1 GB', '5 GB', '10 GB']
x = np.arange(len(labels))

# AMD Radeon 890M
amd_cpu = [916.4639, 4164.5284, 10601.5939]
amd_kernel = [57.3596, 300.8529, 629.1213]
amd_pipeline = [157.4505, 559.7822, 1087.4439]
amd_speedup = [5.82, 7.44, 9.75]

# NVIDIA RTX 4050 Mobile
nv_cpu = [268.2012, 3593.1353, 5613.0077]
nv_kernel = [15.0200, 75.6477, 144.6908]
nv_pipeline = [101.5903, 495.8137, 7339.7784]
nv_speedup = [2.64, 7.25, 0.76]

# Configurazione dello stile grafico
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": '--'
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

# GRAFICO 1: Scaling dei Tempi di Esecuzione
# AMD
ax1.plot(x, amd_pipeline, marker='^', linestyle='-', linewidth=1.8, color='#2ca02c', label='AMD Pipeline (Condivisa)')
ax1.plot(x, amd_kernel, marker='o', linestyle='--', linewidth=1.2, color='#98df8a', label='AMD Solo Kernel')
# NVIDIA
ax1.plot(x, nv_pipeline, marker='v', linestyle='-', linewidth=1.8, color='#d62728', label='NVIDIA Pipeline (Dedicata)')
ax1.plot(x, nv_kernel, marker='s', linestyle='--', linewidth=1.2, color='#ff9896', label='NVIDIA Solo Kernel')

# CPU di riferiment
ax1.plot(x, amd_cpu, marker='x', linestyle=':', color='#1f77b4', label='BLAKE3 CPU (Baseline AMD)')

ax1.set_title('Confronto scaling dei Tempi di Esecuzione', fontsize=11, fontweight='bold', pad=10)
ax1.set_xlabel('Dimensione File')
ax1.set_ylabel('Tempo di esecuzione (ms)')
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_yscale('log')
ax1.legend(loc='upper left', frameon=True, fontsize=9)

# GRAFICO 2: Confronto degli Speedup
width = 0.35 
bars_amd = ax2.bar(x - width/2, amd_speedup, width, label='Speedup AMD Radeon 890M', color='#2ea44f', edgecolor='black', linewidth=0.5)
bars_nv = ax2.bar(x + width/2, nv_speedup, width, label='Speedup NVIDIA RTX 4050', color='#de3a3a', edgecolor='black', linewidth=0.5)

ax2.axhline(y=1.0, color='gray', linestyle='--', linewidth=1.2, label='Break-even (1.0x)')

ax2.set_title('Performance Relativa (Speedup Pipeline vs CPU)', fontsize=11, fontweight='bold', pad=10)
ax2.set_xlabel('Dimensione File')
ax2.set_ylabel('Fattore di Speedup (x)')
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_ylim(0, 12)

# Aggiunta dei valori numerici sopra le barre
def autolabel(bars):
    for bar in bars:
        height = bar.get_height()
        ax2.annotate(f'{height:.2f}x', xy=(bar.get_x() + bar.get_width() / 2, height), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='semibold')
autolabel(bars_amd)
autolabel(bars_nv)

ax2.legend(loc='upper right', frameon=True, fontsize=9)

plt.tight_layout()
plt.savefig('confronto_architetture.png', bbox_inches='tight')
plt.show()