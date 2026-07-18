import matplotlib.pyplot as plt
import numpy as np

labels = ['10 MB', '20 MB', '50 MB', '100 MB', '1 GB', '5 GB', '10 GB']
cpu_times = [9.1502, 16.5737, 44.3054, 89.0966, 916.4639, 4164.5284, 10601.5939]
gpu_sliding_sk = [0.8930, 1.6887, 3.7226, 6.9095, 57.3596, 300.8529, 629.1213]  
gpu_sliding_ps = [12.6455, 13.8489, 20.7574, 27.9381, 157.4505, 559.7822, 1087.4439] 
speedup = [0.72, 1.20, 2.13, 3.19, 5.82, 7.44, 9.75]

plt.rcParams.update({
    "font.family": "serif",     
    "font.size": 10,            
    "axes.grid": True,          
    "grid.alpha": 0.4,          
    "grid.linestyle": '--',   
    "figure.titlesize": 12
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
x = np.arange(len(labels))

# GRAFICO 1: Scaling dei Tempi di Esecuzione 
ax1.plot(x, cpu_times, marker='s', linewidth=1.5, label='BLAKE3 CPU (Ufficiale)', color='#1f77b4')
ax1.plot(x, gpu_sliding_sk, marker='o', linewidth=1.5, label='GPU Sliding (Solo Kernel)', color='#ff7f0e')
ax1.plot(x, gpu_sliding_ps, marker='^', linewidth=1.5, label='GPU Sliding (Pipeline)', color='#2ca02c')

ax1.set_title('Scaling dei Tempi di Esecuzione', fontsize=11, fontweight='bold', pad=10)
ax1.set_xlabel('Dimensione File', fontsize=10)
ax1.set_ylabel('Tempo di esecuzione (ms)', fontsize=10)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_yscale('log')
ax1.legend(loc='upper left', frameon=True, fontsize=9)

# GRAFICO 2: Speedup
colors = ['#e67e22' if s < 1 else '#f39c12' if s < 4 else "#ffdb4c" for s in speedup]
bars = ax2.bar(x, speedup, width=0.6, color=colors, edgecolor='black', linewidth=0.6, label='Speedup (vs CPU)')
ax2.axhline(y=1.0, color='#d9534f', linestyle='--', linewidth=1.2, label='Break-even (1.0x)')

ax2.set_title('Performance Relativa (Speedup Pipeline vs CPU)', fontsize=11, fontweight='bold', pad=10)
ax2.set_xlabel('Dimensione File', fontsize=10)
ax2.set_ylabel('Fattore di Speedup (x)', fontsize=10)
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_ylim(0, 11)

for bar in bars:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.2, f'{yval:.2f}x', ha='center', va='bottom', fontsize=8.5, fontweight='semibold')

ax2.legend(loc='upper left', frameon=True, fontsize=9)

plt.tight_layout()
plt.savefig('confronto_prestazioni_avanzato.png', bbox_inches='tight')
plt.show()