import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rust_python
from matplotlib.lines import lineStyles

N = 1_000_000
WINDOW = 100
data_np = np.random.randn(N)
data_list = data_np.tolist()
data_series = pd.Series(data_np)
def py_moving_agv(data,window):
    result = []
    current_sum = sum(data[:window])
    result.append(current_sum/window)
    for i in range(window,len(data)):
        current_sum += data[i] - data[i - window]
        result.append((current_sum/window))
    return result
start = time.perf_counter()
res_py = py_moving_agv(data_list,WINDOW)
t_py = time.perf_counter() - start

start = time.perf_counter()
res_pd = data_series.rolling(WINDOW).mean()
t_pd = time.perf_counter() - start

start = time.perf_counter()
res_rust = rust_python.moving_average(data_list,WINDOW)
t_rust = time.perf_counter() - start
# --- Benchmark 4: Rust Zero-Copy (NumPy) ---
start = time.perf_counter()
res_rust_np = rust_python.moving_average_np(data_np, WINDOW)
t_rust_np = time.perf_counter() - start

labels = [
    "Pure Python",
    "Pandas\nrolling().mean()",
    "Rust (List)",
    "Rust (Zero-Copy)",
]
time_ms = [t_py * 1000, t_pd * 1000, t_rust * 1000, t_rust_np * 1000]
speedups = [1.0, t_py / t_pd, t_py / t_rust, t_py / t_rust_np]
colors = ["#e74c3c", "#3498db", "#f39c12", "#2ecc71"]

fig, ax = plt.subplots(figsize=(8,5))
bars = ax.bar(labels,time_ms, color=colors,width=0.5)

for bar,ms,sp in zip(bars,time_ms,speedups):
    label = f"{ms:.1f} ms\n({sp:.1f}x)" if sp > 1.0 else f"{ms:.1f} ms\n(baseline)"
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + max(time_ms) * 0.02,
        label,
        ha = "center",
        va = "bottom",
        fontsize=10,
        fontweight="bold",
    )

ax.set_ylabel('Execution Time (ms) - Lower is better')
ax.set_title(f"moving avg benchmark ({N:,} rows, window={WINDOW})")
ax.set_ylim(0,max(time_ms)*1.2)
ax.grid(axis='y',linestyle='--',alpha=0.4)

plt.tight_layout()
plt.savefig("benchmark.png", dpi=150)
plt.show()