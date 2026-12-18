import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rust_python

# Generate nopicy data with numpy
np.random.seed(100)
x = np.linspace(0, 20, 500)
raw_signal = np.sin(x) + np.random.normal(0, 0.35, x.shape)

# Run the rust function
window_size = 15
smoothed = rust_python.moving_average(raw_signal, window_size)

# organize into pd data frame
# align lenghts by padding nan in the start
df =pd.DataFrame({
    "x" : x,
    "raw" : raw_signal,
    "rust_sma" : [np.nan] * (window_size -1) + smoothed
})

print(df.tail())

# Ploting
plt.figure(figsize=(10,5))
plt.plot(df['x'],df['raw'],label='Noisy Signal',alpha = 0.4)
plt.plot(df['x'],df['rust_sma'],label=f'Rust moving average (w={window_size})',linewidth=2)
plt.title("Rust + Python Integration")
plt.xlabel("x")
plt.ylabel("Value")
plt.legend()
plt.tight_layout()
plt.show()
