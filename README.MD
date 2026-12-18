# Rust + Python Moving Average Benchmark

A minimal project demonstrating Python and Rust interoperability using **PyO3**, **Maturin**, and **rust-numpy**, benchmarked against Pure Python and Pandas on a 1,000,000-row dataset.

## Overview

This project implements an $O(n)$ sliding-window Simple Moving Average (SMA) in four ways to highlight the performance impact of zero-copy memory access between Python and Rust:

1. **Pure Python:** Standard sliding-window loop over a Python `list`.
2. **Pandas:** Built-in `Series.rolling().mean()`.
3. **Rust (List):** PyO3 binding accepting a Python `list` (`Vec<f64>`), which incurs list-to-vector copy overhead.
4. **Rust (Zero-Copy):** PyO3 + `rust-numpy` binding reading the NumPy array buffer directly in memory (`PyReadonlyArray1<f64>`) and returning a NumPy array.

## Benchmark Results

Tested on **1,000,000 floats** with a **window size of 100**:

| Implementation | Execution Time | Speedup (vs. Pure Python) |
| :--- | :---: | :---: |
| Pure Python | 92.8 ms | 1.0x (baseline) |
| Rust (List / PyO3) | 13.2 ms | 7.03x |
| Pandas `rolling().mean()` | 14.9 ms | 6.22x |
| **Rust (Zero-Copy / NumPy)** | **2.5 ms** | **37.7x** |

![Benchmark Results](benchmark.png)

### Key Takeaway
Passing a standard Python `list` to Rust (`13.2 ms`) is only slightly faster than Pandas (`14.9 ms`) because most of the execution time is spent copying 1,000,000 floats across the Python/Rust boundary. Using `rust-numpy` eliminates that copy, dropping execution time to `2.5 ms`—**37.7x faster** than Pure Python and **5.9x faster** than Pandas.

## Project Structure

```text
rust-python/
├── src/
│   └── lib.rs          # Rust implementations (moving_average & moving_average_np)
├── benchmark.py        # Timing benchmark and Matplotlib visualization
├── Cargo.toml          # Rust dependencies (pyo3, numpy)
├── pyproject.toml      # Maturin build configuration
└── benchmark.png       # Generated benchmark chart
