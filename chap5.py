#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 27 19:23:37 2026

@author: luca
"""

import numpy as np
import matplotlib.pyplot as plt

# Parameters
H = 0.1
T = 1.0
t = np.linspace(1e-4, T, 2000)

# Fractional kernel
K = t**(H - 0.5)

# Example exponential approximation

d = []
d.append(5)

gammas = np.array([1, 5, 20, 80, 320])
weights = np.array([0.45, 0.25, 0.15, 0.10, 0.05])

K_approx = np.zeros_like(t)

for c, g in zip(weights, gammas):
    K_approx += c * np.exp(-g * t)
for i in range (1,5):
  gammas = np.array([1, 5, 20, 80, 320])
  weights = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
  
  K_approx = np.zeros_like(t)
  
  for c, g in zip(weights, gammas):
      K_approx += c * np.exp(-g * t)
  plt.subplot(2,2,i)
  # Plot
  plt.figure(figsize=(8,5))
  plt.plot(t, K, label="Fractional kernel")
  plt.plot(t, K_approx, "--", label=f"{d[i-1]}-factor approximation")
  
  plt.xscale("log")
  plt.yscale("log")
  
  plt.xlabel("t")
  plt.ylabel("Kernel value")
  plt.title("Approximation of the fractional kernel")
  plt.legend()
  plt.grid(True)
  d.append(5+i*2)

plt.show()