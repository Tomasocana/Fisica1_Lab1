import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Datos de calibración: (distancia real [cm], tiempo sensor [μs], incerteza [μs])
dist_real = np.array([30, 40, 50, 60, 70])          # cm
tiempo_us = np.array([1660, 2230, 2799, 3285, 3865]) # μs
delta_t   = np.array([1, 1, 1, 1, 1])               # μs (resolución del sensor)

# ── Ajuste lineal: dist = slope * tiempo + intercept ──────────────────────────
coeffs, cov = np.polyfit(tiempo_us, dist_real, deg=1, cov=True)
slope, intercept = coeffs
delta_slope     = np.sqrt(cov[0, 0])
delta_intercept = np.sqrt(cov[1, 1])

print("=== Calibración HC-SR04 ===")
print(f"  dist = ({slope:.5f} ± {delta_slope:.5f}) · t  +  ({intercept:.3f} ± {delta_intercept:.3f})")
print(f"  Factor de conversión: {slope:.5f} cm/μs")

# ── Comparación con velocidad del sonido teórica ──────────────────────────────
# d = v_sonido/2 * t  →  slope = v_sonido/2 / 1e4  (cm/μs)
v_sonido_medido = slope * 2 * 1e4  # cm/s → m/s (÷100)
print(f"  Velocidad del sonido experimental: {v_sonido_medido:.1f} m/s  (teórico ≈ 343 m/s)")

# ── Función de conversión ──────────────────────────────────────────────────────
def us_a_cm(t_us):
    """Convierte lectura del sensor (μs) a distancia (cm)."""
    return slope * t_us + intercept

def delta_dist(t_us, dt_us=1.0):
    """Propagación de error: incerteza en distancia [cm]."""
    return np.sqrt(
        (delta_slope * t_us)**2 +
        (slope * dt_us)**2 +
        delta_intercept**2
    )

# ── Ejemplo de uso ─────────────────────────────────────────────────────────────
lecturas_ejemplo = np.array([1800, 2500, 3100])
for t in lecturas_ejemplo:
    d  = us_a_cm(t)
    dd = delta_dist(t)
    print(f"  t = {t} μs  →  d = ({d:.2f} ± {dd:.2f}) cm")

# ── Gráfico de calibración ─────────────────────────────────────────────────────
t_fit = np.linspace(1500, 4100, 200)
d_fit = us_a_cm(t_fit)

plt.figure(figsize=(7, 4))
plt.errorbar(tiempo_us, dist_real, xerr=delta_t, fmt='o',
             color='steelblue', label='Mediciones', capsize=4, zorder=3)
plt.plot(t_fit, d_fit, 'r-', linewidth=1.5,
         label=f'Ajuste lineal  R²={1 - np.sum((dist_real - us_a_cm(tiempo_us))**2) / np.sum((dist_real - dist_real.mean())**2):.5f}')
plt.xlabel('Tiempo sensor (μs)')
plt.ylabel('Distancia real (cm)')
plt.title('Calibración HC-SR04')
plt.legend()
plt.tight_layout()
plt.savefig('calibracion_hcsr04.png', dpi=150)
plt.show()