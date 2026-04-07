import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ── Calibración (tus 5 puntos) ─────────────────────────────────────────────────
dist_real_cal = np.array([30, 40, 50, 60, 70])           # cm (regla)
duration_cal  = np.array([1660, 2230, 2799, 3285, 3865]) # µs (pulseIn)
delta_dur     = np.array([1, 1, 1, 1, 1])                # µs

# Factor experimental: dist = slope * duration + intercept
coeffs, cov = np.polyfit(duration_cal, dist_real_cal, deg=1, cov=True)
slope, intercept = coeffs
delta_slope     = np.sqrt(cov[0, 0])
delta_intercept = np.sqrt(cov[1, 1])

print("=== Calibración ===")
print(f"  dist = ({slope:.5f} ± {delta_slope:.5f}) · duration  +  ({intercept:.3f} ± {delta_intercept:.3f})")
print(f"  Teórico HC-SR04: dist = duration / 58.0 = {1/58:.5f} · duration")

def us_a_cm(duration_us):
    return slope * duration_us + intercept

def delta_dist_cm(duration_us, ddur=1.0):
    return np.sqrt((delta_slope * duration_us)**2 +
                   (slope * ddur)**2 +
                   delta_intercept**2)

# ── Leer CSV del Arduino ────────────────────────────────────────────────────────
# El archivo tiene líneas con ## (comentarios) y líneas de datos: tiempo_ms, duration_us
# Ejemplo: 532595,3865.00

archivo = "mediciones.csv"   # <-- cambiá por el nombre de tu archivo

with open(archivo, 'r') as f:
    for i, linea in enumerate(f):
        print(repr(linea))
        if i > 10:
            break

datos_crudos = []
with open(archivo, 'r') as f:
    for linea in f:
        linea = linea.strip()
        if linea.startswith('##') or linea == '':
            continue                          # salteamos comentarios y vacías
        partes = linea.split(',')
        if len(partes) == 2:
            try:
                t_ms  = float(partes[0])
                dur   = float(partes[1])
                datos_crudos.append([t_ms, dur])
            except ValueError:
                continue

datos = np.array(datos_crudos)
tiempo_ms  = datos[:, 0]
duration   = datos[:, 1]

# ── Convertir a unidades físicas ───────────────────────────────────────────────
tiempo_s   = tiempo_ms / 1000.0              # ms → s
distancia_cm = us_a_cm(duration)             # µs → cm  (calibración experimental)
distancia_m  = distancia_cm / 100.0          # cm → m
delta_d_m    = delta_dist_cm(duration) / 100 # incerteza en m

print(f"\n=== Datos leídos: {len(tiempo_s)} puntos ===")
print(f"  Tiempo:    {tiempo_s[0]:.3f} s  →  {tiempo_s[-1]:.3f} s")
print(f"  Distancia: {distancia_m[0]:.4f} m  →  {distancia_m[-1]:.4f} m")

# ── Ajuste cuadrático x(t) = x0 + v0*t + 0.5*a*t² ────────────────────────────
def cinematica(t, x0, v0, a):
    return x0 + v0*t + 0.5*a*t**2

p0 = [distancia_m[0], 0.1, 0.1]
popt, pcov = curve_fit(cinematica, tiempo_s, distancia_m,
                       sigma=delta_d_m, absolute_sigma=True, p0=p0)

x0, v0, a = popt
delta_x0, delta_v0, delta_a = np.sqrt(np.diag(pcov))

print("\n=== Ajuste cinemático ===")
print(f"  x0 = ({x0:.4f} ± {delta_x0:.4f}) m")
print(f"  v0 = ({v0:.4f} ± {delta_v0:.4f}) m/s")
print(f"  a  = ({a:.4f} ± {delta_a:.4f}) m/s²")

# ── Gráfico ────────────────────────────────────────────────────────────────────
t_fit = np.linspace(tiempo_s[0], tiempo_s[-1], 300)
x_fit = cinematica(t_fit, *popt)

plt.figure(figsize=(8, 4))
plt.errorbar(tiempo_s, distancia_m, yerr=delta_d_m,
             fmt='o', markersize=4, color='steelblue',
             capsize=3, label='Datos', zorder=3)
plt.plot(t_fit, x_fit, 'r-', linewidth=1.5,
         label=f'Ajuste cuadrático  a = {a:.4f} m/s²')
plt.xlabel('Tiempo (s)')
plt.ylabel('Posición (m)')
plt.title('Posición del trineo vs tiempo')
plt.legend()
plt.tight_layout()
plt.savefig('ajuste_cinematico.png', dpi=150)
plt.show()