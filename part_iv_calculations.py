import numpy as np
import math

# GOPH 547 Midterm 2 - Part IV Questions ###
####Vairiables###

G = 6.674e-11                  # m^3 kg^-1 s^-2
rho_B = 1750.0                 # kg/m^3
rho_B_gcc = 1.75               # g/cm^3
datum = 1500.0                 # m
dx = 50.0                      # m
dy = 50.0                      # m

x = np.array([0, 50, 100, 150, 200], dtype=float)
y = np.array([0, 50, 100, 150, 200], dtype=float)

gz = np.array([
    [4,   367, 466, 404, 3],
    [364, 820, 882, 731, 379],
    [524, 864, 1059, 884, 458],
    [402, 688, 806, 713, 354],
    [1,   397, 483, 386, 10]
], dtype=float)

elev = np.array([
    [1666, 1593, 1412, 1096, 1450],
    [1065, 1912, 1346, 1782, 1497],
    [1271, 1099, 1700, 1155, 1847],
    [1541, 1982, 1754, 1335, 1793],
    [1268, 1657, 1376, 1400, 1529]
], dtype=float)


# Part IV (a)####

x_obs = 150.0
y_obs = 150.0
z_obs = 1335.0

delta_z = datum - z_obs

free_air_mgal = -0.3086 * delta_z
bouguer_plate_mgal = 0.04193 * rho_B_gcc * delta_z

terrain_contribs_si = []

for iy in range(4):
    for ix in range(4):
        z1 = elev[iy, ix]
        z2 = elev[iy, ix + 1]
        z3 = elev[iy + 1, ix]
        z4 = elev[iy + 1, ix + 1]

        z_bar = (z1 + z2 + z3 + z4) / 4.0
        V = dx * dy * (z_bar - datum)
        m = rho_B * V

        x_c = (x[ix] + x[ix + 1]) / 2.0
        y_c = (y[iy] + y[iy + 1]) / 2.0
        z_c = (z_bar + datum) / 2.0

        rx = x_c - x_obs
        ry = y_c - y_obs
        rz = z_c - z_obs
        r = math.sqrt(rx**2 + ry**2 + rz**2)

        dg_si = 0.0 if r == 0 else G * m * rz / (r**3)
        terrain_contribs_si.append(dg_si)

terrain_total_si = sum(terrain_contribs_si)
terrain_total_mgal = terrain_total_si / 1e-5


## Part IV (b)####

corners = gz[0, 0] + gz[0, -1] + gz[-1, 0] + gz[-1, -1]
edges = (
    gz[0, 1:-1].sum() +
    gz[-1, 1:-1].sum() +
    gz[1:-1, 0].sum() +
    gz[1:-1, -1].sum()
)
interior = gz[1:-1, 1:-1].sum()

integral_mgal_m2 = (dx * dy / 4.0) * (corners + 2.0 * edges + 4.0 * interior)
integral_si = integral_mgal_m2 * 1e-5
mass_excess = integral_si / (2.0 * math.pi * G)

max_grad = -1.0
max_location = None
gradient_results = []

for iy in range(1, 4):
    for ix in range(1, 4):
        dgdx = (gz[iy, ix + 1] - gz[iy, ix - 1]) / (2.0 * dx)
        dgdy = (gz[iy + 1, ix] - gz[iy - 1, ix]) / (2.0 * dy)
        grad_mag = math.sqrt(dgdx**2 + dgdy**2)

        gradient_results.append((x[ix], y[iy], dgdx, dgdy, grad_mag))

        if grad_mag > max_grad:
            max_grad = grad_mag
            max_location = (float(x[ix]), float(y[iy]))

g_max = gz.max()
smith_depth = g_max / max_grad

## Part IV(d) Bonus ####

dz = 50.0
ny, nx = gz.shape
kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
KX, KY = np.meshgrid(kx, ky)
K = np.sqrt(KX**2 + KY**2)

Gk = np.fft.fft2(gz)
gz_up = np.real(np.fft.ifft2(Gk * np.exp(-K * dz)))
gz_down = np.real(np.fft.ifft2(Gk * np.exp(K * dz)))


# Results ###

print("Part IV(a)")
print(f"Observation point: X = {x_obs:.0f} m, Y = {y_obs:.0f} m")
print(f"Observation elevation z = {z_obs:.1f} m")
print(f"Datum elevation z_d = {datum:.1f} m")
print(f"Delta z = z_d - z = {delta_z:.1f} m")
print()
print(f"Free-air correction      = {free_air_mgal:.4f} mGal")
print(f"Bouguer plate correction = {bouguer_plate_mgal:.4f} mGal")
print(f"Terrain correction       = {terrain_total_mgal:.6f} mGal")
print()


print("Part IV(b)")
print(f"2D trapezoidal integral of gz dA = {integral_mgal_m2:.4f} mGal·m^2")
print(f"2D trapezoidal integral of gz dA = {integral_si:.6f} m^3/s^2")
print(f"Estimated excess mass            = {mass_excess:.6e} kg")
print()
print("Horizontal derivatives at interior points:")
for X, Y, dgdx, dgdy, grad_mag in gradient_results:
    print(
        f"(X, Y) = ({X:.0f}, {Y:.0f}) m : "
        f"dg/dx = {dgdx:.4f} mGal/m, "
        f"dg/dy = {dgdy:.4f} mGal/m, "
        f"|grad| = {grad_mag:.4f} mGal/m"
    )
print()
print(f"Maximum horizontal derivative = {max_grad:.4f} mGal/m")
print(f"Location of maximum derivative = {max_location}")
print(f"Maximum anomaly g_max          = {g_max:.4f} mGal")
print(f"Smith depth estimate           = {smith_depth:.4f} m")
print()

print("Part IV(d) Bonus")
print(f"Upward continued value at (50,50,1550)   = {gz_up[1,1]:.4f} mGal")
print(f"Downward continued value at (50,50,1450) = {gz_down[1,1]:.4f} mGal")
