
import math

# Physical constants
c = 299792458
eps0 = 8.854e-12
mu0 = 4 * math.pi * 1e-7
h = 6.626e-34
hbar = h / (2 * math.pi)
k_B = 1.381e-23
R_Earth = 6.371e6

# Earth-ionosphere cavity parameters
f_schumann = 7.83  # Hz
A_Earth = 4 * math.pi * R_Earth**2

# Measured field amplitudes
E_measured = 1e-3  # V/m (1 mV/m)
B_measured = 0.5e-12  # T (0.5 pT)

# Energy density in EM field
u_E = eps0 * E_measured**2 / 2
u_B = B_measured**2 / (2 * mu0)
u_total = u_E + u_B
u_avg = u_total / 2  # time-averaged for sinusoidal

# Cavity volume
h_iono = 80e3  # ionosphere effective height
V_cavity = A_Earth * h_iono
E_total_cavity = u_avg * V_cavity

# Power input from lightning
N_lightning = 50  # flashes per second
E_lightning = 1e9  # J per lightning
f_coupling = 1e-6  # coupling fraction to SR
P_lightning_input = N_lightning * E_lightning * f_coupling

# Q factor and decay
Q = 6
tau_decay = Q / (math.pi * f_schumann)

# Wavelength and circumference
lambda_SR = c / f_schumann
circumference = 2 * math.pi * R_Earth

print("="*70)
print("SCHUMANN RESONANCE ENERGY DENSITY ANALYSIS")
print("="*70)
print(f"\nFundamental frequency: {f_schumann} Hz")
print(f"\nEnergy densities:")
print(f"  Electric (u_E): {u_E:.3e} J/m^3")
print(f"  Magnetic (u_B): {u_B:.3e} J/m^3")
print(f"  Peak total: {u_total:.3e} J/m^3")
print(f"  Time-averaged: {u_avg:.3e} J/m^3")
print(f"\nCavity geometry:")
print(f"  Earth surface area: {A_Earth:.3e} m^2")
print(f"  Effective cavity height: {h_iono/1000:.0f} km")
print(f"  Cavity volume: {V_cavity:.3e} m^3")
print(f"\nTotal EM energy in cavity: {E_total_cavity:.3e} J")
print(f"\nPower input from lightning:")
print(f"  Flash rate: {N_lightning}/s")
print(f"  Coupling fraction: {f_coupling:.0e}")
print(f"  Power input: {P_lightning_input:.2e} W")
print(f"  Power density: {P_lightning_input/A_Earth:.3e} W/m^2")
print(f"\nResonance properties:")
print(f"  Q factor: {Q}")
print(f"  Decay time: {tau_decay:.2f} s")
print(f"  Wavelength: {lambda_SR:.3e} m")
print(f"  Earth circumference: {circumference:.3e} m")
print(f"  lambda/circumference: {lambda_SR/circumference:.3f}")

# Additional calculations
print("\n" + "="*70)
print("THERMODYNAMIC ANALYSIS OF EARTH-IONOSPHERE SYSTEM")
print("="*70)

# Earth as blackbody radiator
T_Earth = 288  # K average surface temperature
sigma_B = 5.67e-8
P_blackbody = sigma_B * A_Earth * T_Earth**4
print(f"\nEarth thermal radiation:")
print(f"  Temperature: {T_Earth} K")
print(f"  Blackbody power: {P_blackbody:.3e} W")
print(f"  Power density: {sigma_B * T_Earth**4:.2f} W/m^2")

# Solar input
solar_constant = 1361  # W/m^2
A_cross = math.pi * R_Earth**2
P_solar_in = solar_constant * A_cross
P_solar_absorbed = P_solar_in * 0.7  # albedo ~0.3
print(f"\nSolar input:")
print(f"  Solar constant: {solar_constant} W/m^2")
print(f"  Incident power: {P_solar_in:.3e} W")
print(f"  Absorbed (70%): {P_solar_absorbed:.3e} W")

# Internal heat flow
P_internal = 47e12  # Earth's internal heat (W)
print(f"\nEarth internal heat: {P_internal:.3e} W")

# Telluric currents
print("\n" + "="*70)
print("TELLURIC CURRENT ANALYSIS")
print("="*70)

# Geomagnetic variation amplitudes
B_dot = 50e-9 / 3600  # ~50 nT variation over hour (T/s)
sigma_ground = 0.01  # ground conductivity S/m (varies widely)
d_z = 1e6  # depth scale for currents (m)

# Horizontal E-field from magnetic variation (motional emf)
# E = v x B where v = Omega x r for rotating Earth
Omega = 2 * math.pi / 86400  # angular velocity (rad/s)
v_surface = Omega * R_Earth  # tangential velocity
B_vert = 5e-5  # vertical component of Earth's B field
E_horizontal = v_surface * B_vert

print(f"Earth rotation velocity: {v_surface:.2f} m/s")
print(f"Horizontal E-field from rotation: {E_horizontal:.4e} V/m")

# Telluric current density
J_telluric = sigma_ground * E_horizontal
print(f"Ground conductivity (avg): {sigma_ground} S/m")
print(f"Telluric current density: {J_telluric:.3e} A/m^2")

# Total telluric current (crude estimate for outer shell)
A_telluric = 4 * math.pi * R_Earth * R_Earth * 0.3  # 30% of surface
I_total_telluric = J_telluric * A_telluric
print(f"Estimated total telluric current: {I_total_telluric:.3e} A")

# Power dissipation per unit area
P_telluric_density = J_telluric * E_horizontal
print(f"Power dissipation density: {P_telluric_density:.3e} W/m^2")

print("\n" + "="*70)
print("PIEZOELECTRIC EFFECT FROM SEISMIC/TIDAL ACTIVITY")
print("="*70)

# Earth's mechanical energy budget
E_seismic = 4e17  # annual seismic energy (J/year)
P_seismic = E_seismic / (365.25 * 86400)  # average power
print(f"Seismic energy release: {E_seismic:.2e} J/year")
print(f"Seismic power: {P_seismic:.3e} W")

# Tidal dissipation
P_tidal = 3.75e12  # W (from lunar-solar tides)
print(f"Tidal dissipation: {P_tidal:.3e} W")

# Piezoelectric coupling efficiency
# Quartz piezoelectric constant: d33 ~ 2.3e-12 C/N
# Assume 1% of rock is quartz, stress ~1 MPa
d_piezo = 2.3e-12  # C/N
stress_max = 1e6  # Pa (1 MPa)
E_piezo_density = (1/2) * 2.3e-12 * (1e6)**2  # J/m^3 (rough estimate)
print(f"\nPiezoelectric potential (quartz in crust):")
print(f"  Piezo constant d33: {d_piezo:.2e} C/N")
print(f"  Crustal stress: ~{stress_max/1e6:.0f} MPa")
print(f"  Estimated power density: {E_piezo_density:.3e} W/m^3")
V_crust = A_Earth * 35e3  # 35 km thick crust
print(f"  Total crustal volume: {V_crust:.3e} m^3")
# Assume 1% quartz by volume
f_quartz = 0.01
P_piezo_total = E_piezo_density * V_crust * f_quartz
print(f"  Theoretical max piezoelectric power (1% quartz): {P_piezo_total:.2e} W")
