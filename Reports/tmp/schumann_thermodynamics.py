
import math

# Physical constants
c = 299792458
eps0 = 8.854e-12
mu0 = 4 * math.pi * 1e-7
h = 6.626e-34
hbar = h / (2 * math.pi)
k_B = 1.381e-23
sigma_B = 5.67e-8
R_Earth = 6.371e6
A_Earth = 4 * math.pi * R_Earth**2

print("="*70)
print("THERMODYNAMIC LIMITS AND MAXIMUM POWER EXTRACTION")
print("="*70)

# Schumann Resonance - Power Balance
P_lightning_SR = 5e4  # W - power input to SR system
Q_SR = 6
f_SR = 7.83  # Hz
tau_SR = Q_SR / (math.pi * f_SR)  # residence time

print("\n" + "="*70)
print("SCHUMANN RESONANCE - MAXIMUM EXTRACTION")
print("="*70)
print(f"Power input to SR system: {P_lightning_SR:.2e} W")
print(f"Residence time: {tau_SR:.3f} s")
print(f"Steady-state energy in cavity: E = P_in * tau = {P_lightning_SR * tau_SR:.2e} J")

# At steady state, extracted power cannot exceed input power
P_max_SR_extraction = P_lightning_SR
print(f"\nFUNDAMENTAL LIMIT: P_extracted <= P_in")
print(f"Maximum extractable power: {P_max_SR_extraction:.2e} W")
print(f"Per unit area: {P_max_SR_extraction / A_Earth:.3e} W/m^2")

# For comparison to human energy use
P_world = 18e12  # World energy consumption ~18 TW
print(f"\nWorld energy consumption: {P_world:.2e} W = {P_world/1e12:.1f} TW")
print(f"SR max extraction / World consumption: {P_max_SR_extraction / P_world:.6f} = {P_max_SR_extraction/P_world*100:.4f}%")

# Carnot Efficiency Limits
print("\n" + "="*70)
print("CARNOT EFFICIENCY ANALYSIS")
print("="*70)

# Earth-ionosphere as heat engine
T_hot = 288  # Earth surface temperature (K)
T_cold = 200  # Ionosphere temperature (effective radiative sink, K)
eta_Carnot = 1 - T_cold / T_hot
print(f"T_hot (Earth surface): {T_hot} K")
print(f"T_cold (ionosphere): {T_cold} K")
print(f"Carnot efficiency: {eta_Carnot:.3f} = {eta_Carnot*100:.1f}%")

# But the SR system isn't a traditional heat engine
# The "hot reservoir" is the lightning-heated atmosphere
# The "cold reservoir" is the ionosphere radiative sink

# Available power from thermal gradients
P_solar = 1.215e17  # W absorbed solar
P_thermal_gradient = 0.01 * P_solar  # 1% from atmospheric gradients
print(f"\nAtmospheric thermal gradient power: ~{P_thermal_gradient:.2e} W")
print(f"Max extractable (Carnot-limited): {P_thermal_gradient * eta_Carnot:.2e} W")

# Maximum Power Transfer Theorem
print("\n" + "="*70)
print("IMPEDANCE MATCHING - MAXIMUM POWER TRANSFER")
print("="*70)

# Schumann cavity impedance
Z_SR = 377  # Free space impedance (ohms)
# Practical coupling would need impedance matching
# Maximum power transfer when load impedance = source impedance

# For a resonant system, Q factor determines bandwidth
BW_SR = f_SR / Q_SR
print(f"Cavity impedance (free space): ~{Z_SR} ohms")
print(f"Bandwidth: BW = f/Q = {BW_SR:.3f} Hz")
print(f"Quality factor: Q = {Q_SR}")

# Antenna coupling efficiency
# For Hertzian dipole, maximum capture area
lambda_SR = c / f_SR
A_capture = (lambda_SR**2) / (4 * math.pi)
print(f"\nSchumann wavelength: {lambda_SR:.3e} m")
print(f"Antenna capture area: {A_capture:.3e} m^2")
print(f"Power available per antenna: {P_lightning_SR/A_Earth * A_capture:.3e} W")

# Telluric Current - Maximum Extraction
print("\n" + "="*70)
print("TELLURIC CURRENTS - MAXIMUM EXTRACTION")
print("="*70)

# Earth's rotation-induced motional emf
Omega = 2 * math.pi / 86400
v_surface = Omega * R_Earth
B_vert = 5e-5  # T

# Maximum induced voltage around Earth's circumference
V_max = v_surface * B_vert * 2 * R_Earth  # rough estimate
print(f"Earth rotation velocity: {v_surface:.2f} m/s")
print(f"Vertical B-field: {B_vert:.1e} T")
print(f"Estimated motional emf: {V_max:.2e} V")

# Conductance of Earth
sigma_avg = 0.01  # S/m (varies 10^-5 to 1)
L_depth = 1e6  # effective depth

# Telluric power dissipation (this is what we compete with)
P_telluric_dissipation = 5e-6  # W/m^2 from earlier calculation
P_telluric_total = P_telluric_dissipation * A_Earth
print(f"\nTelluric power dissipation (natural): {P_telluric_total:.2e} W")
print(f"Per unit area: {P_telluric_dissipation:.3e} W/m^2")

# To extract this power, we need electrodes spaced ~1km apart
# with ground resistance of ~1 ohm
V_extract = 0.1  # extraction voltage (V)
R_extraction = V_extract**2 / (P_telluric_dissipation * 1e6)  # for 1 km² area
print(f"\nFor 1 km² area at {V_extract}V extraction:")
print(f"  Available power: {P_telluric_dissipation * 1e6:.2f} W")
print(f"  Required electrode conductance: {1/R_extraction:.2e} S")

# Piezoelectric - Maximum from Seismic/Tidal
print("\n" + "="*70)
print("PIEZOELECTRIC - MAXIMUM EXTRACTION")
print("="*70)

P_seismic = 1.268e10  # W annual seismic
P_tidal = 3.75e12  # W tidal dissipation

# Coupling to piezoelectric:
# Only a fraction of this is in compressional waves that can be harvested
f_compressional = 0.3  # fraction of seismic energy in P-waves
f_harvestable = 0.01  # practical harvesting fraction
P_piezo_max = P_seismic * f_compressional * f_harvestable
print(f"Seismic power: {P_seismic:.2e} W")
print(f"Compressional wave fraction: {f_compressional}")
print(f"Practical harvest fraction: {f_harvestable}")
print(f"Maximum piezoelectric harvest: {P_piezo_max:.2e} W")

# Tidal piezoelectric (ocean tides through seafloor)
P_tidal_piezo = P_tidal * 0.001  # 0.1% conversion
print(f"\nTidal power: {P_tidal:.2e} W")
print(f"Max tidal piezoelectric: {P_tidal_piezo:.2e} W")

# Grand Total Maximum Extraction
print("\n" + "="*70)
print("GRAND TOTAL MAXIMUM EXTRACTION")
print("="*70)
P_total_max = P_lightning_SR + P_piezo_max + P_tidal_piezo + P_telluric_total
print(f"Schumann Resonance: {P_lightning_SR:.2e} W")
print(f"Piezoelectric (seismic): {P_piezo_max:.2e} W")
print(f"Piezoelectric (tidal): {P_tidal_piezo:.2e} W")
print(f"Telluric currents: {P_telluric_total:.2e} W")
print(f"\nTOTAL MAXIMUM: {P_total_max:.2e} W = {P_total_max/1e12:.4f} TW")
print(f"World consumption: {P_world/1e12:.1f} TW")
print(f"Ratio: {P_total_max/P_world*100:.4f}%")

# COMPARISON: What IS viable?
print("\n" + "="*70)
print("PRACTICAL SCALE COMPARISON")
print("="*70)
print(f"Small town power needs: ~10 MW = 1e7 W")
print(f"Large city power needs: ~10 GW = 1e10 W")
print(f"\nMax SR extraction ({P_lightning_SR:.0e} W) could power:")
print(f"  ~{int(P_lightning_SR/1e6)} cities of 10,000 people")
print(f"\nBut SR is {P_lightning_SR/P_world*100:.6f}% of world consumption")

# Heat Pump Analogy
print("\n" + "="*70)
print("COUPLING EFFICIENCY - THE REAL BOTTLENECK")
print("="*70)

# The "low energy density" is NOT the fundamental problem
# The coupling mechanism is the problem

# For comparison, solar is ~1000 W/m² (noon)
# SR is ~1e-10 W/m² (input)
# Ratio: 1e13 times less solar flux

flux_SR = P_lightning_SR / A_Earth
flux_solar = 1000  # W/m² at noon
flux_wind = 100  # W/m² (typical wind power density)
flux_tidal = 2  # W/m² (tidal energy density)

print(f"Available power flux densities:")
print(f"  Solar (noon): {flux_solar:.0e} W/m²")
print(f"  Wind (moderate): {flux_wind:.0e} W/m²")
print(f"  Tidal: {flux_tidal:.2e} W/m²")
print(f"  Schumann resonance: {flux_SR:.3e} W/m²")
print(f"\nSR is {flux_SR/flux_solar:.0e} times weaker than solar")
print(f"SR is {flux_SR/flux_tidal:.0e} times weaker than tidal")

# But energy density doesn't determine if extraction is possible
# It determines the infrastructure cost

# The FUNDAMENTAL question: Conservation of Energy
print("\n" + "="*70)
print("CONSERVATION OF ENERGY - THE DEFINITIVE LIMIT")
print("="*70)
print("Whatever we extract must come from EXISTING energy flows")
print("We cannot extract more than nature dissipates in these processes")
print(f"\nLightning → SR: {P_lightning_SR:.2e} W (FIXED by physics)")
print(f"Seismic: {P_seismic:.2e} W (FIXED by tidal forcing)")
print(f"Tidal: {P_tidal:.2e} W (FIXED by Moon-Earth dynamics)")
print(f"\nThis is the ironclad limit. No engineering can exceed it.")

# Quantum Effects Check
print("\n" + "="*70)
print("QUANTUM MECHANICAL CONSTRAINTS")
print("="*70)

# Photon energy at 7.83 Hz
E_photon_SR = h * 7.83
T_thermal = 288
E_thermal = k_B * T_thermal
print(f"Photon energy at 7.83 Hz: {E_photon_SR:.3e} J = {E_photon_SR/k_B:.6f} K")
print(f"Thermal energy at 288K: {E_thermal:.3e} J")
print(f"Ratio: {E_photon_SR/E_thermal:.3e}")
print("\nSchumann photons are ~10^15 times weaker than thermal kT")
print("No quantum amplification can beat this fundamental ratio")

# Zero-point energy consideration
f_ZPE = 1e6  # hypothetical ZPE frequency cutoff (Hz)
E_ZPE = (1/2) * h * f_ZPE
print(f"\nZero-point energy (f=1 MHz cutoff): {E_ZPE:.3e} J")
print(f"Ratio to kT: {E_ZPE/E_thermal:.2e}")
print("ZPE extraction is not viable - Casimir/ZPE requires gradient")
