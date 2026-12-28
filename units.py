"""Quantities, units and plausible ranges. A label is a pair (quantity, unit). unit_value = a * base_value + b."""
import numpy as np

AF = {'degC': (1, 0), 'degF': (1.8, 32), 'K': (1, 273.15)}
VP = {'hPa': (1, 0), 'kPa': (.1, 0), 'mmHg': (1 / 1.33322, 0)}
CONV = {
    'T':    AF, 'Td': AF,
    'RH':   {'%': (1, 0), 'frac': (.01, 0)},
    'e':    VP, 'es': VP, 'VPD': VP,
    'w':    {'g/kg': (1, 0), 'kg/kg': (1e-3, 0)},
    'rho':  {'kg/m3': (1, 0), 'g/m3': (1e3, 0)},
    'p':    {'hPa': (1, 0), 'kPa': (.1, 0), 'mmHg': (1 / 1.33322, 0), 'inHg': (1 / 33.8639, 0)},
    'v':    {'m/s': (1, 0), 'km/h': (3.6, 0), 'mph': (2.23694, 0), 'kn': (1.94384, 0)},
    'G':    {'W/m2': (1, 0), 'kW/m2': (1e-3, 0)},
    'P':    {'W': (1, 0), 'kW': (1e-3, 0), 'MW': (1e-6, 0)},
    'Q':    {'var': (1, 0), 'kvar': (1e-3, 0)},
    'S':    {'VA': (1, 0), 'kVA': (1e-3, 0)},
    'V':    {'V': (1, 0), 'kV': (1e-3, 0), 'mV': (1e3, 0)},
    'I':    {'A': (1, 0), 'mA': (1e3, 0)},
    'PF':   {'frac': (1, 0), '%': (100, 0)},
    'f':    {'Hz': (1, 0)},
    'flow': {'m3/h': (1, 0), 'L/min': (1000 / 60, 0), 'L/s': (1 / 3.6, 0)},
    'tau':  {'Nm': (1, 0), 'kNm': (1e-3, 0), 'lbft': (.737562, 0)},
    'om':   {'rpm': (1, 0), 'rad/s': (2 * np.pi / 60, 0)},
    'ph':   {'bar': (1, 0), 'MPa': (.1, 0), 'psi': (14.5038, 0)},
    'CO2':  {'ppm': (1, 0), '%': (1e-4, 0)},
    'lux':  {'lx': (1, 0), 'klx': (1e-3, 0)},
    'SOC':  {'%': (1, 0), 'frac': (.01, 0)},
    'E':    {'Wh': (1, 0), 'kWh': (1e-3, 0), 'MJ': (3.6e-3, 0)},
}
# sensor specification in the base unit: hard range (values outside are impossible) and typical range
SPEC = {
    'T': (-60, 200, -5, 60), 'Td': (-60, 60, -15, 24), 'RH': (0, 105, 20, 100), 'e': (0, 250, 1, 35), 'es': (0, 250, 2, 60), 'VPD': (0, 150, 0, 30),
    'w': (0, 60, 1, 18), 'rho': (.8, 1.6, 1.05, 1.35), 'p': (500, 1100, 920, 1040), 'v': (0, 80, 0, 15), 'G': (-30, 1700, 0, 1000),
    'P': (-1e9, 1e9, 1e1, 1e6), 'Q': (-1e9, 1e9, 1e1, 1e6), 'S': (0, 1e9, 1e1, 1e6), 'V': (0, 1e5, 10, 800), 'I': (-1e4, 1e4, .05, 500),
    'PF': (-1.01, 1.01, .3, 1), 'f': (45, 65, 49.9, 60.1), 'flow': (-50, 2e5, .3, 1e4), 'tau': (-1e5, 1e5, 1, 500), 'om': (-3e4, 3e4, 10, 5e3),
    'ph': (-1, 1000, .5, 250), 'CO2': (100, 2e4, 350, 2000), 'lux': (0, 2e5, 0, 5e4), 'SOC': (0, 101, 20, 100), 'E': (0, 1e13, 1e2, 1e9)}
QTY = list(CONV); NQ = len(QTY); QI = {q: i for i, q in enumerate(QTY)}
LAB = [(q, u) for q in QTY for u in CONV[q]]; NL = len(LAB); LI = {l: i for i, l in enumerate(LAB)}
LQ = np.array([QI[q] for q, _ in LAB]); LA = np.array([CONV[q][u][0] for q, u in LAB], float); LB = np.array([CONV[q][u][1] for q, u in LAB], float)
NAME = {'T': 'Temperature', 'Td': 'Dew point', 'RH': 'Relative humidity', 'e': 'Vapor pressure', 'es': 'Saturation pressure', 'VPD': 'Vapor deficit', 'w': 'Mixing ratio', 'rho': 'Air density',
        'p': 'Air pressure', 'v': 'Speed', 'G': 'Irradiance', 'P': 'Active power', 'Q': 'Reactive power', 'S': 'Apparent power', 'V': 'Voltage', 'I': 'Current', 'PF': 'Power factor', 'f': 'Frequency',
        'flow': 'Flow rate', 'tau': 'Torque', 'om': 'Rotation speed', 'ph': 'Fluid pressure', 'CO2': 'CO$_2$', 'lux': 'Illuminance', 'SOC': 'State of charge', 'E': 'Energy'}
to_unit = lambda l, x: LA[l] * x + LB[l]
to_base = lambda l, x: (x - LB[l]) / LA[l]
