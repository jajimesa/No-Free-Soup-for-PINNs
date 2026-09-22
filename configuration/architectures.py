from equations import (
    AllenCahn, AllenCahnHC,
    Burgers, BurgersHC,
    Convection, ConvectionHC,
    Heat, HeatHC,
    Helmholtz, HelmholtzHC,
    SchrodingerNL, SchrodingerNLHC,
)

""" OLD ARCHITECTURES
A1 = [2] + [64]  * 2 + [1]  # Shallow
A2 = [2] + [64]  * 4 + [1]  # Standard
A3 = [2] + [64]  * 8 + [1]  # Deep
A4 = [2] + [256] * 8 + [1]  # Overparametrised

B1 = [2] + [64]  * 2 + [2]  # Shallow    (dual output, e.g. Schrödinger)
B2 = [2] + [64]  * 4 + [2]  # Standard
B3 = [2] + [64]  * 8 + [2]  # Deep
B4 = [2] + [256] * 8 + [2]  # Overparametrised

C1 = [3] + [64]  * 2 + [2]  # Shallow    (dual output + Fourier features, Schrödinger HC)
C2 = [3] + [64]  * 4 + [2]  # Standard
C3 = [3] + [64]  * 8 + [2]  # Deep
C4 = [3] + [256] * 8 + [2]  # Overparametrised

D1 = [17] + [64]  * 2 + [1]  # Shallow   (single output + explicit Fourier harmonics, Convection HC)
D2 = [17] + [64]  * 4 + [1]  # Standard
D3 = [17] + [64]  * 8 + [1]  # Deep
D4 = [17] + [256] * 8 + [1]  # Overparametrised

E1 = [16] + [64]  * 2 + [1]  # Shallow   (single output + 2D Fourier harmonics per axis, Helmholtz HC)
E2 = [16] + [64]  * 4 + [1]  # Standard
E3 = [16] + [64]  * 8 + [1]  # Deep
E4 = [16] + [256] * 8 + [1]  # Overparametrised
"""

A1 = [2] + [64]  * 4 + [1]  # Narrow
A2 = [2] + [128] * 4 + [1]  # Standard
A3 = [2] + [256] * 4 + [1]  # Wide
A4 = [2] + [512] * 4 + [1]  # Overparametrised

B1 = [2] + [64]  * 4 + [2]  # Narrow           (dual output, e.g. Schrödinger)
B2 = [2] + [128] * 4 + [2]  # Standard
B3 = [2] + [256] * 4 + [2]  # Wide
B4 = [2] + [512] * 4 + [2]  # Overparametrised

C1 = [3] + [64]  * 4 + [2]  # Narrow           (dual output + Fourier features, Schrödinger HC)
C2 = [3] + [128] * 4 + [2]  # Standard
C3 = [3] + [256] * 4 + [2]  # Wide
C4 = [3] + [512] * 4 + [2]  # Overparametrised

D1 = [17] + [64]  * 4 + [1]  # Narrow          (single output + explicit Fourier harmonics, Convection HC)
D2 = [17] + [128] * 4 + [1]  # Standard
D3 = [17] + [256] * 4 + [1]  # Wide
D4 = [17] + [512] * 4 + [1]  # Overparametrised

E1 = [16] + [64]  * 4 + [1]  # Narrow          (single output + 2D Fourier harmonics per axis, Helmholtz HC)
E2 = [16] + [128] * 4 + [1]  # Standard
E3 = [16] + [256] * 4 + [1]  # Wide
E4 = [16] + [512] * 4 + [1]  # Overparametrised

ARCHITECTURES = {
    "A1": A1,
    "A2": A2,
    "A3": A3,
    "A4": A4,
    "B1": B1,
    "B2": B2,
    "B3": B3,
    "B4": B4,
    "C1": C1,
    "C2": C2,
    "C3": C3,
    "C4": C4,
    "D1": D1,
    "D2": D2,
    "D3": D3,
    "D4": D4,
    "E1": E1,
    "E2": E2,
    "E3": E3,
    "E4": E4,
}

# Every PROBLEM_ARCHS entry lists its four architectures in this order, so a size
# name indexes into whichever family the problem uses.
""" OLD ARCHITECTURES
ARCH_SIZES = ("shallow", "standard", "deep", "overparametrised")
"""
ARCH_SIZES = ("narrow", "standard", "wide", "overparametrised")

SINGLE_OUTPUT_ARCHS           = ["A1", "A2", "A3", "A4"]
DUAL_OUTPUT_ARCHS             = ["B1", "B2", "B3", "B4"]
FOURIER_DUAL_OUTPUT_ARCHS     = ["C1", "C2", "C3", "C4"]
FOURIER_SINGLE_OUTPUT_ARCHS   = ["D1", "D2", "D3", "D4"]
FOURIER2D_SINGLE_OUTPUT_ARCHS = ["E1", "E2", "E3", "E4"]

PROBLEM_ARCHS = {
    "burgers":        SINGLE_OUTPUT_ARCHS,
    "heat":           SINGLE_OUTPUT_ARCHS,
    "convection":     SINGLE_OUTPUT_ARCHS,
    "allen_cahn":     SINGLE_OUTPUT_ARCHS,
    "helmholtz":      SINGLE_OUTPUT_ARCHS,
    "burgers_hc":     SINGLE_OUTPUT_ARCHS,
    "heat_hc":        SINGLE_OUTPUT_ARCHS,
    "convection_hc":  FOURIER_SINGLE_OUTPUT_ARCHS,
    "allen_cahn_hc":  SINGLE_OUTPUT_ARCHS,
    "helmholtz_hc":   FOURIER2D_SINGLE_OUTPUT_ARCHS,
    "schrodinger":    DUAL_OUTPUT_ARCHS,
    "schrodinger_hc": FOURIER_DUAL_OUTPUT_ARCHS,
}

PROBLEMS = {
    "burgers": Burgers,
    "heat": Heat,
    "convection": Convection,
    "allen_cahn": AllenCahn,
    "helmholtz": Helmholtz,
    "schrodinger": SchrodingerNL,
    "burgers_hc": BurgersHC,
    "heat_hc": HeatHC,
    "convection_hc": ConvectionHC,
    "allen_cahn_hc": AllenCahnHC,
    "helmholtz_hc": HelmholtzHC,
    "schrodinger_hc": SchrodingerNLHC,
}

PROBLEM_KEYS = {cls: key for key, cls in PROBLEMS.items()}
