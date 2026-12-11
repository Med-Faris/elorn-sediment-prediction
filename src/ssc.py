"""Turbidity to suspended sediment concentration (SSC).

Rating curve provided by Cerema (Pont ar Bled, flood of 14-18 Feb 2020, r = 0.874):
    SSC (mg/L) = 2.5019 * turbidity (FTU) + 18.79
We assume FTU ≈ NTU to apply it to the EB probe.
"""
import numpy as np

SLOPE = 2.5018726
INTERCEPT = 18.789561


def turbidity_to_ssc(ntu, slope=SLOPE, intercept=INTERCEPT):
    """Turbidity (NTU) -> SSC (mg/L)."""
    return slope * np.asarray(ntu) + intercept
