"""Paths, electrode order, and sampling rate shared by the loaders and scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "datasets"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

CLASS_NAMES = ['AD', 'FTD', 'CN', 'MCI']
SAMPLING_RATE = 256

# 10-20 order of the 19 channels that every script expects
CHANNEL_NAMES = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz'
]

# positions on a unit sphere
CHANNEL_COORDS_10_20 = {
    'Fp1': (-0.30, 0.95, -0.03), 'Fp2': (0.30, 0.95, -0.03),
    'F3': (-0.55, 0.67, 0.50),   'F4': (0.55, 0.67, 0.50),
    'C3': (-0.71, 0.00, 0.71),   'C4': (0.71, 0.00, 0.71),
    'P3': (-0.55, -0.67, 0.50),  'P4': (0.55, -0.67, 0.50),
    'O1': (-0.30, -0.95, -0.03), 'O2': (0.30, -0.95, -0.03),
    'F7': (-0.81, 0.59, -0.03),  'F8': (0.81, 0.59, -0.03),
    'T3': (-0.95, 0.00, -0.31),  'T4': (0.95, 0.00, -0.31),
    'T5': (-0.81, -0.59, -0.03), 'T6': (0.81, -0.59, -0.03),
    'Fz': (0.00, 0.72, 0.69),    'Cz': (0.00, 0.00, 1.00),
    'Pz': (0.00, -0.72, 0.69)
}
