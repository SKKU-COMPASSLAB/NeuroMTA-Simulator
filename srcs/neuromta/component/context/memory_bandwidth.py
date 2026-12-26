"""Offline DRAM bandwidth presets; lightweight execution never reads INI files.

Values are bytes/second per channel, obtained from pydramsim3's
get_bandwidth_from_dramsim_config(reference) / reference_channel_count.
One representative speed/bin is used per protocol, not a runtime reconstruction
of arbitrary custom configs. Divide by the processor clock only at configuration
time; do not round to an integer number of bytes/cycle.
GDDR5X uses the numeric tCK prefix (0.666 ns); its bundled value also includes
an inline annotation that pydramsim3's Python helper cannot parse directly.
"""

import os
import re


DRAM_PROTOCOL_REFERENCE_CONFIGS = {
    "DDR3": "DDR3_4Gb_x8_1600.ini",
    "DDR4": "DDR4_8Gb_x8_2400.ini",
    "GDDR5": "GDDR5_8Gb_x32.ini",
    "GDDR5X": "GDDR5X_8Gb_x32.ini",
    "GDDR6": "GDDR6_8Gb_x16.ini",
    "HBM": "HBM_4Gb_x128.ini",
    "HBM1": "HBM1_4Gb_x128.ini",
    "HBM2": "HBM2_8Gb_x128.ini",
    "HMC": "HMC_2GB_4Lx16.ini",
    "HMC2": "HMC2_8GB_4Lx16.ini",
    "LPDDR": "lpddr_2Gb_x16.ini",
    "LPDDR3": "LPDDR3_8Gb_x32_1600.ini",
    "LPDDR4": "LPDDR4_8Gb_x16_2400.ini",
}

DRAM_PROTOCOL_PEAK_BYTES_PER_SECOND = {
    "DDR3": 12_800_000_000.0,
    "DDR4": 19_277_108_433.73494,
    "GDDR5": 47_976_011_994.003,
    "GDDR5X": 48_048_048_048.04804,
    "GDDR6": 48_484_848_484.84849,
    "HBM": 16_000_000_000.0,
    "HBM1": 16_000_000_000.0,
    "HBM2": 32_000_000_000.0,
    "HMC": 10_000_000_000.0,
    "HMC2": 10_000_000_000.0,
    "LPDDR": 3_333_333_333.3333335,
    "LPDDR3": 12_800_000_000.0,
    "LPDDR4": 4_819_277_108.433735,
    # "LPDDR4": 19_277_108_433.73494,
}

_PROTOCOL_PATTERN = re.compile(
    r"(?<![A-Z0-9])(" + "|".join(sorted(
        DRAM_PROTOCOL_PEAK_BYTES_PER_SECOND, key=len, reverse=True)) + r")(?![A-Z0-9])")


def dram_protocol_from_config_name(config_path):
    """Identify one known protocol token in a basename, without filesystem I/O.

    Longest token and word boundaries avoid treating LPDDR4 as DDR4, HBM2 as
    HBM1, or a future unsupported generation as an older one. Ambiguous names
    containing different protocols use the caller's default bandwidth.
    """
    if config_path is None:
        return None
    basename = os.fspath(config_path).replace("\\", "/").rsplit("/", 1)[-1].upper()
    protocols = set(_PROTOCOL_PATTERN.findall(basename))
    return protocols.pop() if len(protocols) == 1 else None
