"""Mainnet KEP1 input validation and model packing."""

from dataclasses import dataclass
from pathlib import Path
import struct

from blake3 import blake3

ROOT = Path(__file__).resolve().parent
MAINNET_DATASET_HASH = bytes.fromhex(
    "790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72"
)
ROW_BYTES = 785
PACKED_SIZE = 13000
SIGNED_NIBBLE = tuple(range(8)) + tuple(range(248, 256))
UNPACKED = tuple(bytes((SIGNED_NIBBLE[byte & 15], SIGNED_NIBBLE[byte >> 4]))
                 for byte in range(256))


def digest(data):
    return blake3(data).digest()


def weights_hash(packed):
    return digest(b"neb-model-weights" + packed)


@dataclass(frozen=True)
class Dataset:
    rows: bytes
    count: int


def load_datasets(path):
    data = Path(path).read_bytes()
    if digest(data) != MAINNET_DATASET_HASH:
        raise ValueError("neb-datasets.bin BLAKE3 does not match NEB mainnet")
    if data[:8] != b"NMDS" + struct.pack("<I", 2):
        raise ValueError("invalid NMDS header")
    offset = 8
    datasets = []
    for _ in range(2):
        if data[offset:offset + 4] != b"NMD2":
            raise ValueError("expected NMD2 dataset")
        architecture, count = struct.unpack_from("<II", data, offset + 4)
        offset += 12
        end = offset + count * ROW_BYTES
        if architecture != 1 or not count or end > len(data):
            raise ValueError("invalid KEP1 dataset")
        datasets.append(Dataset(data[offset:end], count))
        offset = end
    if offset != len(data):
        raise ValueError("trailing dataset data")
    return datasets


def unpack_weights(packed):
    if len(packed) != PACKED_SIZE:
        raise ValueError(f"KEP1 model must have {PACKED_SIZE} packed bytes")
    return b"".join(UNPACKED[value] for value in packed)
