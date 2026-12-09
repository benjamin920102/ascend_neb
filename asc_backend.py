"""Ascend ACL bindings for the NPU KEP1 scanner."""

import ctypes as C
import os
import struct

from kep1 import PACKED_SIZE, ROOT, digest

MAX_BATCH = 16
RESULT_BYTES = 128
PROFILE_STAGES = ("stream", "cube_fwd", "cube_bwd", "prepare", "prepare_bwd", "finish")


class Ascend:
    def __init__(self, device):
        self.handle = None
        self.profile = os.environ.get("NEB_CUBE_PROFILE") == "1"
        self.lib = C.CDLL(str(ROOT / "build/libneb_kep1_aic_batch.so"))
        if not hasattr(self.lib, "neb_scan_combined_digests"):
            raise RuntimeError("Rebuild the Combined Ticket library with bash build.sh.")
        create = getattr(self.lib, "neb_create_vector", None)
        if create is None:
            raise RuntimeError("Ascend library predates AIV support. Rebuild with bash build.sh.")
        create.argtypes = [C.c_int]
        create.restype = C.c_void_p
        self.lib.neb_last_error.argtypes = []
        self.lib.neb_last_error.restype = C.c_char_p
        self.lib.neb_upload.argtypes = [C.c_void_p, C.c_uint32, C.c_char_p, C.c_uint32]
        self.lib.neb_upload.restype = C.c_int
        self.lib.neb_scan_combined_digests.argtypes = [
            C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p, C.c_uint32, C.c_void_p,
            C.POINTER(C.c_float),
        ]
        self.lib.neb_scan_combined_digests.restype = C.c_int
        self.lib.neb_batch_limit.argtypes = [C.c_void_p]
        self.lib.neb_batch_limit.restype = C.c_uint32
        self.lib.neb_destroy.argtypes = [C.c_void_p]
        self.lib.neb_destroy.restype = None
        self.handle = create(device)
        if not self.handle:
            self._raise_error()
        self.batch_limit = self.lib.neb_batch_limit(self.handle)

    def _raise_error(self):
        raise RuntimeError(self.lib.neb_last_error().decode())

    def close(self):
        if self.handle:
            self.lib.neb_destroy(self.handle)
            self.handle = None

    def setup(self, datasets):
        for slot, dataset in enumerate(datasets):
            if self.lib.neb_upload(self.handle, slot, dataset.rows, dataset.count):
                self._raise_error()

    def tickets(self, models, prefix, nonces, target):
        if (len(prefix) != 76 or not 1 <= len(nonces) <= self.batch_limit
                or nonces.step != 1 or not 0 <= nonces.start < nonces.stop <= 1 << 32):
            raise ValueError("invalid KEP1 batch or header")
        if tuple(slot for slot, _ in models) != (0, 1):
            raise ValueError("combined KEP1 batch needs model slots 0 and 1 in order")
        (_, weights0), (_, weights1) = models
        if len(weights0) != PACKED_SIZE * 2 or len(weights1) != PACKED_SIZE * 2:
            raise ValueError("invalid unpacked KEP1 model size")
        control = prefix + struct.pack("<I", nonces.start)
        count = len(nonces)
        plane_bytes = RESULT_BYTES * count
        output = (C.c_uint8 * (2 * plane_bytes))()
        stages = len(PROFILE_STAGES)
        lane_times = (C.c_float * (2 * stages))() if self.profile else None
        if self.lib.neb_scan_combined_digests(self.handle, weights0, weights1, control, count, output, lane_times):
            self._raise_error()
        results = []
        for index, nonce in enumerate(nonces):
            first = index * RESULT_BYTES
            second = plane_bytes + first
            digest0 = bytes(output[first:first + 32])
            digest1 = bytes(output[second:second + 32])
            key = digest(prefix + struct.pack("<I", nonce))
            ticket = digest(digest0 + digest1 + key)
            results.append((ticket, int.from_bytes(ticket, "little") <= target))
        timing = None
        if lane_times is not None:
            timing = tuple(lane_times[i] + lane_times[stages + i] for i in range(stages))
        return results, timing

    def hits(self, models, prefix, nonces, target):
        results, timing = self.tickets(models, prefix, nonces, target)
        hits = [nonce for nonce, (_, hit) in zip(nonces, results) if hit]
        return hits, timing
