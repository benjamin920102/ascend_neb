"""Ascend ACL bindings for the NPU KEP1 scanner."""

import ctypes as C
import os
import struct

from kep1 import PACKED_SIZE, ROOT, digest

MAX_BATCH = 16
RESULT_BYTES = 128


class Ascend:
    def __init__(self, device):
        self.handle = None
        self.profile = os.environ.get("NEB_CUBE_PROFILE") == "1"
        self.lib = C.CDLL(str(ROOT / "build/libneb_kep1_aic_batch.so"))
        if not hasattr(self.lib, "neb_scan_digests"):
            raise RuntimeError("Ascend library predates dual-model support. Rebuild with bash build.sh.")
        create = getattr(self.lib, "neb_create_vector", None)
        if create is None:
            raise RuntimeError("Ascend library predates AIV support. Rebuild with bash build.sh.")
        create.argtypes = [C.c_int]
        create.restype = C.c_void_p
        self.lib.neb_last_error.argtypes = []
        self.lib.neb_last_error.restype = C.c_char_p
        self.lib.neb_upload.argtypes = [C.c_void_p, C.c_uint32, C.c_char_p, C.c_uint32]
        self.lib.neb_upload.restype = C.c_int
        scan_args = [
            C.c_void_p, C.c_uint32, C.c_char_p, C.c_char_p, C.c_uint32, C.c_void_p, C.POINTER(C.c_float),
        ]
        for scan in (self.lib.neb_scan, self.lib.neb_scan_profile, self.lib.neb_scan_digests):
            scan.argtypes = scan_args
            scan.restype = C.c_int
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

    def _scan(self, scan, slot, weights, control, count):
        if len(weights) != PACKED_SIZE * 2:
            raise ValueError("invalid unpacked KEP1 model size")
        timing = (C.c_float * 6)() if self.profile else None
        output = (C.c_uint8 * (RESULT_BYTES * count))()
        if scan(self.handle, slot, weights, control, count, output, timing):
            self._raise_error()
        results = [(bytes(output[i:i + 32]), output[i + 32] == 1)
                   for i in range(0, len(output), RESULT_BYTES)]
        return results, tuple(timing) if timing is not None else None

    def tickets(self, models, prefix, nonces, target):
        if (len(prefix) != 76 or not 1 <= len(nonces) <= self.batch_limit
                or nonces.step != 1 or not 0 <= nonces.start < nonces.stop <= 1 << 32):
            raise ValueError("invalid KEP1 batch or header")
        control = prefix + struct.pack("<I", nonces.start) + target.to_bytes(32, "little")
        if len(models) == 1:
            (slot, weights), = models
            scan = self.lib.neb_scan_profile if self.profile else self.lib.neb_scan
            return self._scan(scan, slot, weights, control, len(nonces))
        if tuple(slot for slot, _ in models) != (0, 1):
            raise ValueError("combined KEP1 batch needs model slots 0 and 1 in order")
        (slot0, weights0), (slot1, weights1) = models
        first, timing0 = self._scan(self.lib.neb_scan_digests, slot0, weights0, control, len(nonces))
        second, timing1 = self._scan(self.lib.neb_scan_digests, slot1, weights1, control, len(nonces))
        results = []
        for nonce, (digest0, _), (digest1, _) in zip(nonces, first, second):
            key = digest(prefix + struct.pack("<I", nonce))
            ticket = digest(digest0 + digest1 + key)
            results.append((ticket, int.from_bytes(ticket, "little") <= target))
        timing = tuple(a + b for a, b in zip(timing0, timing1)) if timing0 is not None else None
        return results, timing

    def hits(self, models, prefix, nonces, target):
        results, timing = self.tickets(models, prefix, nonces, target)
        hits = [nonce for nonce, (_, hit) in zip(nonces, results) if hit]
        return hits, timing
