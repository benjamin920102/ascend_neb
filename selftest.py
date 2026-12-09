"""Check the NPU against NEB 1.1.0 tickets for both mainnet datasets."""

import time

from blake3 import blake3

from asc_backend import PROFILE_STAGES
from kep1 import PACKED_SIZE, unpack_weights

# Generated with pow/ref/nebhash2.c and pow/ref/shares.c from NEB 1.1.0,
# using the bundled mainnet datasets, the prefix and models below, and the
# last four uint32 nonces.
REFERENCE_TICKETS = (
    "4bcf657c1b9374b95193cf8ca38693e38e1304599ebaf111a281a7ca01140547",
    "bd32eaf24aa0ee18264729830728a07daf8de2fdc0a3d991ab0f216e93956c59",
    "023e2da46cfdb8ddbfb9f35ff9a14b4e142abd36cea4f25bb696d109e57734e9",
    "66bc766885536d4abe0763fd749d00ea17dc91ae9647f3e9679f8e5ccd647c2f",
)


def reference_models():
    return tuple((slot, unpack_weights(blake3(b"ascend-neb-selftest-model" + bytes([slot]))
                                       .digest(length=PACKED_SIZE))) for slot in range(2))


def run_selftest(engine):
    prefix = bytes(range(76))
    models = reference_models()
    first_nonce = (1 << 32) - 4
    tickets = [bytes.fromhex(value) for value in REFERENCE_TICKETS]
    values = [int.from_bytes(ticket, "little") for ticket in tickets]
    target = sorted(values)[1]
    expected = [(ticket, value <= target) for ticket, value in zip(tickets, values)]
    for start in range(0, len(expected), engine.batch_limit):
        stop = min(start + engine.batch_limit, len(expected))
        nonces = range(first_nonce + start, first_nonce + stop)
        actual, _ = engine.tickets(models, prefix, nonces, target)
        if actual != expected[start:stop]:
            raise RuntimeError(f"Combined Ticket self-test mismatch at start nonce {nonces.start}")
    print("[Self-test] PASS: NEB 1.1.0 Combined Tickets")


def run_benchmark(engine, batches):
    prefix = bytes(range(76))
    models = reference_models()
    batch = engine.batch_limit
    engine.tickets(models, prefix, range(batch), 0)  # Prime the weight cache and device.
    stage_ms = [0.0] * len(PROFILE_STAGES)
    started = time.perf_counter()
    for first in range(batch, (batches + 1) * batch, batch):
        _, timing = engine.tickets(models, prefix, range(first, first + batch), 0)
        if timing is not None:
            for i, milliseconds in enumerate(timing):
                stage_ms[i] += milliseconds
    elapsed = time.perf_counter() - started
    count = batches * batch
    print(f"[Benchmark] {count / elapsed:.1f} combined attempts/s ({count} attempts)")
    if engine.profile:
        stages = " ".join(f"{field}={ms / count:.3f}" for field, ms in zip(PROFILE_STAGES, stage_ms))
        print(f"[KEP1 profile] {stages} device-ms/attempt")
