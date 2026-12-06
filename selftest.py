"""Check the NPU against NEB 1.1.0 tickets for both mainnet datasets."""

import time

from blake3 import blake3

from kep1 import PACKED_SIZE, unpack_weights

# Generated with pow/ref/nebhash2.c and pow/ref/shares.c from NEB 1.1.0,
# using the bundled mainnet datasets, the prefix and models below, and the
# last four uint32 nonces. Rows are legacy slot 0, legacy slot 1, and combined.
REFERENCE_TICKETS = (
    (
        "72e0c9113cc53fad033ea3de1ebdf4758054a6a0b9d986fab8c7a3fed5cb92c8",
        "c0a25213c8fee41376b12f4829b0310265cc6b01b12a6685c522ea34d291b38d",
        "7ad0001bc5033fc36ea5712cf7f09086ac7c83adc418a48e89f66b2eabffcc59",
        "1aa64e342e30397e1a705b11953081685af40c67f535ee7864513c5af52eb3c0",
    ),
    (
        "29341cf1e75e56921f4bcd9670c0646589c9dd4c86179bf5d1cd72c7acaa9b82",
        "0c411451f7365b6d2252bfd3b63f9175b3150d190d28af6b28fcbdc3f50317b9",
        "6b74938de3515546befbbb733c68ecd4934c18c2433a662bacc0ed1bc2bbd56b",
        "3b5511eae81e178bfec001d6a5e46d981c5a893b10533dc07b3c685ab05b17a5",
    ),
    (
        "4bcf657c1b9374b95193cf8ca38693e38e1304599ebaf111a281a7ca01140547",
        "bd32eaf24aa0ee18264729830728a07daf8de2fdc0a3d991ab0f216e93956c59",
        "023e2da46cfdb8ddbfb9f35ff9a14b4e142abd36cea4f25bb696d109e57734e9",
        "66bc766885536d4abe0763fd749d00ea17dc91ae9647f3e9679f8e5ccd647c2f",
    ),
)


def reference_models():
    return tuple((slot, unpack_weights(blake3(b"ascend-neb-selftest-model" + bytes([slot]))
                                       .digest(length=PACKED_SIZE))) for slot in range(2))


def run_selftest(engine):
    prefix = bytes(range(76))
    models = reference_models()
    first_nonce = (1 << 32) - 4
    for parts, row in zip((models[:1], models[1:], models), REFERENCE_TICKETS):
        tickets = [bytes.fromhex(value) for value in row]
        values = [int.from_bytes(ticket, "little") for ticket in tickets]
        target = sorted(values)[1]
        expected = [(ticket, value <= target) for ticket, value in zip(tickets, values)]
        for start in range(0, len(expected), engine.batch_limit):
            stop = min(start + engine.batch_limit, len(expected))
            nonces = range(first_nonce + start, first_nonce + stop)
            actual, _ = engine.tickets(parts, prefix, nonces, target)
            if actual != expected[start:stop]:
                slots = ",".join(str(slot) for slot, _ in parts)
                raise RuntimeError(f"KEP1 self-test mismatch for dataset(s) {slots}, start nonce {nonces.start}")
    print("[Self-test] PASS: legacy Kepler, legacy TESS and NEB 1.1.0 combined tickets")


def run_benchmark(engine, batches):
    prefix = bytes(range(76))
    models = reference_models()
    batch = engine.batch_limit
    for name, parts in (("Kepler", models[:1]), ("TESS", models[1:]), ("combined", models)):
        engine.tickets(parts, prefix, range(batch), 0)  # Prime the weight cache and device.
        stage_ms = [0.0] * 6
        started = time.perf_counter()
        for first in range(batch, (batches + 1) * batch, batch):
            _, timing = engine.tickets(parts, prefix, range(first, first + batch), 0)
            if timing is not None:
                for i, milliseconds in enumerate(timing):
                    stage_ms[i] += milliseconds
        elapsed = time.perf_counter() - started
        count = batches * batch
        print(f"[Benchmark] {name} {count / elapsed:.1f} nonce/s ({count} nonces)")
        if engine.profile:
            fields = ("stream", "cube_fwd", "cube_bwd", "prepare", "prepare_bwd", "finish")
            stages = " ".join(f"{field}={ms / count:.3f}" for field, ms in zip(fields, stage_ms))
            print(f"[KEP1 profile] {stages} ms/nonce")
