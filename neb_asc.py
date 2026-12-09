"""NEB 1.1.0 mainnet KEP1 miner for Stratum and the upstream neb-pool/1 protocol."""

import argparse
import asyncio
import base64
import binascii
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import json
import os
import re
import struct
import time

from asc_backend import Ascend, MAX_BATCH, PROFILE_STAGES
from kep1 import ROOT, MAINNET_DATASET_HASH, digest, load_datasets, unpack_weights, weights_hash
from selftest import run_benchmark, run_selftest

MAX_TARGET = (1 << 256) - 1
MINER_AGENT = "neb-kep1/1.1.0"
MAINNET_CHAIN = bytes.fromhex(
    "da2f5af7bb4c5e2bcc8d558b2f4f01d4c88557a943e6cff9cd035638fe9439ae"
)


def unhex(value, size=None):
    if (not isinstance(value, str) or len(value) % 2
            or re.fullmatch(r"[0-9a-fA-F]*", value) is None
            or (size is not None and len(value) != size * 2)):
        raise ValueError("invalid hexadecimal field")
    return bytes.fromhex(value)


def u32(value):
    if type(value) is not int or not 0 <= value < (1 << 32):
        raise ValueError("invalid uint32 field")
    return value


def hex_u32(value):
    return int.from_bytes(unhex(value, 4), "big")


def target_value(raw):
    if len(raw) != 32:
        raise ValueError("target and ticket require 32 bytes")
    return int.from_bytes(raw, "little")


def difficulty_target(value):
    if type(value) not in (int, Decimal, float) or not 0 < Decimal(str(value)) < Decimal("1e80"):
        raise ValueError("invalid share difficulty")
    difficulty = Fraction(str(value))
    return min(MAX_TARGET, MAX_TARGET * difficulty.denominator // difficulty.numerator)


def block_target(bits):
    shift, mantissa = bits >> 24, bits & 0xffffff
    target = mantissa << shift
    if not 0 < target <= MAX_TARGET:
        raise ValueError("invalid compact block target")
    return target


@dataclass(frozen=True)
class Job:
    job_id: str
    clean: bool
    height: int
    models: tuple[tuple[int, bytes], ...]
    version: int
    bits: int
    ntime: int
    ntime_max: int
    parent: bytes
    coinb1: bytes
    coinb2: bytes
    branch: tuple
    tx_count: int
    shares_root: bytes
    expiry: int | None = None

    @classmethod
    def parse(cls, params, protocol):
        if protocol == "stratum":
            (job_id, parent, coinb1, coinb2, branch, version, bits, ntime,
             clean, height, model, slot, tx_count, shares_root, ntime_max) = params
            height = u32(height)
            version, bits, ntime, tx_count, ntime_max = map(
                hex_u32, (version, bits, ntime, tx_count, ntime_max)
            )
            expiry = None
        else:
            job, = params
            height = u32(job["height"])
            job_id, parent = job["job_id"], job["parent"]
            coinb1, coinb2, branch = job["coinbase_prefix"], job["coinbase_suffix"], job["branch"]
            version, bits = u32(job["version"]), u32(job["bits"])
            ntime = u32(job["time_start"])
            ntime_max = u32(ntime + u32(job["time_window"]))
            clean = job["clean"]
            model, slot = job.get("weights_hashes"), job.get("slots")
            tx_count, shares_root, expiry = u32(job["tx_count"]), job["shares_root"], job["expiry"]
            if target_value(unhex(job["target"], 32)) != block_target(bits):
                raise ValueError("job block target disagrees with bits")
            if target_value(unhex(job["share_target"], 32)) < block_target(bits):
                raise ValueError("job share target is below its block target")
            if type(expiry) is not int or expiry < 0:
                raise ValueError("invalid expiry")
        if (not isinstance(job_id, str) or not job_id or type(clean) is not bool
                or not isinstance(branch, list) or not tx_count or ntime > ntime_max):
            raise ValueError("invalid job fields")
        if (not isinstance(slot, list) or not isinstance(model, list)
                or len(slot) != 2 or len(model) != 2 or tuple(map(u32, slot)) != (0, 1)):
            raise ValueError(f"job at height {height} must name both KEP1 models in slot order")
        models = tuple((index, unhex(model_hash, 32)) for index, model_hash in zip(slot, model))
        block_target(bits)
        return cls(job_id, clean, height, models,
                   version, bits, ntime, ntime_max, unhex(parent, 32),
                   unhex(coinb1), unhex(coinb2), tuple(unhex(s, 32) for s in branch),
                   tx_count, unhex(shares_root, 32), expiry)

    def header_prefix(self, extranonce1, extranonce2, ntime):
        if not self.ntime <= ntime <= self.ntime_max:
            raise ValueError("ntime outside job window")
        coinbase = self.coinb1 + extranonce1 + extranonce2 + self.coinb2
        acc = digest(b"leaf" + digest(coinbase))
        for sibling in self.branch:
            acc = digest(b"node" + acc + sibling)
        root = digest(b"body" + struct.pack("<I", self.tx_count) + acc + self.shares_root)
        return (struct.pack("<I", self.version) + self.parent + root
                + struct.pack("<II", ntime, self.bits))

    def submit(self, login, extranonce2, ntime, nonce, protocol):
        ntime, nonce = u32(ntime), u32(nonce)
        # Both protocols recompute the ticket from the submitted header fields.
        if protocol == "stratum":
            ntime, nonce = f"{ntime:08x}", f"{nonce:08x}"
        return [login, self.job_id, extranonce2.hex(), ntime, nonce]

    def expired(self):
        return self.expiry is not None and time.time() >= self.expiry


@dataclass
class Work:
    job: Job
    models: tuple[tuple[int, bytes], ...]
    target: int
    prefix: bytes
    en2: bytes
    en1: bytes
    ntime: int
    nonce: int = 0

    def next_batch(self, size=MAX_BATCH):
        if self.nonce == 1 << 32:
            en2 = (int.from_bytes(self.en2, "big") + 1) % (1 << (8 * len(self.en2)))
            if not en2:
                if self.ntime >= min(self.job.ntime_max, int(time.time()) + 90):
                    return None
                self.ntime += 1
            self.en2 = en2.to_bytes(len(self.en2), "big")
            self.prefix = self.job.header_prefix(self.en1, self.en2, self.ntime)
            self.nonce = 0
        start = self.nonce
        self.nonce = min(start + size, 1 << 32)
        return self.prefix, self.en2, self.ntime, range(start, self.nonce)


class PoolClient:
    def __init__(self, args, engine):
        self.args = args
        self.engine = engine
        self.protocol = args.protocol
        self.models = OrderedDict()
        self.target = None
        self.en1 = None
        self.en2_size = None
        self.authorized = False
        self.work = None
        self.last_notify = None
        self.generation = 0
        self.pending = {}
        self.next_id = 1
        self.changed = asyncio.Event()
        self.capacity = asyncio.Event()

    async def send(self, writer, method, params, job=None):
        rid = self.next_id
        self.next_id += 1
        self.pending[rid] = (method, job)
        writer.write((json.dumps(dict(id=rid, method=method, params=params)) + "\n").encode())
        await writer.drain()

    def subscription(self, result):
        if self.protocol == "stratum":
            _, en1, size = result
            self.en1 = unhex(en1, 8)
        else:
            if (unhex(result["dataset_hash"], 32) != MAINNET_DATASET_HASH
                    or unhex(result["chain_id"], 32) != MAINNET_CHAIN):
                raise ValueError("pool subscription is for another network")
            self.en1, size = unhex(result["extranonce1"], 4), result["extranonce2_size"]
        if type(size) is not int or not 1 <= size <= 64:
            raise ValueError("invalid extranonce2 size")
        self.en2_size = size
        print(f"[Subscribe] extranonce2_size={size}")

    def handle(self, msg):
        method, params = msg.get("method"), msg.get("params")
        if method == "mining.set_difficulty" and self.protocol == "stratum":
            value, = params
            self.target = difficulty_target(value)
        elif method == "mining.set_target" and self.protocol == "neb-pool":
            value, = params
            self.target = target_value(unhex(value, 32))
        elif method == "mining.set_model":
            if self.protocol == "stratum":
                model_hash, slot, encoded = params
                packed = base64.b64decode(encoded, validate=True)
            else:
                slot, model_hash, encoded = params
                packed = unhex(encoded)
            key = (u32(slot), unhex(model_hash, 32))
            if key[0] not in (0, 1):
                raise ValueError("model dataset slot does not exist on mainnet")
            if weights_hash(packed) != key[1]:
                raise ValueError("model weights hash mismatch")
            self.models[key] = unpack_weights(packed)
            self.models.move_to_end(key)
            if len(self.models) > 16:
                self.models.popitem(last=False)
        elif method == "mining.notify":
            job = Job.parse(params, self.protocol)
            if job.clean:
                self.generation += 1
                self.work = None
            self.last_notify = (job, self.target)
            self.prepare_work()
        elif method is None and msg.get("id") in self.pending:
            request, job = self.pending.pop(msg["id"])
            self.capacity.set()
            result, error = msg.get("result"), msg.get("error")
            if request == "mining.subscribe":
                if error is not None:
                    raise ValueError(f"subscription failed ({error})")
                self.subscription(result)
                self.prepare_work()
            elif request == "mining.authorize":
                if error is not None or result is not True:
                    raise ValueError(f"authorization failed ({error})")
                self.authorized = True
                print("[Authorize] OK")
                self.prepare_work()
            else:
                status = "accepted" if result is True and error is None else "rejected"
                reason = f" error={error}" if error is not None else ""
                print(f"[Submit] {status} job={job.job_id}{reason}")

    def prepare_work(self):
        if self.last_notify is None or self.en2_size is None or not self.authorized:
            return
        job, target = self.last_notify
        self.last_notify = None
        if job.expired():
            return
        if target is None:
            raise ValueError("job received before the pool target")
        models = []
        for key in job.models:
            weights = self.models.get(key)
            if weights is None:
                raise ValueError(f"job references a missing model for dataset {key[0]}")
            models.append((key[0], weights))
            self.models.move_to_end(key)
        slots = ",".join(str(slot) for slot, _ in models)
        print(f"[Job] id={job.job_id} height={job.height} datasets={slots}")
        en2 = bytes(self.en2_size)
        prefix = job.header_prefix(self.en1, en2, job.ntime)
        previous = self.work
        if (previous is not None and previous.job.models == job.models
                and previous.job.header_prefix(self.en1, en2, previous.job.ntime) == prefix
                and job.ntime <= previous.ntime <= job.ntime_max):
            previous.job = job
            previous.target = target
        else:
            self.work = Work(job, tuple(models), target, prefix, en2, self.en1, job.ntime)
        self.changed.set()

    async def receive(self, reader):
        while raw := await asyncio.wait_for(reader.readline(), timeout=180):
            msg = json.loads(raw, parse_float=Decimal)
            if isinstance(msg, dict):
                self.handle(msg)

    async def mine(self, writer):
        started = None
        while True:
            work = self.work
            if work is None or work.job.expired():
                started = None
                self.changed.clear()
                await self.changed.wait()
                continue
            batch = work.next_batch(self.engine.batch_limit)
            if batch is None:
                await asyncio.sleep(0.25)
                continue
            prefix, en2, ntime, nonces = batch
            generation = self.generation
            job, target = work.job, work.target
            if started is None:
                started = time.monotonic()
                scanned = 0
                stage_ms = [0.0] * len(PROFILE_STAGES)
            scan = asyncio.create_task(asyncio.to_thread(
                self.engine.hits, work.models, prefix, nonces, target
            ))
            try:
                hits, timings = await asyncio.shield(scan)
            except asyncio.CancelledError:
                # The native scan still owns the device buffers until both streams finish.
                await asyncio.gather(scan, return_exceptions=True)
                raise
            if timings is not None:
                for index, milliseconds in enumerate(timings):
                    stage_ms[index] += milliseconds
            scanned += len(nonces)
            now = time.monotonic()
            if now - started >= 10:
                print(f"[Speed] {scanned / (now - started):.1f} combined attempts/s")
                if stage_ms[0]:
                    stages = " ".join(
                        f"{name}={milliseconds / scanned:.3f}"
                        for name, milliseconds in zip(PROFILE_STAGES, stage_ms)
                    )
                    print(f"[KEP1 profile] {stages} device-ms/attempt")
                scanned = 0
                stage_ms = [0.0] * len(PROFILE_STAGES)
                started = now
            for nonce in hits:
                while len(self.pending) >= 64 and generation == self.generation and not job.expired():
                    self.capacity.clear()
                    try:
                        await asyncio.wait_for(self.capacity.wait(), timeout=1)
                    except asyncio.TimeoutError:
                        pass
                if generation != self.generation or job.expired():
                    break
                await self.send(writer, "mining.submit",
                                job.submit(self.args.worker, en2, ntime, nonce, self.protocol), job)

    async def run(self):
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.args.host, self.args.port, limit=262145), 15
        )
        tasks = []
        try:
            subscribe = [MINER_AGENT]
            if self.protocol == "neb-pool":
                subscribe.append("neb-pool/1")
            await self.send(writer, "mining.subscribe", subscribe)
            await self.send(writer, "mining.authorize", [self.args.worker, self.args.password])
            tasks.append(asyncio.create_task(self.receive(reader)))
            tasks.append(asyncio.create_task(self.mine(writer)))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
            await writer.wait_closed()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--worker")
    parser.add_argument("--password", default="x")
    parser.add_argument("--dataset", default=ROOT / "neb-datasets.bin",
                        help="override the bundled mainnet dataset path")
    parser.add_argument("--protocol", choices=("stratum", "neb-pool"), default="stratum")
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--selftest", action="store_true", help="check NPU tickets without connecting to a pool")
    offline.add_argument("--benchmark", type=int, metavar="BATCHES",
                         help="measure Combined Ticket throughput offline")
    args = parser.parse_args()
    if args.benchmark is not None and not 1 <= args.benchmark <= (1 << 32) // MAX_BATCH - 1:
        parser.error("--benchmark batch count out of range")
    if not (args.selftest or args.benchmark) and (not args.host or args.port is None or not args.worker):
        parser.error("mining requires --host, --port and --worker")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("port out of range")
    engine = None
    try:
        device = int(os.environ.get("NEB_ASC_DEVICE", "0"))
        if not 0 <= device <= (1 << 31) - 1:
            raise ValueError("invalid NEB_ASC_DEVICE")
        datasets = load_datasets(args.dataset)
        engine = Ascend(device)
        engine.setup(datasets)
        print(f"[KEP1] backend=ascend device={device} core=AIC cube=INT4 "
              f"prepare=AIV mode=combined batch={engine.batch_limit} ready")
        if args.selftest:
            run_selftest(engine)
        elif args.benchmark:
            run_benchmark(engine, args.benchmark)
        else:
            asyncio.run(PoolClient(args, engine).run())
    except (OSError, ValueError, TypeError, KeyError, binascii.Error, ArithmeticError, RuntimeError) as exc:
        parser.exit(1, f"[NEB] {exc}\n")
    except KeyboardInterrupt:
        pass
    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    main()
