"""Two-rank, same-host SYS all-to-all using mapped host memory and copy engines.

Initialization and close are collective. Exchange is eager, has current-stream
semantics, and requires the same equal-split byte count and call order on both
ranks, just like all_to_all_single. One caller serializes calls per group.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import platform
import secrets
import socket
import sys

from .transport_benchmarks import chunk_plan as _chunk_plan, parse_cpulist, pci_sysfs_path

TRANSPORT_ENV = "H3BENCH_ULYSSES_TRANSPORT"
PIPELINE_ENV = "H3BENCH_ULYSSES_PIPELINE_GROUPS"
CHUNK_BYTES = 8 * 2**20
SLOTS = 4
COUNTER_MASK = 0xFFFFFFFF
RING_BYTES = SLOTS * CHUNK_BYTES
READY_OFFSET = RING_BYTES
CONSUMED_OFFSET = READY_OFFSET + 64
SEGMENT_BYTES = RING_BYTES + mmap.PAGESIZE


def validate_environment(environment=None):
    environment = os.environ if environment is None else environment
    if TRANSPORT_ENV not in environment:
        return None
    value = environment[TRANSPORT_ENV]
    if value != "host-staged":
        raise ValueError(f"{TRANSPORT_ENV} must be exactly 'host-staged', got {value!r}")
    if PIPELINE_ENV in environment:
        raise ValueError(f"{TRANSPORT_ENV} and {PIPELINE_ENV} are mutually exclusive")
    return value


def mask_counter(value):
    return value & COUNTER_MASK


def cyclic_geq(value, threshold):
    """CUDA GEQ: signed 32-bit subtraction, with fewer than 2**31 in flight."""
    return mask_counter(value - threshold) < 2**31


def counter_thresholds(index, slots=SLOTS):
    if type(index) is not int or index < 0 or type(slots) is not int or not 1 <= slots < 2**31:
        raise ValueError("Chunk index must be nonnegative and slots must be in [1, 2**31)")
    consumed = None if index < slots else mask_counter(index - slots + 1)
    return consumed, mask_counter(index + 1)


@dataclass(frozen=True)
class Chunk:
    offset: int
    length: int
    index: int
    slot: int


def chunk_plan(total_bytes, start=0, chunk_bytes=CHUNK_BYTES, slots=SLOTS):
    """Keep ring positions global across messages, including short last chunks."""
    counter_thresholds(start, slots)
    if type(total_bytes) is not int or total_bytes < 0 or type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("Message bytes must be nonnegative and chunk bytes must be positive")
    if not total_bytes:
        return []
    return [Chunk(chunk.offset, chunk.length, start + k, (start + k) % slots)
            for k, chunk in enumerate(_chunk_plan(total_bytes, chunk_bytes, slots))]


@dataclass(frozen=True)
class Operation:
    stream: str
    action: str
    chunk: Chunk
    flag: str | None = None
    value: int | None = None


def exchange_plan(total_bytes, sent_chunks, recv_chunks, chunk_bytes=CHUNK_BYTES, slots=SLOTS):
    """Send k, then receive k; never enqueue all sends before all receives.

    A receive wait depends on the peer's earlier send k. A slot-reuse wait
    depends on the peer's earlier receive k-slots. This ordering has no cycle
    even if all streams share a serialized hardware queue, for slots >= 1.
    FIFO side streams concatenate outstanding calls in the same global order.
    Entry events may follow compute, provided that compute only waits for
    earlier calls: every dependency still leads backward through that order.
    """
    operations = []
    sends = chunk_plan(total_bytes, sent_chunks, chunk_bytes, slots)
    receives = chunk_plan(total_bytes, recv_chunks, chunk_bytes, slots)
    for send, recv in zip(sends, receives):
        consumed, ready = counter_thresholds(send.index, slots)
        if consumed is not None:
            operations.append(Operation("send", "wait", send, "consumed", consumed))
        operations.extend((Operation("send", "d2h", send),
                           Operation("send", "write", send, "ready", ready),
                           Operation("recv", "wait", recv, "ready", mask_counter(recv.index + 1)),
                           Operation("recv", "h2d", recv),
                           Operation("recv", "write", recv, "consumed", mask_counter(recv.index + 1))))
    return operations


def enqueue_plan(operations, driver, send_stream, recv_stream, outbound, inbound,
                 send_pointer, recv_pointer, chunk_bytes=CHUNK_BYTES):
    for operation in operations:
        sending = operation.stream == "send"
        stream, segment = (send_stream, outbound) if sending else (recv_stream, inbound)
        chunk = operation.chunk
        if operation.action in ("wait", "write"):
            getattr(driver, operation.action)(stream, getattr(segment, operation.flag), operation.value)
        elif operation.action == "d2h":
            driver.d2h(stream, segment.address + chunk.slot * chunk_bytes,
                       send_pointer + chunk.offset, chunk.length)
        elif operation.action == "h2d":
            driver.h2d(stream, recv_pointer + chunk.offset,
                       segment.address + chunk.slot * chunk_bytes, chunk.length)
        else:
            raise ValueError(f"Unknown copy-engine operation: {operation.action}")


def numa_location(bus_id, pci_root=Path("/sys/bus/pci/devices"),
                  node_root=Path("/sys/devices/system/node")):
    path = pci_sysfs_path(bus_id, pci_root)
    node = int((path / "numa_node").read_text().strip())
    if node < 0:
        raise RuntimeError(f"PCI device {bus_id} has no known NUMA node")
    cpus = parse_cpulist((Path(node_root) / f"node{node}" / "cpulist").read_text())
    return dict(pci_bus_id=path.name, numa_node=node, cpus=cpus)


@contextmanager
def numa_affinity(cpus):
    original = os.sched_getaffinity(0)
    selected = sorted(original.intersection(cpus))
    if not selected:
        raise RuntimeError("GPU NUMA node has no CPUs in the caller's allowed affinity")

    def restore():
        os.sched_setaffinity(0, original)
        if os.sched_getaffinity(0) != original:
            raise RuntimeError("Failed to restore CPU affinity after NUMA first touch")

    try:
        os.sched_setaffinity(0, selected)
        yield selected
    except BaseException:
        _cleanup_steps([("restore CPU affinity", restore)])
        raise
    else:
        restore()


def first_touch(address, size, cpus):
    with numa_affinity(cpus) as selected:
        ctypes.memset(address, 0, size)
    return selected


def verify_numa_pages(address, size, node):
    """Query every page with move_pages(pid=0, nodes=NULL, flags=0)."""
    numbers = {"x86_64": 279, "aarch64": 239}
    machine = platform.machine()
    if machine not in numbers:
        raise RuntimeError(f"move_pages syscall number is unknown on {machine}")
    page_size = mmap.PAGESIZE
    if address % page_size or size <= 0 or size % page_size:
        raise ValueError("NUMA verification requires a nonempty, page-aligned mapping")
    count = size // page_size
    pages = (ctypes.c_void_p * count)(*(address + offset * page_size for offset in range(count)))
    status = (ctypes.c_int * count)()
    libc = ctypes.CDLL(None, use_errno=True)
    syscall = libc.syscall
    syscall.restype = ctypes.c_long
    syscall.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    rc = syscall(numbers[machine], 0, count, pages, None, status, 0)
    if rc < 0:
        error = ctypes.get_errno()
        raise OSError(error, f"move_pages query failed: {os.strerror(error)}")
    counts = dict(sorted(Counter(status).items()))
    if rc or counts != {node: count}:
        raise RuntimeError(f"move_pages expected all {count} pages on node {node}; result={rc}, nodes={counts}")
    return dict(verified=True, expected_node=node, pages=count, page_size=page_size, node_counts=counts)


def _check_result(name, result):
    code = int(result)
    if code:
        raise RuntimeError(f"{name} failed with CUDA error code {code}")


class _Cuda:
    """Driver copies and stream memops; all host endpoints are registered."""

    def __init__(self, torch):
        self.library = ctypes.CDLL("libcuda.so.1")
        self.runtime = torch.cuda.cudart()
        pointer, device_pointer, count = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
        self._write = self._bind("cuStreamWriteValue32_v2", [pointer, device_pointer, ctypes.c_uint32, ctypes.c_uint])
        self._wait = self._bind("cuStreamWaitValue32_v2", [pointer, device_pointer, ctypes.c_uint32, ctypes.c_uint])
        self._d2h = self._bind("cuMemcpyDtoHAsync_v2", [pointer, device_pointer, count, pointer])
        self._h2d = self._bind("cuMemcpyHtoDAsync_v2", [device_pointer, pointer, count, pointer])
        self._d2d = self._bind("cuMemcpyDtoDAsync_v2", [device_pointer, device_pointer, count, pointer])
        self._mapped = self._bind("cuMemHostGetDevicePointer_v2", [ctypes.POINTER(device_pointer), pointer, ctypes.c_uint])
        self._device = self._bind("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int])
        self._pci = self._bind("cuDeviceGetPCIBusId", [pointer, ctypes.c_int, ctypes.c_int])

    def _bind(self, name, arguments):
        function = getattr(self.library, name)
        function.argtypes, function.restype = arguments, ctypes.c_int
        return function

    def pci_bus_id(self, ordinal):
        device, buffer = ctypes.c_int(), ctypes.create_string_buffer(32)
        _check_result("cuDeviceGet", self._device(ctypes.byref(device), ordinal))
        _check_result("cuDeviceGetPCIBusId", self._pci(buffer, len(buffer), device.value))
        return buffer.value.decode("ascii")

    def register(self, address, size):
        # Use PyTorch's loaded runtime; locating another libcudart can select a
        # different CUDA installation. Portable | Mapped is exactly 1 | 2.
        _check_result("cudaHostRegister", self.runtime.cudaHostRegister(address, size, 3))

    def unregister(self, address):
        _check_result("cudaHostUnregister", self.runtime.cudaHostUnregister(address))

    def mapped_pointer(self, address):
        pointer = ctypes.c_uint64()
        _check_result("cuMemHostGetDevicePointer_v2", self._mapped(ctypes.byref(pointer), address, 0))
        return pointer.value

    def write(self, stream, pointer, value):
        # DEFAULT (0), never NO_MEMORY_BARRIER: publish only after the copy.
        _check_result("cuStreamWriteValue32_v2", self._write(stream.cuda_stream, pointer, mask_counter(value), 0))

    def wait(self, stream, pointer, value):
        # GEQ is 0 and compares cyclically, including counter wraparound.
        _check_result("cuStreamWaitValue32_v2", self._wait(stream.cuda_stream, pointer, mask_counter(value), 0))

    def d2h(self, stream, destination, source, size):
        _check_result("cuMemcpyDtoHAsync_v2", self._d2h(destination, source, size, stream.cuda_stream))

    def h2d(self, stream, destination, source, size):
        _check_result("cuMemcpyHtoDAsync_v2", self._h2d(destination, source, size, stream.cuda_stream))

    def d2d(self, stream, destination, source, size):
        _check_result("cuMemcpyDtoDAsync_v2", self._d2d(destination, source, size, stream.cuda_stream))


def _write_diagnostic(message, *, file):
    try:
        print(message, file=file, flush=True)
    except BaseException:
        # Diagnostic I/O must not disrupt agreement or cleanup.
        pass


def _cleanup_steps(steps):
    errors = []
    for name, call in steps:
        try:
            call()
        except BaseException as exc:
            _write_diagnostic(f"Host-staged cleanup failed during {name}: {type(exc).__name__}: {exc}",
                              file=sys.stderr)
            errors.append(exc)
    return errors


class _Segment:
    def __init__(self, path, create):
        self.path = path
        self.mapping = None
        self.registered = self.linked = False
        descriptor = None
        flags = os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
        try:
            descriptor = os.open(path, flags | (os.O_CREAT | os.O_EXCL if create else 0), 0o600)
            self.linked = create
            if create:
                # The caller pins allocation to the sender's NUMA CPUs. Reserve
                # tmpfs pages now so ENOSPC raises instead of SIGBUS on touch.
                os.posix_fallocate(descriptor, 0, SEGMENT_BYTES)
            if os.fstat(descriptor).st_size != SEGMENT_BYTES:
                raise RuntimeError(f"Unexpected shared-memory size: {path}")
            self.mapping = mmap.mmap(descriptor, SEGMENT_BYTES, flags=mmap.MAP_SHARED,
                                     prot=mmap.PROT_READ | mmap.PROT_WRITE)
            self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.mapping))
            closing, descriptor = descriptor, None
            os.close(closing)
        except BaseException:
            steps = [("unmap", self.unmap)]
            if descriptor is not None:
                steps.append(("close shared-memory file", lambda: os.close(descriptor)))
            _cleanup_steps([*steps, ("unlink", lambda: self.unlink(missing_ok=True))])
            raise

    def register(self, driver):
        driver.register(self.address, SEGMENT_BYTES)
        self.registered = True
        pointer = driver.mapped_pointer(self.address)
        self.ready, self.consumed = pointer + READY_OFFSET, pointer + CONSUMED_OFFSET

    def unregister(self, driver):
        if self.registered:
            driver.unregister(self.address)
            self.registered = False

    def unmap(self):
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None

    def unlink(self, *, missing_ok=False):
        if self.linked:
            self.path.unlink(missing_ok=missing_ok)
            self.linked = False

    def close(self, driver):
        errors = _cleanup_steps([("unregister", lambda: self.unregister(driver)),
                                 ("unmap", self.unmap), ("unlink", lambda: self.unlink(missing_ok=True))])
        if errors:
            raise errors[0]


def agree_or_raise(group, device, error, phase):
    """All ranks participate even when local setup failed; no data ops precede this."""
    import torch
    import torch.distributed as dist

    flag = torch.tensor([int(error is None)], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    if flag.item() == 0:
        failures = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(failures, None if error is None else f"{type(error).__name__}: {error}", group=group)
        message = f"Host-staged initialization failed during {phase}: " + "; ".join(
            f"group rank {rank}: {failure}" for rank, failure in enumerate(failures) if failure is not None)
        _write_diagnostic(message, file=sys.stderr)
        if error is not None:
            raise error
        raise RuntimeError(message)


def _require_eager(torch):
    if torch.compiler.is_compiling():
        raise RuntimeError("Host-staged Ulysses does not support torch.compile")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Host-staged Ulysses does not support CUDA graph capture")


def _require_gloo(group, dist):
    if group is None or dist.get_backend(group) != "gloo":
        raise ValueError("Host-staged coordination requires an explicit gloo CPU group")


def _require_membership(group, control_group, dist):
    if group is None:
        raise RuntimeError("Ulysses process group is not initialized")
    if dist.get_world_size(group=group) != 2:
        raise ValueError("Host-staged Ulysses requires an explicit process group of world size 2")
    if dist.get_process_group_ranks(control_group) != dist.get_process_group_ranks(group):
        raise ValueError("Host-staged CPU and Ulysses groups must have the same ranks in the same order (ring 1)")
    if dist.get_rank(group=control_group) != dist.get_rank(group=group):
        raise ValueError("Host-staged CPU and Ulysses group ranks differ")


def _validate_tensors(x_flat, out_flat, device):
    for tensor in (x_flat, out_flat):
        if (not tensor.is_cuda or tensor.device.index != device
                or tensor.ndim != 1 or not tensor.is_contiguous() or tensor.numel() % 2):
            raise ValueError("Host-staged exchange requires contiguous, flat, even CUDA tensors on its device")
    if x_flat.dtype != out_flat.dtype or x_flat.numel() != out_flat.numel():
        raise ValueError("Host-staged input and output must have identical dtype and numel")
    size = x_flat.numel() * x_flat.element_size()
    source, destination = x_flat.data_ptr(), out_flat.data_ptr()
    if size and source < destination + size and destination < source + size:
        raise ValueError("Host-staged input and output must not overlap")
    return size, source, destination


def _validate_regions(send_peer, recv_peer, send_self, recv_self, device):
    tensors = (send_peer, recv_peer, send_self, recv_self)
    for tensor in tensors:
        if (not tensor.is_cuda or tensor.device.index != device
                or tensor.ndim != 1 or not tensor.is_contiguous()):
            raise ValueError("Host-staged regions require contiguous, flat CUDA tensors on its device")
        if tensor.dtype != send_peer.dtype or tensor.numel() != send_peer.numel():
            raise ValueError("Host-staged regions must have identical dtype and numel")
    size = send_peer.numel() * send_peer.element_size()
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    # Reads may alias each other; no write may alias a read or another write.
    for left, right in ((0, 1), (0, 3), (2, 1), (2, 3), (1, 3)):
        if size and pointers[left] < pointers[right] + size and pointers[right] < pointers[left] + size:
            raise ValueError("Host-staged receive regions must not overlap any other region")
    return size, *pointers


@dataclass(frozen=True)
class _ExchangeWork:
    device: int
    entry: object
    send_done: object
    recv_done: object
    local_done: object | None = None

    def wait(self):
        """Join this call to the current stream, without blocking the host."""
        import torch

        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream(self.device)
            current.wait_event(self.send_done)
            current.wait_event(self.recv_done)
            if self.local_done is not None:
                # The self copy follows entry on the issuing stream. A wait
                # on another stream must join that copy as well as the peer.
                current.wait_event(self.local_done)
        return True


class HostStagedA2A:
    def __init__(self, group, device=None, *, control_group=None):
        import torch
        import torch.distributed as dist

        if control_group is None:
            # Production callers already agreed on membership in first_call.
            if group is None or dist.get_world_size(group=group) != 2:
                raise ValueError("Host-staged Ulysses requires an explicit process group of world size 2")
            from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group

            control_group = get_sp_group().cpu_group
        _require_gloo(control_group, dist)
        self.ulysses_group, self.group = group, control_group
        self.device = device
        self.agreement_device = "cpu"
        self.sent_chunks = self.recv_chunks = 0
        self.closed = False
        self.outbound = self.inbound = None
        self.send_stream = self.recv_stream = None
        self.paths = None
        try:
            self._initialize(torch, dist)
        except BaseException:
            self._cleanup_failed_init()
            raise
        _write_diagnostic(f"H3_HOST_STAGED_A2A installed rank={self.rank} device={self.device} "
                          f"peer_device={self.peer_device} numa={self.location['numa_node']} slots={SLOTS} "
                          f"chunk_mib={CHUNK_BYTES // 2**20}", file=sys.stdout)

    @staticmethod
    @contextmanager
    def first_call(sp, x, transports):
        """Agree on caller preparation using the shared SP group coordinator."""
        import torch.distributed as dist

        control_group = sp.cpu_group
        _require_gloo(control_group, dist)
        first, error = True, None
        try:
            first = (sp.ulysses_group, x.device.index) not in transports
            if first:
                _require_membership(sp.ulysses_group, control_group, dist)
            yield
        except Exception as exc:
            if not first:
                raise
            error = exc
        if first:
            agree_or_raise(control_group, "cpu", error, "first-call preparation")

    def _stage(self, phase, call):
        error, value = None, None
        try:
            value = call()
        except Exception as exc:
            error = exc
        agree_or_raise(self.group, self.agreement_device, error, phase)
        return value

    def _initialize(self, torch, dist):
        def identity():
            _require_membership(self.ulysses_group, self.group, dist)
            self.rank = dist.get_rank(group=self.group)
            self.peer_rank = 1 - self.rank
            self.device = torch.cuda.current_device() if self.device is None else int(self.device)
            with torch.cuda.device(self.device):
                _require_eager(torch)
                self.driver = _Cuda(torch)
                bus = self.driver.pci_bus_id(self.device)
                self.location = numa_location(bus)
            return dict(hostname=socket.gethostname(), device=self.device, pci_bus_id=bus,
                        token=secrets.token_hex(16) if self.rank == 0 else None)

        member = self._stage("CUDA and NUMA identity", identity)
        self.members = [None, None]
        dist.all_gather_object(self.members, member, group=self.group)

        def topology():
            if len({item['hostname'] for item in self.members}) != 1:
                raise RuntimeError("Host-staged Ulysses requires both ranks on the same host")
            peer = self.members[self.peer_rank]
            self.peer_device = peer["device"]
            if self.peer_device == self.device or peer["pci_bus_id"] == member["pci_bus_id"]:
                raise RuntimeError("Host-staged Ulysses requires two distinct CUDA devices")
            if self.driver.pci_bus_id(self.peer_device) != peer["pci_bus_id"]:
                raise RuntimeError("Ulysses workers must use the same CUDA device visibility/order")
            if torch.cuda.can_device_access_peer(self.device, self.peer_device):
                raise RuntimeError("Host-staged Ulysses requires SYS pairs with NO CUDA peer access")
            self.peer_location = numa_location(peer["pci_bus_id"])

        self._stage("SYS topology", topology)

        def create_outbound():
            token = self.members[0]["token"]
            self.paths = [Path(f"/dev/shm/h3-a2a-{token}-{rank}-to-{1-rank}") for rank in range(2)]
            with numa_affinity(self.location["cpus"]):
                self.outbound = _Segment(self.paths[self.rank], create=True)
            self.touch_cpus = first_touch(self.outbound.address, SEGMENT_BYTES, self.location["cpus"])
            self.outbound_numa = verify_numa_pages(self.outbound.address, SEGMENT_BYTES, self.location["numa_node"])

        def map_inbound():
            self.inbound = _Segment(self.paths[self.peer_rank], create=False)

        self._stage("outbound allocation and NUMA placement", create_outbound)
        self._stage("peer mapping", map_inbound)
        dist.barrier(group=self.group)
        self._stage("shared-memory unlink", self.outbound.unlink)

        def register_and_probe():
            with torch.cuda.device(self.device):
                self.outbound.register(self.driver)
                self.inbound.register(self.driver)
                # Query again after registration, while the pages are pinned.
                self.outbound_numa = verify_numa_pages(self.outbound.address, SEGMENT_BYTES, self.location["numa_node"])
                self.inbound_numa = verify_numa_pages(self.inbound.address, SEGMENT_BYTES, self.peer_location["numa_node"])
                self.send_stream = torch.cuda.Stream(device=self.device)
                self.recv_stream = torch.cuda.Stream(device=self.device)
                self.entry = torch.cuda.Event()
                self.send_done = torch.cuda.Event()
                self.recv_done = torch.cuda.Event()
                self.driver.write(self.send_stream, self.outbound.ready, 123)
                self.driver.wait(self.send_stream, self.outbound.ready, 123)
                self.send_stream.synchronize()
                if ctypes.c_uint32.from_address(self.outbound.address + READY_OFFSET).value != 123:
                    raise RuntimeError("Host-mapped stream memops probe did not reach host memory")
                self.driver.write(self.send_stream, self.outbound.ready, 0)
                self.send_stream.synchronize()

        self._stage("host registration and mapped memops probe", register_and_probe)

    def _cleanup_failed_init(self):
        streams = [stream for stream in (self.recv_stream, self.send_stream) if stream is not None]
        segments = [segment for segment in (self.inbound, self.outbound) if segment is not None]
        _cleanup_steps([
            *(("synchronize init stream", stream.synchronize) for stream in streams),
            *(("unregister", lambda segment=segment: segment.unregister(self.driver)) for segment in segments),
            *(("unmap", segment.unmap) for segment in segments),
            *(("unlink", lambda segment=segment: segment.unlink(missing_ok=True)) for segment in segments),
        ])

    def describe(self):
        return dict(rank=self.rank, device=self.device, peer_device=self.peer_device, members=self.members,
                    numa=self.location, first_touch_cpus=self.touch_cpus,
                    numa_pages=dict(outbound=self.outbound_numa, inbound=self.inbound_numa),
                    slots=SLOTS, chunk_bytes=CHUNK_BYTES, segment_bytes=SEGMENT_BYTES,
                    flags=dict(ready_offset=READY_OFFSET, consumed_offset=CONSUMED_OFFSET,
                               placement="sender NUMA; separate 64-byte lines after the data ring"))

    def exchange(self, x_flat, out_flat):
        self._exchange(x_flat, out_flat, async_op=False)
        return out_flat

    def exchange_async(self, x_flat, out_flat):
        """Issue in FIFO order; wait() joins this call on the current stream.

        Both ranks must issue identical call sequences and sizes. Callers may
        enqueue compute before an exchange's entry event, but that compute's
        waits must only depend on earlier exchanges in the common call order.
        """
        return self._exchange(x_flat, out_flat, async_op=True)

    def exchange_regions_async(self, send_peer, recv_peer, send_self, recv_self):
        """Exchange equal flat regions directly into their final receive layout.

        The four regions have identical dtype/numel; receive regions cannot
        overlap other regions. Both ranks issue the same sizes and call order,
        including calls through exchange/exchange_async. Self copies run on
        the current stream. wait() joins all three copies on its caller stream.
        """
        import torch

        if self.closed:
            raise RuntimeError("Host-staged transport is closed")
        with torch.cuda.device(self.device):
            _require_eager(torch)
            size, source, destination, self_source, self_destination = _validate_regions(
                send_peer, recv_peer, send_self, recv_self, self.device)
            current = torch.cuda.current_stream(self.device)
            return self._enqueue_exchange(size, source, destination, self_source, self_destination,
                ((send_peer, self.send_stream), (recv_peer, self.recv_stream),
                 (send_self, current), (recv_self, current)), async_op=True)

    def _exchange(self, x_flat, out_flat, *, async_op):
        import torch

        if self.closed:
            raise RuntimeError("Host-staged transport is closed")
        with torch.cuda.device(self.device):
            _require_eager(torch)
            size, source, destination = _validate_tensors(x_flat, out_flat, self.device)
            per_peer = size // 2
            return self._enqueue_exchange(per_peer, source + self.peer_rank * per_peer,
                destination + self.peer_rank * per_peer, source + self.rank * per_peer,
                destination + self.rank * per_peer,
                ((x_flat, self.send_stream), (out_flat, self.recv_stream)), async_op=async_op)

    def _enqueue_exchange(self, size, source, destination, self_source, self_destination,
                          stream_tensors, *, async_op):
        import torch

        operations = exchange_plan(size, self.sent_chunks, self.recv_chunks)
        current = torch.cuda.current_stream(self.device)
        work = (_ExchangeWork(self.device, *(torch.cuda.Event() for _ in range(4))) if async_op else
                _ExchangeWork(self.device, self.entry, self.send_done, self.recv_done))
        work.entry.record(current)
        self.send_stream.wait_event(work.entry)
        self.recv_stream.wait_event(work.entry)
        if size:
            self.driver.d2d(current, self_destination, self_source, size)
        enqueue_plan(operations, self.driver, self.send_stream, self.recv_stream,
                     self.outbound, self.inbound, source, destination)
        work.send_done.record(self.send_stream)
        work.recv_done.record(self.recv_stream)
        if async_op:
            work.local_done.record(current)
        else:
            work.wait()
        for tensor, stream in stream_tensors:
            tensor.record_stream(stream)
        chunks = (size + CHUNK_BYTES - 1) // CHUNK_BYTES
        self.sent_chunks += chunks
        self.recv_chunks += chunks
        return work

    def probe_peer(self, round_trips=1000):
        """Untimed setup check: measure cross-process flag round trips both ways.

        Use the production flags/memops. Advance the normal counters instead
        of resetting live GPU-visible memory. Call collectively before exchange.
        """
        import torch
        import torch.distributed as dist

        if type(round_trips) is not int or round_trips <= 0 or self.sent_chunks or self.recv_chunks or self.closed:
            raise ValueError("Probe requires a fresh transport and positive round trips")
        events = []
        with torch.cuda.device(self.device):
            _require_eager(torch)
            for initiator in range(2):
                dist.barrier(group=self.group)
                stream = self.send_stream if self.rank == initiator else self.recv_stream
                stream.wait_stream(torch.cuda.current_stream(self.device))
                for index in range(round_trips):
                    if self.rank == initiator:
                        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        begin.record(stream)
                        self.driver.write(stream, self.outbound.ready, index + 1)
                        self.driver.wait(stream, self.outbound.consumed, index + 1)
                        end.record(stream)
                        events.append((begin, end))
                    else:
                        self.driver.wait(stream, self.inbound.ready, index + 1)
                        self.driver.write(stream, self.inbound.consumed, index + 1)
                stream.synchronize()
            self.sent_chunks = self.recv_chunks = round_trips
        return [begin.elapsed_time(end) * 1000 for begin, end in events]

    def close(self):
        """Collective teardown, only after every caller has finished using outputs."""
        import torch
        import torch.distributed as dist

        if self.closed:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self.inbound.close(self.driver)
            self.outbound.close(self.driver)
        self.closed = True


def get_transport(sp, x, transports, prepare):
    """Share SGLang's agreed preparation and group/device cache construction.

    prepare(first) returns caller state and may allocate/validate its buffers.
    The constructor resolves the same get_sp_group().cpu_group in both callers.
    """
    import torch

    with HostStagedA2A.first_call(sp, x, transports):
        _require_eager(torch)
        group = sp.ulysses_group
        if group is None:
            raise RuntimeError("Ulysses process group is not initialized")
        key = (group, x.device.index)
        prepared = prepare(key not in transports)
    if key not in transports:
        transports[key] = HostStagedA2A(group, device=x.device.index)
    return transports[key], prepared


def install(usp):
    """Patch before measurement wrappers; allocate exactly as the original USP."""
    if validate_environment() is None or getattr(usp, "_h3bench_host_staged", False):
        return
    transports = {}

    def host_staged_all_to_all_single(x, role=None):
        import torch

        def prepare(first):
            shape = x.shape
            flat = x.flatten().contiguous()
            if not flat.is_cuda or flat.numel() % 2:
                raise ValueError("Host-staged Ulysses requires CUDA input with an even numel")
            output = (torch.empty_like(flat) if role is None else
                      usp._a2a_staging_buffer(role, flat.shape, flat.dtype, flat.device))
            if first:
                _validate_tensors(flat, output, flat.device.index)
            return flat, output, shape

        transport, (flat, output, shape) = get_transport(usp.get_sp_group(), x, transports, prepare)
        transport.exchange(flat, output)
        return output.reshape(shape)

    usp._usp_all_to_all_single = host_staged_all_to_all_single
    usp._h3bench_host_staged = True
    usp._h3bench_host_staged_transports = transports
