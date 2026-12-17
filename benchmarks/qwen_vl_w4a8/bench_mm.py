"""Use actual SHM reader, independent writer and reader mappings, and synthetic BF16 pixels."""

import threading
import uuid
from statistics import median
from time import perf_counter

import torch
from vllm.distributed.device_communicators.shm_object_storage import MsgpackSerde
from vllm.distributed.device_communicators.shm_object_storage import (
    SingleWriterShmObjectStorage as Store,
)
from vllm.distributed.device_communicators.shm_object_storage import (
    SingleWriterShmRingBuffer as Ring,
)
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
)

from vllm_hcu.patch.qwen_vl_w4a8.parallel_mm import Readers

torch.set_num_threads(1)
name = "vivo_bench_" + uuid.uuid4().hex
size = 300 * 1024**2
writer = Store(
    8 * 1024**2, 1, Ring(data_buffer_size=size, name=name, create=True), MsgpackSerde
)
reader = Store(
    8 * 1024**2,
    1,
    Ring(data_buffer_size=size, name=name, create=False),
    MsgpackSerde,
    threading.Lock(),
)
reader.ser_de.mm_decoder.pin_tensors = False
r = Readers(reader)
field = MultiModalFlatField(slices=[slice(0, 1344)])
values = [
    MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                field=field, data=torch.full((1344, 1536), k, dtype=torch.bfloat16)
            )
        }
    )
    for k in range(60)
]
try:
    for n in [18, 60]:
        ms = [[], []]
        for rep in range(5):
            for mode in range(2)[:: 1 if rep % 2 == 0 else -1]:
                keys = [
                    writer.put(f"{n}-{rep}-{mode}-{k}", v)
                    for k, v in enumerate(values[:n])
                ]
                t = perf_counter()
                res = (
                    r.fetch(keys) if mode == 1 else [reader.get(*pair) for pair in keys]
                )
                ms[mode].append((perf_counter() - t) * 1000)
                writer.free_unused()
                for v, out in zip(values[:n], res, strict=True):
                    assert torch.equal(v["pixel_values"].data, out["pixel_values"].data)
                del res
        print("items", n, "median ms", list(map(median, ms)), ms, flush=True)
finally:
    r.threads.shutdown()
    reader.close()
    writer.close()
del r, reader, writer
