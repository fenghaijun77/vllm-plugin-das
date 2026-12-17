# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Optional TP1 SHM reader. Keep ownership and reference counting unchanged."""

import copy
import threading
from concurrent.futures import ThreadPoolExecutor, wait


class Readers:
    def __init__(self, store, workers=4):
        self.store = store
        self.threads = ThreadPoolExecutor(workers, thread_name_prefix="pixel_reader")
        self.local = threading.local()

    def read(self, pair):
        # MsgpackDecoder uses mutable aux_buffers. Give every reader its own
        # decoder and keep the original reader lock and shared ring buffer.
        if not hasattr(self.local, "store"):
            store = copy.copy(self.store)
            store.ser_de = store.serde_class()
            store.ser_de.mm_decoder.pin_tensors = False
            self.local.store = store
        return self.local.store.get(*pair)

    def fetch(self, pairs):
        futures = [self.threads.submit(self.read, pair) for pair in pairs]
        wait(futures)
        return [f.result() for f in futures]


def install():
    from vllm.distributed.device_communicators.shm_object_storage import MsgpackSerde
    from vllm.multimodal.cache import ShmObjectStoreReceiverCache as Receiver

    orig = Receiver.get_and_update_features

    def receive(self, mm_features):
        items = [f for f in mm_features if f.data is not None]
        if (
            len(items) < 8
            or self.world_size != 1
            or self._shm_cache.serde_class is not MsgpackSerde
            or not all(
                f.modality == "image"
                and "address" in f.data
                and "monotonic_id" in f.data
                for f in items
            )
        ):
            return orig(self, mm_features)
        pairs = [(f.data["address"].data, f.data["monotonic_id"].data) for f in items]
        if len(set(pairs)) != len(pairs):
            return orig(self, mm_features)
        if not hasattr(self, "_pixel_readers"):
            self._pixel_readers = Readers(self._shm_cache)
            print("[parallel_mm] active", len(items), flush=True)
        for f in items:
            self.touch_receiver_cache_item(f.mm_hash or f.identifier, f.data)
        values = self._pixel_readers.fetch(pairs)
        for f, v in zip(items, values, strict=True):
            f.data = v
        return mm_features

    Receiver.get_and_update_features = receive
