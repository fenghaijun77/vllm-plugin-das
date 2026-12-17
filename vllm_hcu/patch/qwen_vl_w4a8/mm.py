# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""SHM ownership stays with PyTorch. Stage only homogeneous pixel batches."""

import json
from threading import local
from time import perf_counter

import torch

_tls = local()
LIMIT = 768 * 1024**2  # bytes per slot, covers the 65535 x 4 patch budget
SLOTS = 2


class Staging:
    def __init__(self):
        self.slots = []
        self.stats = {"calls": 0, "hits": 0, "misses": 0, "busy": 0, "bytes": 0}

    def reserve(self):
        t = perf_counter()
        buf = torch.empty(LIMIT, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.slots.append((buf, torch.cuda.Event()))
        print(
            "[mm] reserved",
            LIMIT,
            "in ms",
            round((perf_counter() - t) * 1e3, 2),
            flush=True,
        )
        self.stats["misses"] += 1
        return self.slots[-1]

    def stage(self, batch, device):
        nbytes = sum(x.nbytes for x in batch)
        if not 1024**2 <= nbytes <= LIMIT:
            return None
        with torch.cuda.device(device):
            slot = next((p for p in self.slots if p[1].query()), None)
            if slot is None:
                if len(self.slots) == SLOTS:
                    self.stats["busy"] += 1
                    return None
                slot = self.reserve()
            else:
                self.stats["hits"] += 1
            buf, event = slot
            dst = buf[:nbytes].view(batch[0].dtype).view(-1, batch[0].size(1))
            torch.cat(batch, out=dst)
            try:
                out = dst.to(device, non_blocking=True)
                event.record(torch.cuda.current_stream(device))
            except BaseException:
                # Never recycle a slot if submission or recording failed.
                self.slots = [p for p in self.slots if p is not slot]
                raise
            self.stats["calls"] += 1
            self.stats["bytes"] += nbytes
            return out


def pool(device):
    key = torch.device(device)
    if not hasattr(_tls, "pools"):
        _tls.pools = {}
    if key not in _tls.pools:
        _tls.pools[key] = Staging()
    return _tls.pools[key]


def install(options):
    from vllm.distributed.device_communicators.shm_object_storage import MsgpackSerde
    from vllm.multimodal.inputs import MultiModalFlatField
    from vllm.v1.worker.gpu.mm.encoder_runner import PIN_MEMORY, EncoderRunner

    if "shm" in options:
        init = MsgpackSerde.__init__

        def owned(self, *args, **kwargs):
            init(self, *args, **kwargs)
            # share_mem=False still makes an owned clone before SHM release.
            if self.mm_decoder.share_mem:
                raise RuntimeError("SHM requires an owned copy before release")
            self.mm_decoder.pin_tensors = False
            print("[mm] SHM owned clone", flush=True)

        MsgpackSerde.__init__ = owned

    if "stage" in options:
        orig_init = EncoderRunner.__init__

        def init_runner(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if PIN_MEMORY and torch.device(self.device).type == "cuda":
                p = pool(self.device)
                if not p.slots:
                    p.reserve()

        EncoderRunner.__init__ = init_runner
        reduce = MultiModalFlatField.reduce_data

        def staged(self, elems, *, device=None, pin_memory=False):
            if (
                pin_memory
                and not self.keep_on_cpu
                and self.dim == 0
                and elems
                and device is not None
                and torch.device(device).type == "cuda"
                and not torch.cuda.is_current_stream_capturing()
                and all(
                    type(e.field) is MultiModalFlatField
                    and e.field.dim == 0
                    and isinstance(e.data, torch.Tensor)
                    and e.data.is_cpu
                    and e.data.ndim == 2
                    and e.data.shape[1] == 1536
                    and e.data.dtype == torch.bfloat16
                    and e.data.is_contiguous()
                    for e in elems
                )
            ):
                p = pool(device)
                out = p.stage([e.data for e in elems], device)
                if out is not None:
                    if p.stats["calls"] <= 20 or p.stats["calls"] % 50 == 0:
                        print("[mm] stage", list(out.shape), p.stats, flush=True)
                    return out
            return reduce(self, elems, device=device, pin_memory=pin_memory)

        MultiModalFlatField.reduce_data = staged

    if "mask" in options:
        gather = EncoderRunner.gather_mm_embeddings

        def gather_mask(
            self,
            req_ids,
            total_num_scheduled_tokens,
            num_scheduled_tokens,
            query_start_loc,
            prefill_lens,
            num_computed_tokens,
            draft_lookahead=0,
        ):
            if "lengths" in options:
                # CPU scheduler metadata only. Never synchronize the device or log IDs.
                print(
                    "[qwen_lengths]",
                    json.dumps(
                        {
                            "q": num_scheduled_tokens.tolist(),
                            "cached": num_computed_tokens.tolist(),
                            "lookahead": int(draft_lookahead),
                        }
                    ),
                    flush=True,
                )
            if (
                not self.is_realtime
                and not draft_lookahead
                and total_num_scheduled_tokens <= 65535
                and (num_computed_tokens >= prefill_lens).all()
            ):
                # Read-only, always zero. Concurrent DMA readers do not require fencing.
                if not hasattr(self, "_empty_mm_mask"):
                    self._empty_mm_mask = torch.zeros(
                        65535, device="cpu", dtype=torch.bool, pin_memory=PIN_MEMORY
                    )
                    print("[mm] shared decode mask", flush=True)
                return [], self._empty_mm_mask[:total_num_scheduled_tokens]
            return gather(
                self,
                req_ids,
                total_num_scheduled_tokens,
                num_scheduled_tokens,
                query_start_loc,
                prefill_lens,
                num_computed_tokens,
                draft_lookahead,
            )

        EncoderRunner.gather_mm_embeddings = gather_mask
