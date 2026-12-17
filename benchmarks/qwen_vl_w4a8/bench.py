import json
import os
import statistics
import sys
from types import SimpleNamespace

import torch
from flash_attn.ops.triton.rotary import apply_rotary
from lightop.quant import per_token_quant_int8

from vllm_hcu.patch.qwen_vl_w4a8 import text_ops, vision

bf = torch.bfloat16
torch.manual_seed(234)
assert torch.cuda.is_available()
print(
    os.environ["HIP_VISIBLE_DEVICES"], torch.cuda.get_device_properties(0), flush=True
)


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=bf)


def compare(op, m, cases, check=True):
    if check:
        ref = cases["orig"]()
        for name, run in list(cases.items())[1:]:
            act = run()
            eq = [torch.equal(x, y) for x, y in zip(ref, act, strict=True)]
            if not all(eq):
                raise AssertionError((op, m, name, eq))
            del act
        del ref
    for fn in cases.values():
        fn()
        fn()
    torch.cuda.synchronize()
    times = {k: [] for k in cases}
    for rep in range(6):
        for k in list(cases)[:: 1 if rep % 2 == 0 else -1]:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(4):
                cases[k]()
            b.record()
            b.synchronize()
            times[k].append(a.elapsed_time(b) / 4)
    med = {k: round(statistics.median(v), 5) for k, v in times.items()}
    print(op, m, med, flush=True)
    with open("micro.jsonl", "a") as f:
        f.write(json.dumps({"op": op, "m": m, "ms": med, "samples": times}) + "\n")


def visual_quant(m):
    x = rand(m, 1, 1152)
    x[0].zero_()
    x[1] *= 1e-12
    x[2, 0, -1] = 128
    compare(
        "quant1152",
        m,
        {
            "orig": lambda: per_token_quant_int8(x),
            "split": lambda: vision.quant1152(x),
        },
    )


def visual(m):

    x = rand(m, 4304)
    b = rand(4304)
    x[0] = -b
    compare(
        "gelu",
        m,
        {
            "orig": lambda: per_token_quant_int8(torch.nn.functional.gelu(x + b)),
            "fused": lambda: vision.gelu_quant(x, b),
            "w2": lambda: vision.gelu_quant(x, b, 2),
        },
    )
    del x, b
    x = rand(m, 3456)
    b = rand(3456)
    phase = rand(m, 36)
    c, s = phase.cos(), phase.sin()

    def reference():
        z = (x + b).view(m, 3, 16, 72)
        qk = apply_rotary(z[:, :2].transpose(0, 1).contiguous(), c, s)
        return qk[:1], qk[1:], z[None, :, 2]

    compare(
        "rope",
        m,
        {
            "orig": reference,
            "fused": lambda: vision.rope(x, b, c, s),
            "h8": lambda: vision.rope(x, b, c, s, 8),
        },
    )


def conv(m):
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as cc
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

    loc = torch.tensor([0, 1, 4, 21, m // 3, m], dtype=torch.int32)
    nums, bp, off = compute_causal_conv1d_metadata(loc, device=torch.device("cuda"))
    meta = SimpleNamespace(nums_dict=nums, batch_ptr=bp, token_chunk_offset_ptr=off)
    x = rand(m, 8192).T
    w = rand(8192, 4)
    state = rand(7, 3, 8192).transpose(1, 2)
    src = state.clone()
    opts = {
        "query_start_loc": loc.cuda(),
        "cache_indices": torch.tensor(
            [2, 1, 4, 6, 5], device="cuda", dtype=torch.int32
        ),
        "has_initial_state": torch.tensor(
            [True, False, True, True, False], device="cuda"
        ),
        "conv_states": state,
        "activation": "silu",
        "metadata": meta,
        "validate_data": True,
    }
    orig = cc._causal_conv1d_fwd_kernel

    def run(k):
        cc._causal_conv1d_fwd_kernel = k
        return cc.causal_conv1d_fn(x, w, None, **opts)

    candidates = {"orig": orig}
    for cfg in [(256, 1), (256, 2), (512, 1), (512, 2), (1024, 4)]:
        candidates[str(cfg)] = text_ops.Conv(orig, cfg)
    y = run(orig)
    expected = state.clone()
    try:
        for k in candidates.values():
            state.copy_(src)
            assert torch.equal(y, run(k)) and torch.equal(state, expected)
        compare(
            "conv",
            m,
            {name: lambda k=k: run(k) for name, k in candidates.items()},
            False,
        )
    finally:
        cc._causal_conv1d_fwd_kernel = orig


def moe(m):
    from aiter.fused_moe_c import moe_c_silu_and_mul, per_token_quant_int8

    x = rand(m * 8, 1024)
    y = x.new_empty(m * 8, 512)

    def reference():
        moe_c_silu_and_mul(y, x)
        return per_token_quant_int8(y)

    compare(
        "glu",
        m,
        {
            "orig": reference,
            "fused": lambda: text_ops.glu(x),
            "r2": lambda: text_ops.glu(x, 2),
        },
    )


def stage():
    from vllm_hcu.patch.qwen_vl_w4a8 import mm

    p = mm.Staging()
    device = torch.device("cuda:0")
    streams = [torch.cuda.Stream() for _ in range(2)]
    refs = []
    for m in [24192, 94080, 188448, 76992, 55104, 166656, 8064, 24192]:
        a = (
            torch.arange(m, dtype=torch.float32)
            .to(bf)
            .view(-1, 1)
            .expand(-1, 1536)
            .contiguous()
        )
        with torch.cuda.stream(streams[len(refs) % 2]):
            out = p.stage([a[:123], a[123:]], device)
            if out is None:
                torch.cuda.synchronize()
                out = p.stage([a], device)
            refs.append((a, out))
    torch.cuda.synchronize()
    for a, b in refs:
        assert torch.equal(a, b.cpu())
    print("stage pass", p.stats, flush=True)


with torch.inference_mode():
    if "quant1152" in sys.argv:
        for m in [1672, 42624, 98648, 145152, 248640]:
            visual_quant(m)
    if "vision" in sys.argv:
        for m in [8064, 24192, 55104, 76992, 94080, 166656, 188448]:
            visual(m)
    if "conv" in sys.argv:
        for m in [2674, 8448, 25369, 51394, 42424]:
            conv(m)
    if "moe" in sys.argv:
        for m in [8448, 32768, 18626, 9656, 25369, 24395, 12960, 8453]:
            moe(m)
    if "stage" in sys.argv:
        stage()
