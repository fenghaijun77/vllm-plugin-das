"""Opt-in launcher for the Qwen VL W4A8 TP1 experiment."""

import os

OPTIONS = {
    "shm",
    "stage",
    "mask",
    "parallel",
    "conv",
    "glu",
    "gelu",
    "rope",
    "residual",
    "check",
}


def parse_options(value):
    enabled = {item.strip() for item in value.split(",") if item.strip()}
    if unknown := enabled - OPTIONS:
        raise ValueError(f"Unknown VIVO_OPT: {sorted(unknown)}")
    for flag, required in {"parallel": {"shm"}, "residual": {"gelu", "rope"}}.items():
        if flag in enabled and not required <= enabled:
            raise ValueError(f"{flag} requires {sorted(required)}")
    if "check" in enabled and not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    return enabled


def install(options):
    if options & {"stage", "shm", "mask"}:
        import mm

        mm.install(options)
    if "parallel" in options:
        import parallel_mm

        parallel_mm.install()
    if options & {"gelu", "rope"}:
        import vision

        vision.install(options)
    if options & {"conv", "glu"}:
        import text_ops

        text_ops.install(options)
    print("[qwen_vl_w4a8]", os.getpid(), sorted(options), flush=True)


# vLLM spawns the EngineCore with the original script as __mp_main__.
if __name__ in {"__main__", "__mp_main__"}:
    install(parse_options(os.environ.get("VIVO_OPT", "")))

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    main()
