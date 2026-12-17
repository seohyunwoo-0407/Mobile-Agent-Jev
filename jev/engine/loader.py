"""Model loading shared by the dense baseline server and later engines.

Model env only (/home/hyeonrae/yes/envs/qwen3-vl/bin/python: torch 2.6.0+cu124,
transformers 4.57.0). No server code in here.

What it does, in order:
  1. refuses to run with experiment switches in the environment (QUANT_*, KV_*, ...):
     the model code under J/qwen3_vl reads QUANT_* at import time;
     refuses unless CUDA_VISIBLE_DEVICES names exactly one GPU of the allowed set
     {2,3,4,5,7} that nvidia-smi shows with < 100 MiB used (checked with nvidia-smi
     before CUDA is initialised; CUDA_DEVICE_ORDER defaults to PCI_BUS_ID here, and
     after CUDA init the device uuid is cross-checked). This applies to every caller,
     also a direct `python -m jev.server.dense_server` start;
  2. points `transformers.models.qwen3_vl.__path__` at J/qwen3_vl BEFORE the model
     class is imported (in the shared env that package otherwise resolves to another
     user's copy) and asserts the imported modules really come from there;
  3. loads model + processor exactly like the dense path of the old baseline server
     (OLD/run_model.py lines 54-55 and 69):
         Qwen3VLForConditionalGeneration.from_pretrained(
             MODEL_PATH, torch_dtype="auto", device_map="auto")
         AutoProcessor.from_pretrained(MODEL_PATH)
     with exactly one visible GPU, so "auto" places every weight on cuda:0.

Usage:
    from jev.engine.loader import load_model_and_processor
    model, processor, info = load_model_and_processor()
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

J_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QWEN_SOURCE = J_ROOT / "qwen3_vl"
DEFAULT_MODEL_PATH = "mPLUG/GUI-Owl-1.5-8B-Instruct"

# Environment prefixes / names that switch on experiment branches somewhere in the
# old code base. J/qwen3_vl itself only reads QUANT_*; the rest is refused so that a
# shell prepared for an old experiment cannot silently leak into a baseline run.
_FORBIDDEN_ENV_PREFIXES = ("QUANT_", "KV_", "PROBE_", "ATTNMAP_", "VISION_CACHE_", "KVMU_")
_FORBIDDEN_ENV_NAMES = ("PROMPT_ORDER", "QWEN3_VL_SOURCE")


def check_clean_environment() -> None:
    """Raise if an experiment switch of the old code base is present in os.environ."""
    bad = sorted(
        k for k in os.environ
        if k.startswith(_FORBIDDEN_ENV_PREFIXES) or k in _FORBIDDEN_ENV_NAMES)
    if bad:
        raise RuntimeError(
            "refusing to load the model with experiment variables set: " + ", ".join(bad))


# Shared-server GPU rule (same values as scripts/start_server.sh): 0 and 1 belong to
# other users, 6 reports "System is not in ready state" and runs about 4.4x slow.
# JEV_ALLOWED_GPUS (same variable as scripts/ab_start_engine.sh) overrides the list, e.g. "6" when the user asks for
# GPU 6 (user, 2026-12-15: v5 V3 on GPU 6).
ALLOWED_GPUS = tuple(int(x) for x in os.environ.get("JEV_ALLOWED_GPUS", "2 3 4 5 7").split())
# JEV_GPU_BUSY_MIB (same variable as scripts/ab_start_engine.sh) raises the limit to share a GPU with another engine
# of ours (user, 2026-12-15: v5 V3 next to B2 on GPU 2).
GPU_BUSY_MIB = int(os.environ.get("JEV_GPU_BUSY_MIB", "100"))


def query_gpus() -> list[dict]:
    """nvidia-smi rows [{index, uuid, memory_used_mib}] (no CUDA context is created)."""
    import subprocess

    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=60)
    rows = []
    for line in out.strip().splitlines():
        idx, uid, used = [x.strip() for x in line.split(",")]
        rows.append({"index": int(idx), "uuid": uid, "memory_used_mib": int(used)})
    return rows


def check_gpu_allowed(cuda_visible_devices, cuda_device_order, gpus,
                      allowed=ALLOWED_GPUS, busy_mib=GPU_BUSY_MIB) -> dict:
    """Maps CUDA_VISIBLE_DEVICES to a physical GPU and refuses a forbidden or busy one.

    cuda_visible_devices must name exactly one GPU: an nvidia-smi index (then
    CUDA_DEVICE_ORDER must be PCI_BUS_ID, otherwise the index can mean another
    GPU) or a GPU-<uuid> (prefix). Returns {physical_index, uuid, memory_used_mib}.
    """
    items = [x.strip() for x in (cuda_visible_devices or "").split(",") if x.strip()]
    if len(items) != 1:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={cuda_visible_devices!r}: it must name exactly one GPU "
            f"(allowed physical indices: {list(allowed)})")
    x = items[0]
    if x.isdigit():
        if cuda_device_order != "PCI_BUS_ID":
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES={x} is an index but CUDA_DEVICE_ORDER={cuda_device_order!r}; "
                "set CUDA_DEVICE_ORDER=PCI_BUS_ID so the index means the nvidia-smi index")
        row = next((g for g in gpus if g["index"] == int(x)), None)
    elif x.startswith(("GPU-", "MIG-")):
        hits = [g for g in gpus if g["uuid"].startswith(x)]
        row = hits[0] if len(hits) == 1 else None
    else:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES={x!r} is neither an index nor a GPU uuid")
    if row is None:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES={x!r} matches no GPU listed by nvidia-smi")
    if row["index"] not in allowed:
        raise RuntimeError(
            f"GPU {row['index']} is not allowed on this server (0 and 1 belong to other users, "
            f"6 is not in ready state); allowed: {list(allowed)}")
    if row["memory_used_mib"] >= busy_mib:
        raise RuntimeError(
            f"GPU {row['index']} is in use ({row['memory_used_mib']} MiB used, limit {busy_mib} MiB)")
    return {"physical_index": row["index"], "uuid": row["uuid"],
            "memory_used_mib_before_load": row["memory_used_mib"]}


def _sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_qwen3_vl_override(qwen_source: str | os.PathLike = DEFAULT_QWEN_SOURCE) -> Path:
    """Make `transformers.models.qwen3_vl` import its submodules from `qwen_source`.

    Must run before anything imports transformers.models.qwen3_vl.modeling_qwen3_vl.
    Idempotent for the same source. Returns the resolved source directory.
    """
    src = Path(qwen_source).resolve(strict=True)
    if not (src / "modeling_qwen3_vl.py").is_file():
        raise ValueError(f"not a qwen3_vl source folder: {src}")
    import transformers.models.qwen3_vl as pkg

    already = "transformers.models.qwen3_vl.modeling_qwen3_vl" in sys.modules
    if already:
        loaded = Path(sys.modules["transformers.models.qwen3_vl.modeling_qwen3_vl"].__file__).resolve()
        if src not in loaded.parents:
            raise RuntimeError(
                f"qwen3_vl was already imported from {loaded} before the override to {src}")
    pkg.__path__ = [str(src)]
    return src


def _assert_under(module, src: Path) -> str:
    f = Path(module.__file__).resolve()
    if src not in f.parents:
        raise AssertionError(f"{module.__name__} loaded from {f}, expected under {src}")
    return str(f)


def load_model_and_processor(
    model_path: str = DEFAULT_MODEL_PATH,
    qwen_source: str | os.PathLike = DEFAULT_QWEN_SOURCE,
    local_files_only: bool = True,
    require_single_gpu: bool = True,
):
    """Load GUI-Owl the way the old dense baseline server did.

    Returns (model, processor, info). `info` is a JSON-serialisable dict with the
    resolved model-code path, dtype, device and library versions.
    """
    check_clean_environment()
    # GPU rule first, before torch touches CUDA (nvidia-smi only). A process that has
    # not set CUDA_DEVICE_ORDER gets PCI_BUS_ID here, which takes effect because CUDA
    # reads it at initialisation; if CUDA is already initialised, the variable must
    # have been PCI_BUS_ID from the start.
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        order = os.environ.get("CUDA_DEVICE_ORDER")
    else:
        order = os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    gpu = check_gpu_allowed(os.environ.get("CUDA_VISIBLE_DEVICES"), order, query_gpus())
    if local_files_only:
        # The weights are in the HF cache. OLD/run_model.sh exported HF_HUB_OFFLINE=1;
        # huggingface_hub reads it at import, so this only helps if it is not imported
        # yet, and `local_files_only=True` below covers the other case.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    src = apply_qwen3_vl_override(qwen_source)

    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import transformers.models.qwen3_vl.modeling_qwen3_vl as modeling
    import transformers.models.qwen3_vl.processing_qwen3_vl as processing
    import transformers.models.qwen3_vl.quantization.quant_utils_asym_v8 as quant

    modeling_file = _assert_under(modeling, src)
    processing_file = _assert_under(processing, src)
    quant_file = _assert_under(quant, src)
    if Qwen3VLForConditionalGeneration.__module__ != modeling.__name__:
        raise AssertionError(
            f"model class comes from {Qwen3VLForConditionalGeneration.__module__}")

    qcfg = quant.get_quant_config()
    if qcfg.get("ia_q") or qcfg.get("w_q"):
        raise RuntimeError(f"quantisation is switched on in the model code: {qcfg}")

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible; set CUDA_VISIBLE_DEVICES to one free GPU")
    n_gpu = torch.cuda.device_count()
    if require_single_gpu and n_gpu != 1:
        raise RuntimeError(
            f"{n_gpu} GPUs visible; set CUDA_VISIBLE_DEVICES to exactly one GPU "
            "(device_map='auto' would otherwise spread the model)")
    # Cross-check the mapping with the device CUDA really opened.
    torch_uuid = str(getattr(torch.cuda.get_device_properties(0), "uuid", "") or "")
    if torch_uuid and torch_uuid.replace("GPU-", "") != gpu["uuid"].replace("GPU-", ""):
        raise RuntimeError(
            f"CUDA device 0 has uuid {torch_uuid}, expected GPU {gpu['physical_index']} ({gpu['uuid']})")
    gpu["torch_uuid_checked"] = bool(torch_uuid)

    extra ={"local_files_only": True} if local_files_only else {}
    t0 = time.perf_counter()
    # Same call as OLD/run_model.py:54-55 (`torch_dtype` is the spelling used there;
    # transformers 4.57 maps it to `dtype`).
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype="auto", device_map="auto", **extra)
    processor = AutoProcessor.from_pretrained(model_path, **extra)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    device_map = getattr(model, "hf_device_map", None) or {}
    placements = sorted({str(v) for v in device_map.values()})
    if require_single_gpu and placements not in (["0"], []):
        raise RuntimeError(f"model is not entirely on cuda:0: {placements}")
    param_devices = sorted({str(p.device) for p in model.parameters()})
    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    if model.training:
        raise AssertionError("from_pretrained returned a model in training mode")

    ip = processor.image_processor
    info = {
        "model_path": model_path,
        "model_name_or_path": getattr(model.config, "_name_or_path", None),
        "model_code_path": str(src),
        "modeling_file": modeling_file,
        "modeling_sha256": _sha256_file(modeling_file),
        "processing_file": processing_file,
        "quant_file": quant_file,
        "quant_config": {"ia_q": bool(qcfg.get("ia_q")), "w_q": bool(qcfg.get("w_q"))},
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "processor_class": type(processor).__name__,
        "image_processor_class": type(ip).__name__,
        "image_processor": {
            "patch_size": getattr(ip, "patch_size", None),
            "merge_size": getattr(ip, "merge_size", None),
            "size": dict(getattr(ip, "size", {}) or {}),
            "min_pixels": getattr(ip, "min_pixels", None),
            "max_pixels": getattr(ip, "max_pixels", None),
        },
        "dtype": str(model.dtype),
        "param_dtypes": param_dtypes,
        "device": str(model.device),
        "param_devices": param_devices,
        "hf_device_map_placements": placements,
        "n_layers": len(model.model.language_model.layers),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "gpu": gpu,
        "gpu_name": torch.cuda.get_device_name(0),
        "local_files_only": bool(local_files_only),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "load_seconds": round(load_s, 3),
    }
    return model, processor, info
