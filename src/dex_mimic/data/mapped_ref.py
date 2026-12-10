"""Map an owned, pinned CPU tensor into the current CUDA address space."""
import ctypes
from ctypes.util import find_library
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _host_device_pointer():
    major = torch.version.cuda.split(".", 1)[0]
    wheel = Path(torch.__file__).resolve().parents[1] / "nvidia" / "cuda_runtime" / "lib"
    candidates = (wheel / f"libcudart.so.{major}", find_library("cudart"), f"libcudart.so.{major}")
    errors = []
    for candidate in candidates:
        if not candidate:
            continue
        try:
            library = ctypes.CDLL(str(candidate))
            function = library.cudaHostGetDevicePointer
            function.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
            function.restype = ctypes.c_int
            return function
        except (OSError, AttributeError) as error:
            errors.append(str(error))
    raise RuntimeError("Host reference storage requires a loadable CUDA runtime: " + "; ".join(errors))


def cuda_readonly(value, device="cuda"):
    """Return the pinned owner and a CUDA view for read-only indexing."""
    if value.device.type != "cpu" or not value.is_contiguous():
        raise ValueError("Mapped reference tensors must be contiguous CPU tensors")
    with torch.cuda.device(device):
        host = value.pin_memory()
        pointer = ctypes.c_void_p()
        error = _host_device_pointer()(ctypes.byref(pointer), ctypes.c_void_p(host.data_ptr()), 0)
        if error:
            raise RuntimeError(f"cudaHostGetDevicePointer returned {error}")
        cuda_device = torch.device("cuda", torch.cuda.current_device())
        storage = torch._C._construct_storage_from_data_pointer(pointer.value, cuda_device, host.nbytes)
        view = torch.empty(0, dtype=host.dtype, device=cuda_device).set_(
            storage, 0, host.shape, host.stride()
        )
    return host, view
