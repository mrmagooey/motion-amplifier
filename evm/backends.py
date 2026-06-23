"""Backend selector. numpy is the default module backend; torch is constructed
on demand (lazy import) so x86 imports never require torch/CUDA."""


def get_backend(name: str = "numpy", device: str = "cuda", half: bool = False):
    if name == "numpy":
        from . import backend
        return backend
    if name == "torch":
        from .backend_torch import TorchBackend
        return TorchBackend(device=device, half=half)
    raise ValueError(f"unknown backend: {name!r}")
