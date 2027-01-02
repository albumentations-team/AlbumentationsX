"""Detect graph capture and tensor transforms, where host reads and raw pointers are not recorded."""

import torch
from torch.utils._python_dispatch import is_in_torch_dispatch_mode


def is_captured() -> bool:
    """Require plain tensor ops: values read now would be frozen into the graph or be unreadable."""
    return (
        torch.compiler.is_compiling()
        or torch._C._is_tracing()  # noqa: SLF001 - jit tracing
        or torch._C._are_functorch_transforms_active()  # noqa: SLF001 - vmap tensors have no storage
        or is_in_torch_dispatch_mode()  # FX proxy tracing included, pre-dispatch too
    )
