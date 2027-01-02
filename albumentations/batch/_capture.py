"""Detect graph capture and tensor transforms, where host reads and raw pointers are not recorded."""

import torch
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

# True under `vmap`, where `out=` variants and batched writes into plain tensors fail. Bound directly because eager
# calls run it, and a wrapper frame doubles its cost.
is_transformed = torch._C._are_functorch_transforms_active  # noqa: SLF001 - no public query


def is_captured() -> bool:
    """Require plain tensor ops: values read now would be frozen into the graph or be unreadable."""
    return (
        torch.compiler.is_compiling()
        or torch._C._is_tracing()  # noqa: SLF001 - jit tracing
        or is_transformed()  # vmap tensors have no storage
        or is_in_torch_dispatch_mode()  # FX proxy tracing included, pre-dispatch too
    )
