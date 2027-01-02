"""Shared CUDA sampling protocol, exercised without a CUDA device."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import pytest
import torch

from albumentations import batch
from albumentations.batch import _sampling, sample_brightness_contrast, sample_flip


@pytest.mark.parametrize("inner", ["flip", "brightness_contrast", "solarize", "posterize", "invert"])
@pytest.mark.parametrize("propagate", [False, True])
def test_cuda_sampling_reentry_and_recovery(inner: str, propagate: bool) -> None:
    # Forward a real CPU draw on the private copy, then invoke another sampler before publication.
    device = torch.device("cuda:0")
    handle = Mock(spec=torch.Generator, device=device)
    owner = torch.Generator().manual_seed(137)
    reference = owner.clone_state()
    handle.clone_state.side_effect = owner.clone_state
    rand = torch.rand

    def publish(private: torch.Generator) -> None:
        assert _sampling._CUDA_SAMPLE_LOCK.locked()
        owner.set_state(private.get_state())

    handle.graphsafe_set_state.side_effect = publish

    def attempt() -> bool:
        if not _sampling._CUDA_SAMPLE_LOCK.acquire(blocking=False):
            return False
        _sampling._CUDA_SAMPLE_LOCK.release()
        return True

    def sample() -> None:
        if inner == "flip":
            sample_flip(batch_size=17, direction="horizontal", device=device, generator=handle)
        elif inner == "brightness_contrast":
            sample_brightness_contrast(batch_size=17, device=device, generator=handle, p=0)
        else:
            getattr(batch, f"sample_{inner}")(batch_size=17, device=device, generator=handle, p=0.5)

    def draw(
        size: tuple[int, ...], *, generator: torch.Generator, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        assert device == handle.device
        draws = rand(size, generator=generator, dtype=dtype)
        assert not peer.submit(attempt).result(timeout=5)
        with pytest.raises(RuntimeError, match="Reentrant CUDA sampling"):
            sample()
        if propagate:
            sample()
        return draws

    @_sampling._cuda_sampling
    def retry() -> None:
        sample_flip(batch_size=4, direction="horizontal", device="cpu", generator=torch.Generator().manual_seed(137))

    with ThreadPoolExecutor(max_workers=1) as peer:
        with patch.object(torch, "rand", draw):
            if propagate:
                with pytest.raises(RuntimeError, match="Reentrant CUDA sampling"):
                    sample_brightness_contrast(batch_size=17, device=device, generator=handle)
                handle.graphsafe_set_state.assert_not_called()
            else:
                sample_brightness_contrast(batch_size=17, device=device, generator=handle)
                handle.graphsafe_set_state.assert_called_once()
                rand((3, 17), generator=reference)
        handle.clone_state.assert_called_once()
        assert torch.equal(owner.get_state(), reference.get_state())
        assert peer.submit(attempt).result(timeout=5)
        retry()
        peer.submit(retry).result(timeout=5)
