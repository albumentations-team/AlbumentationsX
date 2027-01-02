"""Flat BCDHW addressing shared by the Triton kernels and CPU checks."""

from __future__ import annotations


def plane_indices(plane: int, split: int, pixels: int, chunk: int, splits: int) -> tuple[int, int, int]:
    """Return the first input index, remaining valid pixels and partial-sum index."""
    start = split * chunk
    return plane * pixels + start, pixels - start, plane * splits + split


def slice_plane(index: int, channel: int, channels: int, depth: int) -> int:
    """Find the BCD plane for one channel of a flat (batch, depth) slice."""
    row = index // depth
    return (row * channels + channel) * depth + index % depth


def blend_indices(index: int, pixels: int, channels: int, depth: int) -> tuple[int, int]:
    """Map a flat pixel to its volume factor and slice offset."""
    plane = index // pixels
    row = (plane // depth) // channels
    return row, row * depth + plane % depth
