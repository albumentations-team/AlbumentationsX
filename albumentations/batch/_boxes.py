"""Tensor form of per-sample boxes, for graphs that cannot read box coordinates on the host."""

import torch


def box_mask(boxes: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Mark the pixels of `values` [B, ..., H, W] inside any of each sample's (B, K, 4) boxes, clipped to the image."""
    boxes = boxes.to(values.device)
    rows = torch.arange(values.size(-2), device=values.device)
    columns = torch.arange(values.size(-1), device=values.device)
    top, bottom, left, right = boxes.unsqueeze(-1).unbind(-2)
    inside_rows = (rows >= top) & (rows < bottom)
    inside_columns = (columns >= left) & (columns < right)
    # One box at a time: a [B, K, H, W] intermediate grows with the number of holes.
    mask = torch.zeros((boxes.shape[0], len(rows), len(columns)), dtype=torch.bool, device=values.device)
    for box_rows, box_columns in zip(inside_rows.unbind(1), inside_columns.unbind(1), strict=True):
        mask = mask | (box_rows.unsqueeze(-1) & box_columns.unsqueeze(-2))
    return mask.view((boxes.shape[0],) + (1,) * (values.ndim - 3) + mask.shape[1:])
