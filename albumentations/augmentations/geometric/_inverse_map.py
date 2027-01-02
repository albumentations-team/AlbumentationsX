"""Invert a sampled 2D pull map in displacement space, sharing geometry across volume slices.

Start with the differential at each supported pixel. Newton steps use the
cell under the proposed endpoint. When a step stalls, search complete cells
in bounded batches and verify the chosen trial in the ordinary loop.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import cast

import numpy as np
from numpy.typing import NDArray

from . import _bilinear as bilinear
from ._bilinear import (
    MIN_DET,
    TOLERANCE,
    Array,
    Grid,
    Indices,
    Jacobian,
    Location,
    Maps,
    Mask,
    Point,
    Query,
    Shape,
    inside_map,
    select,
)

_Slopes = tuple[Array, Array, Array]
_StepData = tuple[_Slopes, _Slopes, Array, Mask, Mask]
_Corners = tuple[Indices, Indices, Array, Array]


def pull_jacobian(map_x: Grid, map_y: Grid) -> tuple[tuple[Grid, Grid, Grid, Grid], Grid, Mask]:
    """Compute the float32 derivatives, determinant and shared start validity mask."""
    if min(map_x.shape) < 2:
        invalid = np.full_like(map_x, np.nan)
        return (invalid, invalid, invalid, invalid), invalid, np.zeros_like(map_x, dtype=bool)
    xy, xx = cast("tuple[Grid, Grid]", np.gradient(map_x))
    yy, yx = cast("tuple[Grid, Grid]", np.gradient(map_y))
    det = np.subtract(xx * yy, xy * yx, dtype=np.float32)
    return (xx, xy, yx, yy), det, np.isfinite(det) & (np.abs(det) > MIN_DET)


def _interpolate(start: Array, end: Array, fraction: Array) -> tuple[Array, Array]:
    """Return the value and the same difference used to interpolate it."""
    # Ignore a missing corner only where its weight is exactly zero, including on NaN seams.
    delta = end - start
    value = start + fraction * delta
    np.copyto(value, start, where=fraction == 0)
    np.copyto(value, end, where=fraction == 1)
    return value, delta


def _corners(grid: Grid, left: Indices, top: Indices) -> Array:
    """Gather owned corners in winding order, independent of the interpolation origin."""
    corners = np.empty((4, left.size), dtype=np.float64)
    corners[0] = grid[top, left]
    corners[1] = grid[top, left + 1]
    corners[2] = grid[top + 1, left + 1]
    corners[3] = grid[top + 1, left]
    return corners


def _evaluate(maps: Maps, query: Query) -> tuple[Point, _StepData, Array, _Corners]:
    """Reuse the interpolation differences if a Newton step is needed."""
    left, top = query.cell(maps[0].shape)
    u, v, flip_x, flip_y = query.local(left, top)
    cx, cy = _corners(maps[0], left, top), _corners(maps[1], left, top)

    def evaluate(corners: Array) -> tuple[Array, _Slopes, Array]:
        tl, tr, br, bl = corners
        if flip_x.any():
            tl, tr = np.where(flip_x, tr, tl), np.where(flip_x, tl, tr)
            bl, br = np.where(flip_x, br, bl), np.where(flip_x, bl, br)
        if flip_y.any():
            tl, bl = np.where(flip_y, bl, tl), np.where(flip_y, tl, bl)
            tr, br = np.where(flip_y, br, tr), np.where(flip_y, tr, br)
        upper, top_dx = _interpolate(tl, tr, u)
        lower, bottom_dx = _interpolate(bl, br, u)
        value, dy = _interpolate(upper, lower, v)
        # Bound interpolation roundoff from the inputs, before cancellation.
        scale = np.fmax(np.fmax(np.abs(tl), np.abs(tr)), np.fmax(np.abs(bl), np.abs(br)))
        return value, (top_dx, bottom_dx, dy), scale

    # Membership compacts and extends the corners in place. Keep independent differences in query order.
    px, slopes_x, scale_x = evaluate(cx)
    py, slopes_y, scale_y = evaluate(cy)
    return (
        (query.target[0] - px, query.target[1] - py),
        (slopes_x, slopes_y, v, flip_x, flip_y),
        scale_x + scale_y,
        (left, top, cx, cy),
    )


def _jacobian(data: _StepData, step: Mask) -> Jacobian:
    """Finish derivatives only for unresolved rows, after membership has reused the corner buffers."""
    slopes_x, slopes_y, v, flip_x, flip_y = data
    selected = slice(None) if step.all() else np.flatnonzero(step)
    position, reverse_x, reverse_y = v[selected], flip_x[selected], flip_y[selected]

    def derivatives(slopes: _Slopes) -> Point:
        top_dx, bottom_dx, dy = slopes
        dx, _ = _interpolate(top_dx[selected], bottom_dx[selected], position)
        vertical = dy[selected]
        return np.where(reverse_x, -dx, dx), np.where(reverse_y, -vertical, vertical)

    return *derivatives(slopes_x), *derivatives(slopes_y)


def _solve_step(
    maps: Maps, query: Query, jacobian: Jacobian, residual: Point, scale: Array, absorbed: Point
) -> tuple[Point, Mask]:
    """Return the next Newton proposal in displacement space."""
    shift = query.shift
    xx, xy, yx, yy = jacobian
    rx, ry = residual
    determinant = xx * yy - xy * yx
    nx, ny = yy * rx - xy * ry, xx * ry - yx * rx
    stable = np.isfinite(determinant) & (np.abs(determinant) > MIN_DET)
    dx = np.divide(nx, determinant, out=np.zeros_like(rx), where=stable)
    dy = np.divide(ny, determinant, out=np.zeros_like(ry), where=stable)
    # Recompute if cancellation risks losing half the binary64 bits.
    bound = np.sqrt(np.finfo(np.float64).eps) * scale
    # Derivative error scales with residual, interpolation error with the opposite column.
    small = bound * (np.abs(rx) + np.abs(ry))
    # Bound the distance to a seam or outer edge in determinant units.
    step = np.maximum(np.abs(dx), np.abs(dy))
    dx += shift[0]
    dy += shift[1]
    distance = np.minimum(np.abs(dx - 0.5 * np.rint(2 * dx)), np.abs(dy - 0.5 * np.rint(2 * dy)))
    uncertainty = (
        128
        * np.finfo(np.float64).eps
        * (scale * (np.abs(rx) + np.abs(ry) + scale * (1 + step)) + np.abs(determinant) * (max(maps[0].shape) + step))
    )
    refine = np.isfinite(determinant) & (
        (distance * np.abs(determinant) <= uncertainty)
        | (np.abs(np.abs(determinant) - MIN_DET) <= bound * scale)
        | (np.abs(nx) <= small + bound * (np.abs(xy) + np.abs(yy)))
        | (np.abs(ny) <= small + bound * (np.abs(xx) + np.abs(yx)))
    )
    if refine.any():
        (dx[refine], dy[refine]), stable[refine] = bilinear.refine_step(
            maps, query.take(refine), select(absorbed, refine)
        )
    return (dx, dy), stable & np.isfinite(dx) & np.isfinite(dy)


def _extend(cells: _Corners, shape: Shape) -> tuple[Mask, Mask]:
    """Extend only the outer cells in place and identify the two open edges."""
    height, width = shape
    left, top, cx, cy = cells
    right_edge, bottom_edge = left == width - 2, top == height - 2
    edge = np.flatnonzero((left == 0) | right_edge | (top == 0) | bottom_edge)
    if edge.size:
        west, east = left[edge] == 0, right_edge[edge]
        north, south = top[edge] == 0, bottom_edge[edge]
        for corners in (cx, cy):
            outer = corners[:, edge]
            tl, tr, br, bl = outer
            # On a length-two axis both ends extend from the same original difference.
            upper, lower = (tr - tl) * 0.5, (br - bl) * 0.5
            tl -= upper * west
            tr += upper * east
            bl -= lower * west
            br += lower * east
            left_half, right_half = (bl - tl) * 0.5, (br - tr) * 0.5
            tl -= left_half * north
            tr -= right_half * north
            bl += left_half * south
            br += right_half * south
            corners[:, edge] = outer
    return right_edge, bottom_edge


def _compact(cells: _Corners, check: Mask) -> _Corners:
    """Reuse entire blocks when possible and keep filtered corner rows contiguous."""
    if check.all():
        return cells
    left, top, cx, cy = cells
    indices = np.flatnonzero(check)
    # The block owns these arrays. Compact each one before allocating the
    # side products so both full and filtered corners do not stay live.
    n = indices.size
    for values in cells:
        values[..., :n] = values.take(indices, axis=-1)
    return left[:n], top[:n], cx[:, :n], cy[:, :n]


def _trial_cells(maps: Maps, query: Query, supplied: Location) -> _Corners:
    """At a seam, prefer the supplying cell over a possibly incomplete neighbor."""
    x, y = query.point
    shift = query.shift
    col, row = supplied
    left, top = query.cell(maps[0].shape)
    left = np.where((col >= 0) & (x == col + 1) & (shift[0] == np.rint(shift[0])), col, left)
    top = np.where((row >= 0) & (y == row + 1) & (shift[1] == np.rint(shift[1])), row, top)
    return left, top, _corners(maps[0], left, top), _corners(maps[1], left, top)


def _quad_geometry(corners: Point, target: Point) -> tuple[Array, Array]:
    """Return signed turns and target side products in winding order."""
    cx, cy = corners
    turns, sides = np.empty_like(cx), np.empty_like(cx)
    # Walk four edges in winding order, vectorizing each product over all cells.
    prev_x, prev_y = cx[0] - cx[-1], cy[0] - cy[-1]
    for i in range(4):
        j = (i + 1) % 4
        ex, ey = cx[j] - cx[i], cy[j] - cy[i]
        turns[i - 1] = prev_x * ey - prev_y * ex
        sides[i] = ex * (target[1] - cy[i]) - ey * (target[0] - cx[i])
        prev_x, prev_y = ex, ey
    return turns, sides


def _contains(maps: Maps, cells: _Corners, query: Query, exact: Mask) -> tuple[Mask, Mask]:
    """Certify membership separately from the residual, including the two open edges."""
    point, shift, target = query.point, query.shift, query.target
    height, width = maps[0].shape
    x, y = point
    left, top, cx, cy = cells
    right_edge, bottom_edge = _extend(cells, maps[0].shape)
    turns, sides = _quad_geometry((cx, cy), target)
    scale_x = np.max(np.abs(cx), axis=0)
    scale_y = np.max(np.abs(cy), axis=0)
    # Residual expansions omit nonfinite samples on supported seams. Their
    # refined turns cannot certify a rectangle that needs the missing corner.
    complete = np.isfinite(scale_x) & np.isfinite(scale_y)
    # Roundoff selects products to recompute without widening the domain.
    eps = 64 * np.finfo(np.float64).eps
    uncertain = complete & (np.min(np.abs(turns), axis=0) <= eps * scale_x * scale_y)
    if uncertain.any():
        turns[:, uncertain] = bilinear.turns_at_corners(maps, left[uncertain], top[uncertain])
    convex = complete & ((turns > 0).all(axis=0) | (turns < 0).all(axis=0))
    scale_x += np.abs(target[0])
    scale_y += np.abs(target[1])
    close = convex & (np.min(np.abs(sides), axis=0) <= eps * scale_x * scale_y)
    if close.any():
        sides[:, close] = bilinear.side_products(maps, left[close], top[close], select(target, close))

    sides *= np.sign(turns[0])
    accepted = convex & (sides >= 0).all(axis=0)
    accepted &= ~(right_edge & (sides[1] == 0)) & ~(bottom_edge & (sides[2] == 0))

    # Folds need a root in the stored interval or a regular rectangle
    # connecting it to the query. Incomplete seams can use only supported samples.
    other = np.zeros_like(accepted)
    verify = ~convex
    if verify.any():
        accepted[verify], other[verify], _ = bilinear.verify_root(
            maps,
            left[verify],
            top[verify],
            query.take(verify),
            repeated_only=~exact[verify],
            regular=complete[verify] & ~exact[verify],
        )
    on_line = ~accepted & ((shift[0] == np.rint(shift[0])) | (shift[1] == np.rint(shift[1])))
    if on_line.any():
        accepted[on_line] = bilinear.incident_roots(maps, left[on_line], top[on_line], query.take(on_line))
    # A floor-selected cell may miss a solution off the shared edge of its
    # neighbor. A finite query can still request a regular joint trial there.
    seam = ((x == np.floor(x)) & (x > 0) & (x < width - 1)) | ((y == np.floor(y)) & (y > 0) & (y < height - 1))
    return accepted, ~accepted & (other | (exact & seam))


def _convergence(
    maps: Maps, query: Query, inside: Mask, residual: Point, scale: Array, cells: _Corners, trial_cells: Indices | None
) -> tuple[Mask, Mask, Array]:
    """Refine the residual in place for both membership and the next Newton step."""
    point, shift, target = query.point, query.shift, query.target
    height, width = maps[0].shape
    x, y = point
    rx, ry = residual
    error = np.hypot(rx, ry)
    rounded_zero = error == 0
    # Zero and the convergence limit are separate decision boundaries. A
    # cancelled component matters even well below the limit if it changes
    # the membership proof or prevents a boundary probe from moving.
    bound = 64 * np.finfo(np.float64).eps * (scale + np.abs(target[0]) + np.abs(target[1]))
    uncertain = np.isfinite(error) & (
        (np.abs(error - TOLERANCE) <= bound) | ((error <= bound) & (~rounded_zero | ~inside))
    )
    suspect_hit = rounded_zero | (uncertain & (error <= TOLERANCE))
    if uncertain.any():
        rx[uncertain], ry[uncertain] = query.take(uncertain).residual(maps, cells[0][uncertain], cells[1][uncertain])
        error[uncertain] = np.hypot(rx[uncertain], ry[uncertain])

    done = inside & (error <= TOLERANCE)
    other = np.zeros_like(done)
    # A rounded zero on a fold still needs its location proof even when
    # the refined residual is small but nonzero.
    check_zero = rounded_zero | (error == 0)
    # An exact interior integer hit is the sample itself. An interpolated
    # zero can hide an exit or a different branch of a folded cell.
    check = done & (
        ~check_zero
        | (shift[0] != np.rint(shift[0]))
        | (shift[1] != np.rint(shift[1]))
        | (x < 1)
        | (x >= width - 2)
        | (y < 1)
        | (y >= height - 2)
    )
    if check.any():
        subset = query.take(check)
        if trial_cells is None:
            checked = _compact(cells, check)
        else:
            checked = _trial_cells(maps, subset, (trial_cells[0, check], trial_cells[1, check]))
        done[check], other[check] = _contains(maps, checked, subset, check_zero[check])
    # A rejected rounded hit has no reliable ordinary direction. An
    # independently located trial can still be verified at the next step.
    other |= ~done & suspect_hit & (inside | (error > 0))
    return done, other, error


_Bounds = tuple[Array, Array, Array, Array]


def _tile_bounds(map_x: Grid, map_y: Grid, *, diagonal: bool = False) -> list[_Bounds]:
    """Bound 2x2 cell tiles along X and Y or X+Y and X-Y, then group neighboring tiles."""

    def reduce_tiles(values: Array, op: np.ufunc) -> Array:
        rows = op.reduceat(values, np.arange(0, values.shape[0], 2), axis=0)
        return op.reduceat(rows, np.arange(0, values.shape[1], 2), axis=1)

    def extend(grid: Grid, direction: float) -> Array:
        # A bilinear component takes its extrema at corners. Extend only
        # the perimeter, rounding outwards at each operation. At a corner
        # the second extension can cancel the first almost completely.
        outer, inner = [0, -1], [1, -2]
        # Both products of the original float32 samples are exact in float64.
        side = 1.5 * grid[:, outer].astype(np.float64) - 0.5 * grid[:, inner].astype(np.float64)
        edge = grid.astype(np.float64)
        with np.errstate(under="ignore"):
            # The second row enters with a negative weight, so use
            # the opposite horizontal bound for its two ends.
            edge[:, outer] = np.nextafter(side, direction)
            opposite = edge[inner]
            opposite[:, outer] = np.nextafter(side[inner], -direction)
            delta = np.nextafter(edge[outer] - opposite, direction)
            edge[outer] = np.nextafter(edge[outer] + delta * 0.5, direction)
        return edge

    def reduce_cells(edge: Array, op: np.ufunc) -> Array:
        rows = op(edge[:-1], edge[1:])
        return reduce_tiles(op(rows[:, :-1], rows[:, 1:]), op)

    def bounds(op: np.ufunc, direction: float) -> Point:
        if diagonal:
            # Both projections are bilinear too. Extend before combining so
            # cancellation at a corner cannot shrink either interval. For
            # X-Y the bound on Y must point in the opposite direction.
            x = extend(map_x, direction)
            return (
                reduce_cells(x + extend(map_y, direction), op),
                reduce_cells(x - extend(map_y, -direction), op),
            )
        return reduce_cells(extend(map_x, direction), op), reduce_cells(extend(map_y, direction), op)

    # A missing vertex must not hide a neighboring complete cell.
    x0, y0 = bounds(np.fmin, -np.inf)
    x1, y1 = bounds(np.fmax, np.inf)
    level = x0, x1, y0, y1
    levels = [level]
    while max(level[0].shape) > 2:
        x0, x1, y0, y1 = level
        level = (
            reduce_tiles(x0, np.fmin),
            reduce_tiles(x1, np.fmax),
            reduce_tiles(y0, np.fmin),
            reduce_tiles(y1, np.fmax),
        )
        levels.append(level)
    return levels


def _candidate_cells(maps: Maps, left: Indices, top: Indices, target: Point) -> Mask:
    """Exclude interior cells whose corner ranges cannot contain the target."""
    height, width = maps[0].shape
    inside = np.ones(left.size, dtype=bool)
    for grid, value in zip(maps, target, strict=True):
        corners = _corners(grid, left, top)
        inside &= (corners.min(axis=0) <= value) & (value <= corners.max(axis=0))
    # Perimeter cells extrapolate beyond the sampled corners.
    return inside | (top == 0) | (left == 0) | (top == height - 2) | (left == width - 2)


def _trial(
    maps: Maps,
    left: Indices,
    top: Indices,
    target: Point,
    origin: Point,
    rejected: Point | None,
    previous: Indices | None,
) -> tuple[Array, Array, NDArray[np.int8]]:
    """Choose a representable shift from the two paired roots of a complete cell."""
    (dx, dy, keep), (other_x, other_y, other) = bilinear.roots(maps, left, top, target, origin)
    # A target can have two roots in a cell and more in adjacent cells.
    # Compare their represented shifts before spending the next evaluation.
    pairs, indices = np.nonzero(np.stack((keep, other)))
    scores = np.zeros((2, keep.size), dtype=np.int8)
    if indices.size:
        sx = np.stack((dx, other_x))[pairs, indices]
        sy = np.stack((dy, other_y))[pairs, indices]
        starts = select(origin, indices)
        x, y = starts[0] + sx, starts[1] + sy
        col, row = left[indices], top[indices]
        query = Query((x, y), (sx, sy), select(target, indices))
        proven, _, error = bilinear.verify_root(maps, col, row, query)
        # A stored root can straddle a fold. Require ordinary membership before preferring it.
        check = proven & (error > 0)
        if check.any():
            subset = query.take(check)
            cells = _trial_cells(maps, subset, (col[check], row[check]))
            proven[check], _ = _contains(maps, cells, subset, np.zeros_like(proven[check]))
        stored = inside_map(starts, (sx.astype(np.float32), sy.astype(np.float32)), maps[0].shape)
        # A provisional trial can still pass the ordinary evaluation. Prefer
        # a proven location, then storage inside the domain and an exact hit.
        rank = 1 + proven + (proven & stored) + ((error == 0) & stored)
        if rejected is not None:
            # A complete neighbor can justify the same point on a failed
            # seam. The cell that just supplied a rejected trial cannot.
            repeated = (sx == rejected[0][indices]) & (sy == rejected[1][indices])
            if previous is not None:
                same_cell = (previous[0, indices] == col) & (previous[1, indices] == row)
                rank[repeated & same_cell] = 0
            rank[repeated & ~proven] = 0
        scores[pairs, indices] = rank
    use = scores[1] > scores[0]
    dx[use], dy[use] = other_x[use], other_y[use]
    return dx, dy, np.maximum(scores[0], scores[1])


def _project(origin: Point, shift: Point, point: Point, shape: Shape) -> None:
    """Project in place, preserving a tiny orthogonal offset even if its absolute position rounded."""
    for start, offset, coord, length in zip(origin, shift, point, shape[::-1], strict=True):
        outside = (coord < -0.5) | (coord >= length - 0.5)
        np.clip(coord, -0.5, length - 0.5, out=coord)
        offset[outside] = coord[outside] - start[outside]


def _stalled(origin: Point, probe: Point, shift: Point, shape: Shape) -> Mask:
    """An outside proposal must change the projected point to justify another probe."""
    projected = shift[0].copy(), shift[1].copy()
    _project(origin, projected, (origin[0] + shift[0], origin[1] + shift[1]), shape)
    return (projected[0] == probe[0]) & (projected[1] == probe[1]) & ~inside_map(origin, shift, shape)


def _probe(
    origin: Point,
    shift: Point,
    active: Indices,
    shape: Shape,
    *,
    allow_edge_probe: bool,
) -> tuple[Indices, Point, Point, Mask]:
    """Project outside probes for ordinary maps and leave model exits for the elastic inverse."""
    dx, dy = select(shift, active)
    inside = inside_map(origin, (dx, dy), shape)
    x, y = origin[0] + dx, origin[1] + dy
    # Probe the physical edges, including the open high edge, only to propose a Newton step.
    # At a corner a probe at the nearest pixel center could repeat the rejected initial estimate.
    if not inside.all():
        if allow_edge_probe:
            _project(origin, (dx, dy), (x, y), shape)
        else:
            return active[inside], (x[inside], y[inside]), (dx[inside], dy[inside]), inside[inside]
    return active, (x, y), (dx, dy), inside


def _translated(grid: Grid, centers: Array) -> bool:
    # A rounded sum can hide a small change in slope at the first
    # segment. Only an exact translation preserves both outer bounds.
    translated, error = bilinear.two_sum(centers, grid[:1, :1].astype(np.float64))
    return not error.any() and bool((grid == translated).all())


@dataclass
class InverseMap:
    """Share lazy map geometry across the planes of one warp."""

    maps: Maps
    fallback: Callable[[Grid], tuple[Grid, Mask]] | None
    extent: tuple[float, float, float, float] | None = None
    _use_diagonals: bool = field(init=False, default=False)

    @cached_property
    def translation(self) -> Point | None:
        if self.fallback is None:
            map_x, map_y = self.maps
            height, width = map_x.shape
            x = np.arange(width, dtype=np.float64)[None, :]
            y = np.arange(height, dtype=np.float64)[:, None]
            if _translated(map_x, x) and _translated(map_y, y):
                return x, y
        return None

    @cached_property
    def differential(self) -> tuple[Grid, Grid, Grid, Grid, Mask]:
        jacobian, _, stable = pull_jacobian(*self.maps)
        return *jacobian, stable

    @cached_property
    def levels(self) -> list[_Bounds]:
        levels = _tile_bounds(*self.maps)
        # Perimeter extrapolation past a missing sample can hide a supported seam.
        if np.isfinite(self.maps[0]).all() and np.isfinite(self.maps[1]).all():
            x0, x1, y0, y1 = levels[-1]
            self.extent = x0.min(), x1.max(), y0.min(), y1.max()
        return levels

    @cached_property
    def diagonals(self) -> list[_Bounds]:
        return _tile_bounds(*self.maps, diagonal=True)

    def _candidates(self, target: Point, selected: Mask) -> Iterator[tuple[Indices, Indices, Indices]]:
        """Visit all overlapping tiles in bounded batches until a trial wins."""
        batch_size = 4096
        levels = self.levels
        shape = self.maps[0].shape
        rows = np.arange(target[0].size)
        pending = [(len(levels), rows, np.zeros_like(rows), np.zeros_like(rows))]
        while pending:
            depth, rows, top, left = pending.pop()
            active = ~selected[rows]
            if not active.any():
                continue
            rows = rows[active]
            height, width = levels[depth - 1][0].shape if depth else (shape[0] - 1, shape[1] - 1)
            top = 2 * top[active, None] + (0, 0, 1, 1)
            left = 2 * left[active, None] + (0, 1, 0, 1)
            parent, child = np.nonzero((top < height) & (left < width))
            rows, top, left = rows[parent], top[parent, child], left[parent, child]
            if not depth:
                # Expanding a batch of tiles can quadruple the work for the root solver.
                if not self._use_diagonals and rows.size > batch_size:
                    mask = _candidate_cells(self.maps, left, top, select(target, rows))
                    rows, top, left = rows[mask], top[mask], left[mask]
                if rows.size:
                    yield rows, top, left
                continue
            x0, x1, y0, y1 = levels[depth - 1]
            x, y = select(target, rows)
            keep = np.flatnonzero(
                (x0[top, left] <= x) & (x <= x1[top, left]) & (y0[top, left] <= y) & (y <= y1[top, left])
            )
            if not keep.size:
                continue
            # A target at a tile corner can touch four neighbors. Above that
            # average, cache tighter bounds. Rows stay grouped by target.
            if not self._use_diagonals and keep.size > 4:
                targets = 1 + np.count_nonzero(np.diff(rows[keep]))
                self._use_diagonals = bool(keep.size > 4 * targets)
            if self._use_diagonals:
                lo_sum, hi_sum, lo_diff, hi_diff = self.diagonals[depth - 1]
                tile = top[keep], left[keep]
                total = x[keep] + y[keep]
                diff = x[keep] - y[keep]
                keep = keep[
                    (lo_sum[tile] <= total)
                    & (total <= hi_sum[tile])
                    & (lo_diff[tile] <= diff)
                    & (diff <= hi_diff[tile])
                ]
            # Never truncate the search. Many bounds can overlap even for a unique inverse.
            for start in range(0, keep.size, batch_size):
                idx = keep[start : start + batch_size]
                pending.append((depth - 1, rows[idx], top[idx], left[idx]))

    def _select_trial(
        self,
        target: Point,
        origin: Point,
        trial: Point,
        search: Mask,
        rejected: Point | None,
        previous: Indices | None,
    ) -> tuple[Indices, Indices | None]:
        """Propose a coupled trial and remember its cell for the next ordinary evaluation."""
        indices = np.flatnonzero(search)
        if not indices.size:
            return indices, None
        subset = select(target, indices)
        selected = np.zeros_like(indices, dtype=bool)
        best = np.zeros_like(indices, dtype=np.int8)
        cells = np.full((2, search.size), -1, dtype=np.intp)
        for rows, top, left in self._candidates(subset, selected):
            points = indices[rows]
            starts = select(origin, points)
            skip = None if rejected is None else select(rejected, points)
            prior = None if previous is None else previous[:, points]
            dx, dy, score = _trial(self.maps, left, top, select(subset, rows), starts, skip, prior)
            # The same point can occur more than once in one tile batch.
            np.maximum.at(best, rows, score)
            keep = (score > 0) & (score == best[rows])
            chosen = points[keep]
            trial[0][chosen], trial[1][chosen] = dx[keep], dy[keep]
            cells[0, chosen], cells[1, chosen] = left[keep], top[keep]
            selected[rows[keep]] = score[keep] >= 3
        return indices[best > 0], cells if best.any() else None

    def _invert(self, origin: Point, target: Point, shift: Point, valid: Mask, absorbed: Point) -> Mask:
        """Update shifts in place. Only eligible unresolved rows may use the elastic inverse."""
        maps = self.maps
        allow_edge_probe = self.fallback is None
        height, width = maps[0].shape
        converged, active = np.zeros_like(valid), np.flatnonzero(valid)
        checked_extent = False
        trial_cells: Indices | None = None
        for remaining in reversed(range(12)):
            if not active.size:
                break
            ox, oy = select(origin, active)
            active, (x, y), (dx, dy), inside = _probe(
                (ox, oy), shift, active, maps[0].shape, allow_edge_probe=allow_edge_probe
            )
            tx, ty = select(target, active)
            query = Query((x, y), (dx, dy), (tx, ty))
            (rx, ry), step_data, scale, cells = _evaluate(maps, query)
            done, other, error = _convergence(maps, query, inside, (rx, ry), scale, cells, trial_cells)
            converged[active[done]] = True
            # Even an exact probe at the included low edge needs ordinary verification next time.
            retry = ~inside & (error == 0) & (x < width - 0.5) & (y < height - 0.5)
            # An exact hit on an excluded edge cannot advance the probe.
            # Reject it, but allow an independently verified interior solution.
            other |= ~inside & (error == 0) & ~retry
            step = np.isfinite(error) & (error > 0) & ~done
            # A last proposal cannot be verified, but its stability still gates the model fallback.
            if (allow_edge_probe and not remaining) or not (step | retry | other).any():
                break
            jacobian = _jacobian(step_data, step)
            del cells, step_data
            step_indices = active[step]
            proposal, stable = _solve_step(
                maps, query.take(step), jacobian, (rx[step], ry[step]), scale[step], select(absorbed, step_indices)
            )
            valid[step_indices] = stable
            del jacobian, step_indices
            # Two different shifts can round to the same absolute coordinate.
            # Compare proposals and projected probes in displacement space.
            failed = other if trial_cells is None else other | (trial_cells[0] >= 0)
            rejected = (np.where(failed, dx, np.nan), np.where(failed, dy, np.nan)) if failed.any() else None
            probe = None if inside.all() else (dx.copy(), dy.copy())
            dx[step], dy[step] = proposal
            moving = step & valid[active]
            if probe is not None:
                moving &= inside | ~_stalled((ox, oy), probe, (dx, dy), maps[0].shape)
            if allow_edge_probe:
                # At a stall or with one evaluation left, try a complete cell and verify it next.
                search = other | (step & (~moving | (remaining == 1)))
                found, trial_cells = self._select_trial((tx, ty), (ox, oy), (dx, dy), search, rejected, trial_cells)
                valid[active[found]] = True
                moving[found] = True
            keep = moving | retry
            # Check all fixed targets once, as soon as the tree provides a bound.
            if self.extent is not None and not checked_extent:
                x0, x1, y0, y1 = self.extent
                keep &= (x0 <= tx) & (tx <= x1) & (y0 <= ty) & (ty <= y1)
                checked_extent = True
            if trial_cells is not None:
                trial_cells = trial_cells[:, keep]
            active = active[keep]
            shift[0][active], shift[1][active] = dx[keep], dy[keep]

        return valid & converged & inside_map(origin, shift, maps[0].shape)

    def push(self, sampled: Grid, supported: Mask) -> Grid:
        """Solve P(o + shift) = P(o) + d directly in shifts to preserve tiny displacements."""
        shape = self.maps[0].shape
        if min(shape) < 2 or not supported.any():
            sampled.fill(np.nan)
            return sampled

        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            if self.translation is not None:
                # P(o + d) - P(o) = d, including the outer half-pixels.
                displacement = sampled[..., 0].astype(np.float64), sampled[..., 1].astype(np.float64)
                supported &= inside_map(self.translation, displacement, shape)
            else:
                self._push_blocks(sampled, supported)
        sampled[~supported] = np.nan
        return sampled

    def _push_blocks(self, sampled: Grid, supported: Mask) -> None:
        # Filtering changes which roots compete in the same batch. Share the
        # bounds, but let each plane activate them as it would in isolation.
        self._use_diagonals = False
        map_x, map_y = self.maps
        xx, xy, yx, yy, stable = self.differential
        supported &= stable
        # Bound the per-point arrays and share the lazily built tile bounds across blocks.
        row_indices, col_indices = np.nonzero(supported)
        block_size = 16384
        for start in range(0, row_indices.size, block_size):
            rows = row_indices[start : start + block_size]
            cols = col_indices[start : start + block_size]
            dx, dy = sampled[rows, cols, 0].astype(np.float64), sampled[rows, cols, 1].astype(np.float64)
            jacobian = (
                xx[rows, cols].astype(np.float64),
                xy[rows, cols].astype(np.float64),
                yx[rows, cols].astype(np.float64),
                yy[rows, cols].astype(np.float64),
            )
            # Positive diagonals and a stable, positive determinant preserve both +0 signs.
            if not (dx.view(np.uint64).any() or dy.view(np.uint64).any()):
                a, b, c, d = jacobian
                if (a > 0).all() and (d > 0).all() and (a * d - b * c > MIN_DET).all():
                    continue

            origin = (cols.astype(np.float64), rows.astype(np.float64))
            px, py = map_x[rows, cols], map_y[rows, cols]
            target = (px + dx, py + dy)
            shift, valid = bilinear.initial_shift(jacobian, (dx, dy))
            del jacobian
            valid &= np.isfinite(target[0]) & np.isfinite(target[1])
            absorbed = np.where(target[0] == px, dx, 0.0), np.where(target[1] == py, dy, 0.0)
            resolved = self._invert(origin, target, shift, valid, absorbed)
            if self.fallback is not None:
                fallback = np.flatnonzero(valid & ~resolved)
                if fallback.size:
                    endpoints = np.column_stack((target[0][fallback], target[1][fallback])).astype(np.float32)
                    finite = np.isfinite(endpoints).all(axis=-1)
                    fallback = fallback[finite]
                    mapped, success = self.fallback(endpoints[finite])
                    shift[0][fallback] = mapped[:, 0] - origin[0][fallback]
                    shift[1][fallback] = mapped[:, 1] - origin[1][fallback]
                    resolved[fallback] = success
            supported[rows, cols] = resolved
            sampled[rows, cols, 0], sampled[rows, cols, 1] = shift
