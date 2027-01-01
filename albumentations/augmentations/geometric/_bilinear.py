"""Bilinear cell geometry for inverting 2D pull maps.

Ordinary evaluation uses float64. At a seam, fold or near-cancellation, keep
rounding errors until the sign of the relevant determinant is known. Each
array holds a batch of independent queries. Corners wind TL, TR, BR, BL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MIN_DET = np.float32(1e-8)
TOLERANCE = np.float32(1e-3)

Array = NDArray[np.float64]
Grid = NDArray[np.float32]
Mask = NDArray[np.bool_]
Indices = NDArray[np.intp]
Shape = tuple[int, int]
Point = tuple[Array, Array]
Maps = tuple[Grid, Grid]
Location = tuple[Indices, Indices]
Jacobian = tuple[Array, Array, Array, Array]
_Pair = tuple[Array, Array]
_Expansion = list[Array]


def select(point: Point, indices: Mask | Indices) -> Point:
    return point[0][indices], point[1][indices]


def inside_map(origin: Point, shift: Point | Maps, shape: Shape) -> Mask:
    # Check both representations before storage. Adding the origin can round up onto an open edge.
    x, y = origin
    dx, dy = shift
    height, width = shape
    return (
        (dx >= -0.5 - x)
        & (dx < width - 0.5 - x)
        & (dy >= -0.5 - y)
        & (dy < height - 0.5 - y)
        & (x + dx >= -0.5)
        & (x + dx < width - 0.5)
        & (y + dy >= -0.5)
        & (y + dy < height - 0.5)
    )


def _cell_index(point: Array, shift: Array, size: int) -> Indices:
    """Choose the cell before rounding the displacement onto an integer seam."""
    index = np.floor(point)
    below = (point == index) & (shift < np.rint(shift))
    return np.clip(index.astype(np.intp) - below, 0, size - 2)


def _local_axis(point: Array, shift: Array, index: Indices) -> tuple[Array, Mask]:
    """Measure from the integral start when it is a sample of this cell."""
    offset = np.rint(point - shift) - index
    # Subtract the sample index before adding the shift. If the start is
    # the second sample, reverse the samples to avoid forming 1 + tiny.
    reverse = offset == 1
    return np.where(reverse, -shift, offset + shift), reverse


def two_sum(x: Array, y: Array) -> _Pair:
    """Return a binary64 sum and its exact rounding error (Knuth's TwoSum)."""
    total = x + y
    increment = total - x
    return total, (x - (total - increment)) + (y - increment)


def _subtract(x: _Pair, y: _Pair) -> _Pair:
    high, error = two_sum(x[0], -y[0])
    return two_sum(high, error + (x[1] - y[1]))


def _two_product(x: Array, y: Array) -> _Pair:
    def split(value: Array) -> _Pair:
        # Dekker splitting for the 53-bit significand of binary64.
        scaled = (2**27 + 1) * value
        high = scaled - (scaled - value)
        return high, value - high

    product = x * y
    xh, xl = split(x)
    yh, yl = split(y)
    error = ((xh * yh - product + xh * yl) + xl * yh) + xl * yl
    return product, error


def _multiply(x: _Pair, y: _Pair) -> _Pair:
    product, error = _two_product(x[0], y[0])
    return two_sum(product, error + (x[0] * y[1] + x[1] * y[0]))


def _expand(terms: _Expansion) -> _Expansion:
    """Accumulate a short floating-point expansion without rounding away cancellation.

    A two-part running total can lose the whole answer when larger terms cancel.
    Grow the expansion from least to most significant, keeping each addition's
    rounding error. The loops are over a fixed number of terms, never pixels.
    """
    parts: _Expansion = []
    for term in terms:
        total = term
        remainder = []
        for part in parts:
            total, error = two_sum(total, part)
            if error.any():
                remainder.append(error)
        parts = [*remainder, total]
    return parts


def _total(terms: _Expansion) -> _Pair:
    """Round the expansion only after combining all terms of a determinant."""
    parts = _expand(terms)

    # Leading parts can be zero in individual rows of a mixed batch.
    # Start at the large end and collect only rounding errors in the tail.
    high = parts[-1]
    low = np.zeros_like(high)
    for part in reversed(parts[:-1]):
        high, error = two_sum(high, part)
        low += error
    return two_sum(high, low)


@dataclass(slots=True)
class Query:
    """An endpoint, its displacement before adding the origin, and the corresponding source target."""

    point: Point
    shift: Point
    target: Point

    def take(self, indices: Mask | Indices) -> Query:
        return Query(select(self.point, indices), select(self.shift, indices), select(self.target, indices))

    def cell(self, shape: Shape) -> Location:
        x, y = self.point
        return _cell_index(x, self.shift[0], shape[1]), _cell_index(y, self.shift[1], shape[0])

    def local(self, left: Indices, top: Indices) -> tuple[Array, Array, Mask, Mask]:
        u, flip_x = _local_axis(self.point[0], self.shift[0], left)
        v, flip_y = _local_axis(self.point[1], self.shift[1], top)
        return u, v, flip_x, flip_y

    def residual(self, maps: Maps, left: Indices, top: Indices) -> Point:
        u, v, flip_x, flip_y = self.local(left, top)
        x, y = _residual(_samples(maps, left, top, flip_x, flip_y), u, v, self.target)
        return -np.sum(x, axis=0), -np.sum(y, axis=0)


def _samples(maps: Maps, left: Indices, top: Indices, flip_x: Mask, flip_y: Mask) -> Point:
    """Gather owned samples in local row order, before suppressing missing zero-weight terms."""
    rows = np.stack((top + flip_y, top + flip_y, top + ~flip_y, top + ~flip_y))
    cols = np.stack((left + flip_x, left + ~flip_x, left + flip_x, left + ~flip_x))
    return maps[0][rows, cols].astype(np.float64), maps[1][rows, cols].astype(np.float64)


def _residual(samples: Point, u: Array, v: Array, target: Point) -> tuple[_Expansion, _Expansion]:
    """Accumulate P - target from owned samples, zeroing missing corners only after support checks."""
    uv = _two_product(u, v)

    def residual(values: Array, goal: Array) -> _Expansion:
        values[~np.isfinite(values)] = 0
        a, b, c, d = values
        terms = [np.broadcast_to(a, u.shape), np.broadcast_to(-goal, u.shape)]
        for weight, value in ((u, b), (u, -a), (v, c), (v, -a)):
            terms.extend(_two_product(weight, value))
        for weight in uv:
            for value in (a, -b, -c, d):
                terms.extend(_two_product(weight, value))
        return _expand(terms)

    return residual(samples[0], target[0]), residual(samples[1], target[1])


def _crosses(x: _Expansion, y: _Expansion, start: list[int], end: list[int]) -> _Expansion:
    """Cross pairs of residual vectors before rounding their components."""
    products: _Expansion = []
    for px in x:
        for py in y:
            products.extend(_two_product(px[start], py[end]))
            products.extend(_two_product(-px[end], py[start]))
    return _expand(products)


def _step_terms(maps: Maps, query: Query, absorbed: Point) -> _Expansion:
    """Form the Jacobian determinant and both Cramer numerators before rounding."""
    left, top = query.cell(maps[0].shape)
    u, v, flip_x, flip_y = query.local(left, top)
    samples = _samples(maps, left, top, flip_x, flip_y)
    # Differentiate the bilinear polynomial in both directions. Keep the
    # four original samples separate until the mixed terms have cancelled.
    # Subtracting rounded interpolants can turn a zero slope into a stable step.
    sx, sy = np.where(flip_x, -1.0, 1.0), np.where(flip_y, -1.0, 1.0)
    weights = np.stack((sx * v, sy * u))
    zero = np.zeros_like(u)

    # A large error in one component can mask cancellation in the other.
    # Keep target - P expanded through both products in each numerator.
    ex, ey = _residual(samples, u, v, query.target)
    # When p + d rounded back to p, keep a component already matching
    # the original shift while the orthogonal component needs a step.
    for parts, lost in zip((ex, ey), absorbed, strict=True):
        keep = (lost != 0) & (np.sum(parts, axis=0) == lost)
        for part in parts:
            part[keep] = 0

    # Both ordinary partials are finite. Only zero-weight corners could have been missing.
    def columns(values: Array, error: _Expansion) -> _Expansion:
        a, b, c, d = values
        terms = [np.stack((sx * b, sy * c, zero)), np.stack((-sx * a, -sy * a, zero))]
        terms.extend(np.stack((zero, zero, -part)) for part in error)
        for corner in (a, -b, -c, d):
            terms.extend(np.vstack((part, zero)) for part in _two_product(weights, corner))
        return _expand(terms)

    x, y = columns(samples[0], ex), columns(samples[1], ey)
    return _crosses(x, y, [0, 2, 0], [1, 1, 2])


def _divide(numerators: _Expansion, determinants: _Expansion, denominator: _Pair, stable: Mask) -> Array:
    """Divide both components, retaining low terms that can change the supplying cell."""
    numerator = _total(numerators)
    det = denominator[0]
    value = np.divide(numerator[0], det, out=np.zeros_like(numerator[0]), where=stable)
    residual, _ = _subtract(numerator, _multiply((value, np.zeros_like(value)), denominator))
    correction = np.divide(residual, det, out=np.zeros_like(value), where=stable)
    proposal, tail = two_sum(value, correction)

    # A correction can round onto the midpoint between a seam and its
    # neighbor. Resolve close ties against the original products. The
    # guard only selects arithmetic, it never moves a point to the seam.
    near = proposal + tail * (1 + 2**-32) != proposal
    if near.any():
        axis, index = np.nonzero(near)
        q = proposal[near]
        adjacent = np.nextafter(q, np.copysign(np.inf, tail[near]))
        half = (adjacent - q) * 0.5
        terms = [part[axis, index] for part in numerators]
        for part in determinants:
            terms.extend(_two_product(-q, part[index]))
            terms.extend(_two_product(-half, part[index]))
        difference, _ = _total(terms)
        # On an exact tie binary64 addition chooses the even neighbor.
        direction = np.sign(difference) * np.sign(det[index]) * np.sign(half)
        proposal[near] = np.where(direction == 0, q + half, np.where(direction > 0, adjacent, q))
    return proposal


def initial_shift(jacobian: Jacobian, displacement: Point) -> tuple[Point, Mask]:
    """Solve the start system from promoted float32 entries, before any cell is available."""
    xx, xy, yx, yy = jacobian
    rx, ry = displacement
    # Each product is exact in binary64. Keep the subtraction errors:
    # dividing two independently rounded differences can cross a seam.
    det, tail = two_sum(xx * yy, -xy * yx)
    nx, ex = two_sum(yy * rx, -xy * ry)
    ny, ey = two_sum(xx * ry, -yx * rx)
    stable = np.isfinite(det) & (np.abs(det) > MIN_DET)
    dx = np.divide(nx, det, out=np.zeros_like(rx), where=stable)
    dy = np.divide(ny, det, out=np.zeros_like(ry), where=stable)
    refine = stable & ((tail != 0) | (ex != 0) | (ey != 0))
    if refine.any():
        denominator = det[refine], tail[refine]
        numerators = [np.stack((ex[refine], ey[refine])), np.stack((nx[refine], ny[refine]))]
        dx[refine], dy[refine] = _divide(numerators, list(denominator), denominator, stable[refine])
    return (dx, dy), stable & np.isfinite(dx) & np.isfinite(dy)


def refine_step(maps: Maps, query: Query, absorbed: Point) -> tuple[Point, Mask]:
    """Add the correction in determinant units before rounding the proposed shift."""
    terms = _step_terms(maps, query, absorbed)
    determinants = [part[0] for part in terms]
    det, tail = _total(determinants)
    stable = (np.abs(det) > MIN_DET) | ((np.abs(det) == MIN_DET) & (np.sign(det) * tail > 0))
    # Even rounding the exact correction first can move the shifted
    # endpoint across a seam. Divide (shift * det + numerator) by det.
    offsets = np.stack(query.shift)
    products = [part[1:] for part in terms]
    for part in terms:
        products.extend(_two_product(offsets, part[0]))
    proposal = _divide(products, determinants, (det, tail), stable)
    return (proposal[0], proposal[1]), stable


def _cell(maps: Maps, left: Indices, top: Indices, target: Point) -> tuple[_Expansion, _Expansion, Array, Array, Mask]:
    """Return exact residuals in winding order at all four extended corners."""
    height, width = maps[0].shape
    rows = np.stack((top, top, top + 1, top + 1))
    cols = np.stack((left, left + 1, left, left + 1))
    low = -0.5 * np.stack((left == 0, top == 0))
    high = 1 + 0.5 * np.stack((left == width - 2, top == height - 2))
    u = np.stack((low[0], high[0], high[0], low[0]))
    v = np.stack((low[1], low[1], high[1], high[1]))
    # Half-pixel extensions give weights in quarters. Each product with
    # a float32 sample is exact in binary64. Only the sum needs expansion.
    weights = ((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v)
    x, y = maps[0][rows, cols], maps[1][rows, cols]
    complete = np.asarray((np.isfinite(x) & np.isfinite(y)).all(axis=0), dtype=np.bool_)

    def corners(samples: Grid, goal: Array) -> _Expansion:
        samples[:, ~complete] = 0
        terms = [weight * sample for weight, sample in zip(weights, samples, strict=True)]
        return _expand([*terms, np.broadcast_to(-goal, u.shape)])

    return corners(x, target[0]), corners(y, target[1]), low, high, complete


def turns_at_corners(maps: Maps, left: Indices, top: Indices) -> Array:
    """Take the signed area of each successive triangle before rounding the edges."""
    zero = np.zeros_like(left, dtype=np.float64)
    x, y, _, _, _ = _cell(maps, left, top, (zero, zero))
    # cross(B-A, C-B) = cross(A,B) + cross(B,C) + cross(C,A).
    crosses = _crosses(x, y, [0, 1, 2, 3, 2, 3, 0, 1], [1, 2, 3, 0, 0, 1, 2, 3])
    return _total([c[idx] for c in crosses for idx in ([0, 1, 2, 3], [1, 2, 3, 0], [4, 5, 6, 7])])[0]


def side_products(maps: Maps, left: Indices, top: Indices, target: Point) -> Array:
    """Evaluate cross(A - target, B - target) for each directed side."""
    x, y, _, _, _ = _cell(maps, left, top, target)
    return _total(_crosses(x, y, [0, 1, 2, 3], [1, 2, 3, 0]))[0]


def _eliminate(x: _Expansion, y: _Expansion) -> tuple[_Expansion, _Expansion, _Expansion]:
    """Eliminate each coordinate and keep every product through the shared discriminant."""
    start, end = [0, 1, 1, 2, 0, 1], [3, 2, 0, 3, 2, 3]
    crosses = _crosses(x, y, start, end)
    mixed = _expand([np.stack((c[4], -c[4])) for c in crosses] + [np.stack((c[5], c[5])) for c in crosses])
    # The two quadratics share the discriminant, the squared Jacobian at a root.
    terms: _Expansion = []
    for a in mixed:
        for b in mixed:
            terms.extend(_two_product(a[0], b[0]))
    for a in crosses:
        for b in crosses:
            terms.extend(_two_product(-4 * a[0], b[1]))
    return crosses, mixed, _expand(terms)


def _crossing(first: Array, middle: Array, last: Array, closed: Mask, sign: int | Array) -> Mask:
    """Pair the two roots by orientation, excluding open high ends."""
    # In r=t/(1-t), the polynomial is first + middle*r + last*r².
    # With real roots, a minus before a plus gives an increasing crossing,
    # including a repeated root. Both derivatives have the same sign.
    a, b, c = sign * first, sign * middle, sign * last
    interior = ((a < 0) & ((b > 0) | (c > 0))) | ((b < 0) & (c > 0))
    return (interior | ((a == 0) & (b >= 0)) | (closed & (c == 0) & (b <= 0))).all(axis=0)


def _winding(x: _Expansion, y: _Expansion, area: Array, curvature: Array) -> Array:
    """Return the permitted root orientation, or zero if a fold separates the query and root."""
    # For the two elimination quadratics f and g on the unit square,
    # 2*det(u,v) = f'(u) + g'(v). At the inverse both derivatives equal
    # its determinant. The determinant is affine, so only the four corners
    # of the rectangle joining the query and root need the same strict sign.
    # Each pair of indices gives the vertical and horizontal segment
    # endpoints. Differentiate cross(start, end) by moving one endpoint
    # at a time from its low to its high corner.
    start, end = [4, 6], [5, 7]
    start_low, start_high = [0, 1], [1, 2]
    end_low, end_high = [3, 0], [2, 3]
    values = _crosses(
        x,
        y,
        start + start_high + start_low + start + start,
        end + end + end + end_high + end_low,
    )
    derivatives = _expand([sign * part[i : i + 2] for part in values for i, sign in ((2, 1), (4, -1), (6, 1), (8, -1))])
    total, tail = _total([term for part in derivatives for term in part])
    magnitude = np.abs(total)
    limit = 2 * MIN_DET * area
    winding = np.sign(total)
    stable = (magnitude > limit) | ((magnitude == limit) & (winding * tail > 0))

    # At a mixed corner, twice the determinant is one query derivative
    # plus the signed square root of the shared discriminant. If the signs
    # oppose, the root must dominate strictly. For f with leading term a,
    # discriminant - f'(u)**2 = -4*a*f(u). No rounded root is needed.
    slope = np.sum(derivatives, axis=0)
    residual = np.sum(values, axis=0)[:2]
    regular = (winding * slope >= 0) | (np.sign(curvature) * np.sign(residual) < 0)
    return np.where(stable & regular.all(axis=0), winding, 0.0)


def _has_root(
    x: _Expansion,
    y: _Expansion,
    closed: Mask,
    *,
    regular_area: Array | None = None,
    repeated_only: Mask | None = None,
) -> Mask:
    """Prove a zero in the specified rectangle without requiring an exactly representable inverse."""
    crosses, mixed, squared = _eliminate(x, y)
    discriminant = np.sum(squared, axis=0)
    sides = np.sum(crosses, axis=0)
    first, last = sides[[0, 2]], sides[[1, 3]]
    middle = np.sum(mixed, axis=0)
    increasing = _crossing(first, middle, last, closed, 1)
    decreasing = _crossing(first, middle, last, closed, -1)

    if regular_area is not None:
        # Leading coefficients in the original normalized coordinates.
        terms = [c[indices] for c in crosses for indices in ([0, 2], [1, 3])]
        curvature = _total([*terms, *(-part for part in mixed)])[0]
        winding = _winding(x, y, regular_area, curvature)
        return (discriminant > 0) & (((winding > 0) & increasing) | ((winding < 0) & decreasing))

    inside = (discriminant >= 0) & (increasing | decreasing)
    # A repeated inverse has no regular rectangle. Prove it in the
    # storage interval without also admitting a regular root across a fold.
    if repeated_only is not None:
        inside &= ~repeated_only | (discriminant == 0)
    # If every cross vanishes, the entire patch lies on a line through the
    # target. A scalar bilinear function takes its extrema at the corners.
    collinear = (sides == 0).all(axis=0)
    if collinear.any():
        rx, ry = np.sum(x, axis=0), np.sum(y, axis=0)
        zero = (rx == 0) & (ry == 0)
        zero[[1, 2]] &= closed[0]
        zero[[2, 3]] &= closed[1]
        segment = zero.any(axis=0)
        for values in (rx, ry):
            segment |= (values < 0).any(axis=0) & (values > 0).any(axis=0)
        inside[collinear] = segment[collinear]
    return inside


def _axis(index: Indices, size: int, point: Array, shift: Array) -> tuple[Array, Mask, Mask]:
    """Bound a candidate by the midpoints between adjacent stored shifts, clipped to its cell."""
    low, high = -0.5 * (index == 0), 1 + 0.5 * (index == size - 2)
    # Use the displacement's precision, not the spacing of a large absolute
    # coordinate. Recover the integral start without changing the actual shift.
    offset = np.rint(point - shift) - index
    stored = shift.astype(np.float32)
    with np.errstate(under="ignore"):
        prev = np.nextafter(stored, np.float32(-np.inf)).astype(np.float64)
        following = np.nextafter(stored, np.float32(np.inf)).astype(np.float64)
    # Near the second sample, measure from that sample and reverse the
    # polynomial. Adding a tiny shift to one would collapse both bounds
    # onto the seam. Keep the vertices in their original physical order.
    reverse = offset == 1
    direction = np.where(reverse, -1.0, 1.0)
    base = offset - reverse
    local_low = np.clip(base + (prev + stored) * 0.5, low - reverse, high - reverse)
    local_high = np.clip(base + (following + stored) * 0.5, low - reverse, high - reverse)
    axis = np.stack((low - reverse, high - reverse, local_low, local_high, base + shift))
    closed = (high == 1) | (local_high < high - reverse)
    return direction * axis, closed, reverse


def verify_root(
    maps: Maps,
    left: Indices,
    top: Indices,
    query: Query,
    *,
    repeated_only: Mask | None = None,
    regular: Mask | None = None,
) -> tuple[Mask, Mask, Array]:
    """Check the stored shift. Only the membership test also needs nearby regular roots and retries."""
    point, shift = query.point, query.shift
    height, width = maps[0].shape
    xs, closed_x, flip_x = _axis(left, width, point[0], shift[0])
    ys, closed_y, flip_y = _axis(top, height, point[1], shift[1])
    samples = _samples(maps, left, top, flip_x, flip_y)
    # An absolute query can round onto this cell's edge while the
    # displacement already enters its neighbor. An extrapolated zero
    # there does not prove membership in the supplying cell.
    outside = np.zeros_like(left, dtype=np.bool_)
    for axis, outer in ((xs, left == width - 2), (ys, top == height - 2)):
        low, high, position = axis[0], axis[1], axis[4]
        outside |= (position < np.minimum(low, high)) | (position > np.maximum(low, high))
        outside |= outer & (position == high)
    # The ordinary value is finite. At an incomplete seam, restrict the
    # proof to the supported segment or vertex, ignoring zero-weight samples.
    incomplete = ~(np.isfinite(samples[0]) & np.isfinite(samples[1])).all(axis=0)
    if incomplete.any():
        for axis in (xs, ys):
            fixed = incomplete & (axis[4] == np.floor(axis[4]))
            axis[:4, fixed] = axis[4, fixed]

    # Full cell, local rectangle (both in winding order), then the actual
    # query. Retain all products of a + u(b-a) + v(c-a) + uv(a-b-c+d).
    u = xs[[0, 1, 1, 0, 2, 3, 3, 2, 4]]
    v = ys[[0, 0, 1, 1, 2, 2, 3, 3, 4]]
    x, y = _residual(samples, u, v, query.target)
    error = np.hypot(np.sum(x, axis=0)[8], np.sum(y, axis=0)[8])
    error[outside] = np.inf
    accepted = error == 0
    other = np.zeros_like(accepted)
    check = ~accepted & (error <= TOLERANCE)
    if check.any():
        accepted[check] = _has_root(
            [part[4:8, check] for part in x],
            [part[4:8, check] for part in y],
            np.stack((closed_x[check], closed_y[check])),
            repeated_only=None if repeated_only is None else repeated_only[check],
        )

    if regular is None:
        return accepted, other, error

    # On a folded cell the rectangle from the query to a regular root
    # must not cross the fold. Reuse the same local coordinates and bounds.
    closed = np.stack((left != width - 2, top != height - 2))
    local = regular & ~accepted
    if local.any():
        u = xs[:, local][[0, 1, 1, 0, 4, 4, 1, 0]]
        v = ys[:, local][[0, 0, 1, 1, 0, 1, 4, 4]]
        area = np.abs((u[1] - u[0]) * (v[2] - v[0]))
        parts = _residual((samples[0][:, local], samples[1][:, local]), u, v, select(query.target, local))
        accepted[local] = _has_root(*parts, closed[:, local], regular_area=area)
    # A supported seam may contain a solution outside the stored interval.
    retry = ~accepted
    if retry.any():
        other[retry] = _has_root([p[:4, retry] for p in x], [p[:4, retry] for p in y], closed[:, retry])
    return accepted, other, error


def _segments(maps: Maps, query: Query) -> Mask:
    """Check both incident intervals, including their extension to the outer half pixel."""
    point, shift = query.point, query.shift
    accepted = np.zeros_like(point[0], dtype=bool)
    for axis, size in enumerate(maps[0].shape[::-1]):
        on_line = shift[1 - axis] == np.rint(shift[1 - axis])
        if not on_line.any():
            continue
        along, delta = point[axis][on_line], shift[axis][on_line]
        idx = _cell_index(along, delta, size)
        vertex = np.flatnonzero((delta == np.rint(delta)) & (along > 0) & (along < size - 1))
        indices = np.flatnonzero(on_line)
        indices = np.concatenate((indices, indices[vertex]))
        idx = np.concatenate((idx, idx[vertex] - 1))
        fixed = point[1 - axis][indices].astype(np.intp)
        coords, closed, reverse = _axis(idx, size, point[axis][indices], shift[axis][indices])
        rows = np.broadcast_to(fixed, (4, fixed.size))
        lo, hi = idx + reverse, idx + ~reverse
        cols = np.stack((lo, hi, lo, hi))
        grids = maps if axis == 0 else (maps[0].T, maps[1].T)
        cx, cy = grids[0][rows, cols], grids[1][rows, cols]
        supported = (np.isfinite(cx) & np.isfinite(cy)).all(axis=0)
        if supported.any():
            u = coords[[2, 3, 3, 2]][:, supported]
            goal = select(query.target, indices[supported])
            samples = cx[:, supported].astype(np.float64), cy[:, supported].astype(np.float64)
            parts = _residual(samples, u, np.zeros_like(u), goal)
            solved = _has_root(*parts, np.stack((closed[supported], np.ones(u.shape[1], dtype=bool))))
            accepted[indices[supported][solved]] = True
    return accepted


def incident_roots(maps: Maps, left: Indices, top: Indices, query: Query) -> Mask:
    """Check a represented shift on the other side of a sample line or vertex."""
    accepted = _segments(maps, query)
    point, shift = query.point, query.shift
    height, width = maps[0].shape
    x, y = point
    # The selected cell can be on either side, including after a joint trial.
    # At a vertex both faces and the diagonal can contain the repeated root.
    across_x = (shift[0] == np.rint(shift[0])) & (x > 0) & (x < width - 1)
    across_y = (shift[1] == np.rint(shift[1])) & (y > 0) & (y < height - 1)
    side, idx = np.nonzero(np.stack((across_x, across_y, across_x & across_y)) & ~accepted)
    if idx.size:
        col = np.where(side == 1, left[idx], 2 * x[idx].astype(np.intp) - left[idx] - 1)
        row = np.where(side == 0, top[idx], 2 * y[idx].astype(np.intp) - top[idx] - 1)
        # Regular roots in a neighbor must still be proposed and
        # independently verified. A repeated root cannot supply a step.
        solved, _, _ = verify_root(maps, col, row, query.take(idx), repeated_only=np.ones(idx.size, dtype=bool))
        accepted[idx[solved]] = True
    return accepted


_Quadratic = tuple[_Pair, _Pair, _Pair]


def _coefficients(crosses: _Expansion, mixed: _Expansion, low: Array, high: Array) -> _Quadratic:
    """Express both polynomials in displacements before rounding any coefficient."""
    # For shift s the homogeneous weights are high-s and s-low. Expanding
    # about the origin preserves a small root even at an extended sample
    # where neither weight is zero. Keep the cross terms through cancellation.
    quadratic: _Expansion = []
    linear: _Expansion = []
    constant: _Expansion = []
    for parts, a, b in (
        ([part[[0, 2]] for part in crosses], high, high),
        ([-part for part in mixed], high, low),
        ([part[[1, 3]] for part in crosses], low, low),
    ):
        quadratic.extend(parts)
        product = _two_product(a, b)
        for value in parts:
            linear.extend(_two_product(-(a + b), value))
            for weight in product:
                constant.extend(_two_product(weight, value))
    return _total(quadratic), _total(linear), _total(constant)


def _root(coefficients: _Quadratic, signed_slope: _Pair) -> Array:
    """Solve a*s² + b*s + c = 0 for the shift with the requested derivative sign."""
    a, b, c = coefficients
    # Use the larger of signed_slope ± b, including when a vanishes.
    conjugate = b[0] * signed_slope[0] >= 0
    sign = np.where(conjugate, -1.0, 1.0)
    q = _subtract(signed_slope, (sign * b[0], sign * b[1]))
    numerator = np.where(conjugate, -2 * c[0], q[0]), np.where(conjugate, -2 * c[1], q[1])
    denominator = np.where(conjugate, q[0], 2 * a[0]), np.where(conjugate, q[1], 2 * a[1])
    root = numerator[0] / denominator[0]
    error, _ = _subtract(numerator, _multiply((root, np.zeros_like(root)), denominator))
    return root + error / denominator[0]


def _slope(discriminant: _Pair, center: Array, span: Array) -> _Pair:
    """Scale the normalized determinant to the derivative in each shift coordinate."""
    high = discriminant[0]
    magnitude = np.sqrt(high, out=np.full_like(high, np.nan), where=high > 0)
    det = np.copysign(magnitude, center)
    remainder, _ = _subtract(discriminant, _two_product(det, det))
    correction = remainder / (2 * det)
    return _multiply((det, correction), (span, np.zeros_like(span)))


_Root = tuple[Array, Array, Mask]


def roots(maps: Maps, left: Indices, top: Indices, target: Point, origin: Point) -> tuple[_Root, _Root]:
    """Return paired shifts for both orientations, preferring the one at the sample center."""
    x, y, low, high, complete = _cell(maps, left, top, target)
    span = high - low
    crosses, mixed, squared = _eliminate(x, y)
    # Subtract the exact squared limit before reducing to two parts.
    # At area 9/4 the rounded limit alone can erase a strict inequality.
    limit = MIN_DET * span[0] * span[1]
    margin, _ = _total([*squared, *_two_product(-limit, limit)])
    # A supported edge may ignore a missing zero-weight corner during
    # verification. Only a complete cell can supply a new joint trial.
    stable = complete & (margin > 0)
    sides = np.sum(crosses, axis=0)
    first, last = sides[[0, 2]], sides[[1, 3]]
    middle = np.sum(mixed, axis=0)
    offset = np.stack((left, top)) - np.stack(origin)
    coefficients = _coefficients(crosses, mixed, low + offset, high + offset)

    # Prefer the orientation at the center of the four original samples.
    position = (0.5 - low) / span
    center = np.sum(last - first + (2 * position - 1) * (first + last - middle), axis=0)
    slope = _slope(_total(squared), center, span)

    def trial(sign: int) -> _Root:
        inside = _crossing(first, middle, last, high == 1, sign * np.sign(slope[0]))
        dx, dy = _root(coefficients, (sign * slope[0], sign * slope[1]))
        keep = stable & inside & inside_map(origin, (dx, dy), maps[0].shape)
        return dx, dy, keep

    return trial(1), trial(-1)
