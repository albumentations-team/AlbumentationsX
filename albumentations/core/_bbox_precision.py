"""Exact rounding bounds and conservative screening for horizontal box minima."""

import math
import struct

import numpy as np

# Only rows at a minimum need rounding cells. Work on the float32 lattice in
# units of 2**-151, so even half of a subnormal cell midpoint is integral.
# A signed magnitude key orders both signs and identifies the two zeros.
_HBB_UNIT = 1 << 151
_HBB_LAST = 0x7F7FFFFF
_HBB_ONE = 0x3F800000
# Relative and absolute screening margins. Rows inside the margin
# still use exact bounds for the minimum decision.
_HBB_FLOAT32_MARGIN = (2**-20, 2**-142)
_HBB_FLOAT64_MARGIN = (2**-49, 2**-1071)
_HBB_SIDE_FACTOR = 1 + 2**-49
_HBB_AREA_FACTOR = 1 + 2**-48
_HbbSpan = tuple[int, bool]  # supremum and whether it belongs to the cell
_HbbLimits = tuple[_HbbSpan, _HbbSpan, _HbbSpan]
_HbbRange = tuple[int, int]  # inclusive


def _hbb_value(key: int) -> int:
    """Decode a float32 key, extending the last spacing by one at overflow."""
    mag = abs(key)
    exponent = mag >> 23
    units = ((0x800000 | (mag & 0x7FFFFF)) << (exponent + 1)) if exponent else mag << 2
    return -units if key < 0 else units


def _hbb_floor(units: int) -> int:
    """Last key at or below an exact endpoint. An out-of-range key signals overflow."""
    mag = abs(units)
    shift = max(2, mag.bit_length() - 24)
    mantissa = mag >> shift
    key = mantissa + ((shift - 2) << 23)
    return -key - int((mantissa << shift) != mag) if units < 0 else key


def _hbb_midpoint(key: int, direction: int) -> int:
    mag = abs(key)
    exponent = mag >> 23
    if not exponent:
        return (key << 2) + (direction << 1)
    mantissa = 0x800000 | (mag & 0x7FFFFF)
    step = 1 << exponent
    if mantissa == 0x800000 and exponent > 1 and (key < 0) != (direction < 0):
        step >>= 1
    center = mantissa << (exponent + 1)
    return (-center if key < 0 else center) + (step if direction > 0 else -step)


def _hbb_last_pixel(key: int, size: int) -> int:
    """Invert float32(float64(pixel) / size) at an upper rounding boundary.

    The float32 midpoint is exact and even in binary64. For an even key the
    division can round up to half a double step beyond the midpoint. For an
    odd key it must stop strictly before the tie on the other side. Inverting
    both roundings gives the extremal pixel directly, even across a gap.
    """
    midpoint = _hbb_midpoint(key, 1)
    # Up to 25 significant bits for a midpoint and 27 for the
    # dimension leave space for half a binary64 rounding step.
    if size < 1 << 27:
        return min(_HBB_LAST, _hbb_floor(midpoint * size - (key & 1)))
    closed = key % 2 == 0
    direction = 1 if closed else -1
    # In 2**-205 units the half-step equals 2**bit_length, halved on
    # the denser side of a power of two. No midpoint here is zero.
    mag = abs(midpoint)
    half_step = 1 << mag.bit_length()
    if midpoint * direction < 0 and mag & (mag - 1) == 0:
        half_step //= 2
    # Match the binary64 divisor used by normalize_bboxes. Keep this
    # rounding local so clipping still uses the exact integer frame.
    divisor = int(float(size))
    limit = ((midpoint << 54) + direction * half_step) * divisor - int(not closed)
    return min(_HBB_LAST, _hbb_floor(limit >> 54))


def _hbb_pixels(key: int, size: int) -> _HbbRange:
    """Inverse of one normalized coordinate, or a reversed interval for a gap."""
    # A power-of-two dimension just shifts a normal exponent. At the
    # smallest normal or a subnormal the spacing needs the full inverse.
    if size & (size - 1) == 0:
        if abs(key) > 0x800000:
            shift = (size.bit_length() - 1) << 23
            pixel = key + shift if key > 0 else key - shift
            return (pixel, pixel) if abs(pixel) <= _HBB_LAST else (1, 0)
        if not key and size <= 1 << 24:
            return -(size // 2), size // 2
    magnitude = abs(key)
    mantissa = magnitude & 0x7FFFFF
    if size < 1 << 27 and 0x800000 < magnitude < 0x70000000 and mantissa:
        # Both midpoints use this exponent. Scale only the 25-bit
        # significands, then round the endpoints directly onto pixel keys.
        exp = (magnitude >> 23) - 2
        twice = (mantissa | 0x800000) << 1
        low, high = (twice - 1) * size, (twice + 1) * size
        lo_shift, hi_shift = low.bit_length() - 24, high.bit_length() - 24
        odd = magnitude & 1
        first = ((exp + lo_shift) << 23) + ((low - 1 + odd) >> lo_shift) + 1
        last = ((exp + hi_shift) << 23) + ((high - odd) >> hi_shift)
        return (first, last) if key > 0 else (-last, -first)
    return -_hbb_last_pixel(-key, size), _hbb_last_pixel(key, size)


def _hbb_corner_span(left: int, right: int) -> int:
    """Use one common spacing when neither outer midpoint crosses a power of two."""
    magnitude = abs(left)
    exponent = magnitude >> 23
    if (left ^ right) >= 0 and exponent == (abs(right) >> 23) and left & 0x7FFFFF and right & 0x7FFFFF:
        return (right - left + 1) << (exponent + 1 if exponent else 2)
    return _hbb_midpoint(right, 1) - _hbb_midpoint(left, -1)


def _hbb_pixel_span(
    lo: _HbbRange,
    hi: _HbbRange,
    low: int,
    high: int,
    size: int,
    clip: bool,
) -> _HbbSpan:
    left, last = lo
    first, right = hi
    # A dimension above 2**24 may round to a pixel whose normalized
    # value is *below* one. Restrict the pixel keys before testing for
    # a match, then intersect their original rounding cells with [0, D].
    if clip:
        left = max(0, left)
        if size > 1 << 24:
            last_pixel = _hbb_floor(int(np.float32(size)) * _HBB_UNIT)
            right = min(right, last_pixel)
            last = min(last, last_pixel)
    if left > last:
        return 0, False
    if clip and high == _HBB_ONE:
        # An overhanging pixel can clip to one even when no in-frame
        # pixel normalizes to one. The frame is closed, but the low
        # pixel must still exist and its lower midpoint may be open.
        start = 0 if low == 0 else _hbb_midpoint(left, -1)
        return size * _HBB_UNIT - start, left % 2 == 0
    if first > right:
        return 0, False
    if not clip or (size <= 1 << 24 and low != 0):
        return _hbb_corner_span(left, right), (left | right) & 1 == 0
    start, end = _hbb_midpoint(left, -1), _hbb_midpoint(right, 1)
    left_closed, right_closed = left % 2 == 0, right % 2 == 0
    # Strict intersection puts the endpoint inside the cell. At an
    # exact midpoint the pixel's parity still decides inclusion.
    if start < 0:
        start, left_closed = 0, True
    frame = size * _HBB_UNIT
    if end > frame:
        end, right_closed = frame, True
    return end - start, left_closed and right_closed


def _hbb_native_span(low: float, high: float, size: int, clip: bool) -> _HbbSpan:
    """Midpoints of binary64 neighbors in units of 2**-1075, including overflow."""

    def outward(value: float) -> _HbbSpan:
        numerator, denominator = value.as_integer_ratio()
        center = numerator << (1075 - (denominator.bit_length() - 1))
        shift = max(1, abs(center).bit_length() - 53)
        if value < 0 and shift > 1 and abs(center).bit_count() == 1:
            shift -= 1
        return center + (1 << (shift - 1)), (center >> shift) % 2 == 0

    left, left_closed = (0, True) if clip and low == 0 else outward(-low)
    right, right_closed = (1 << 1075, True) if clip and high == 1 else outward(high)
    return (right + left) * size, left_closed and right_closed


def _hbb_field_keys(lo: int, hi: int) -> _HbbRange:
    """Keys of the representable values in a closed interval."""
    return max(-_HBB_LAST, -_hbb_floor(-lo)), min(_HBB_LAST, _hbb_floor(hi))


def _hbb_corner_cells(keys: _HbbRange) -> _HbbRange:
    # Sums of rounded operands are integral in our units. Move one unit
    # inside an open midpoint to encode the forward ties-to-even test.
    lo, hi = keys
    if lo == hi and lo > 0x800000:
        exponent = lo >> 23
        mantissa = 0x800000 | (lo & 0x7FFFFF)
        center = mantissa << (exponent + 1)
        half = 1 << exponent
        left = half if mantissa != 0x800000 or exponent == 1 else half >> 1
        return center - left + (lo & 1), center + half - (lo & 1)
    return _hbb_midpoint(lo, -1) + lo % 2, _hbb_midpoint(hi, 1) - hi % 2


def _hbb_half(key: int) -> int:
    """Rounded half of a size. Only a subnormal half can require rounding."""
    if key >= 1 << 24:
        return _hbb_value(key) // 2
    return ((key + 1) // 2 - int(key % 4 == 1)) * 4


def _hbb_sizes(lo: int, hi: int, centered: bool) -> _HbbRange:
    """Invert the permitted size or twice the rounded half-size."""
    first, last = _hbb_field_keys(lo, hi)
    if centered and lo <= 1 << 26:
        half = max(0, (lo + 7) // 8)
        first = 2 * half - 1 + half % 2
    if centered and hi < 1 << 26:
        half = hi // 8
        last = 2 * half + 1 - half % 2
    return max(1, first), last


def _hbb_visible_span(
    anchors: _HbbRange,
    size_key: int,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Maximize the visible length over the unrounded anchor and size cells."""
    width = _hbb_midpoint(size_key, 1)
    closed = size_key % 2 == 0
    if not (clamp[0] or clamp[1]):
        return width, closed
    start, end = anchors
    offset = width // 2 if centered else 0
    best = (width, closed)
    if clamp[0]:
        best = min(best, (_hbb_midpoint(end, 1) + width - offset, closed and end % 2 == 0))
    if clamp[1]:
        best = min(best, (frame - _hbb_midpoint(start, -1) + offset, start % 2 == 0 and (closed or not centered)))
        if clamp[0]:
            best = min(best, (frame, True))
    return best if best[0] > 0 else (0, False)


def _hbb_anchor_interval(low: _HbbRange, high: _HbbRange, size_key: int, centered: bool) -> _HbbRange:
    """At a fixed size both corner constraints are monotone in the anchor."""
    left = _hbb_half(size_key) if centered else 0
    right = left if centered else _hbb_value(size_key)
    return _hbb_field_keys(max(low[0] + left, high[0] - right), min(low[1] + left, high[1] - right))


def _hbb_candidate_sizes(low: _HbbRange, high: _HbbRange, anchors: _HbbRange, centered: bool) -> _HbbRange:
    start, end = _hbb_value(anchors[0]), _hbb_value(anchors[1])
    lo, hi = high[0] - end, high[1] - start
    if centered:
        lo = max(2 * lo, 2 * (start - low[1]), high[0] - low[1])
        hi = min(2 * hi, 2 * (end - low[0]), high[1] - low[0])
    return _hbb_sizes(lo, hi, centered)


def _hbb_matching_span(
    low: _HbbRange,
    high: _HbbRange,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Intersect both forward corner cells, without enumerating pairs of fields."""
    if centered:
        anchors = _hbb_field_keys((low[0] + high[0] + 1) // 2, (low[1] + high[1]) // 2)
    else:
        anchors = _hbb_field_keys(*low)
    if anchors[0] > anchors[1]:
        return 0, False
    if anchors[0] == anchors[1]:
        anchor = _hbb_value(anchors[0])
        lo, hi = high[0] - anchor, high[1] - anchor
        if centered:
            lo, hi = 2 * max(lo, anchor - low[1]), 2 * min(hi, anchor - low[0])
        if lo > hi:
            return 0, False
        if hi >= 1 << 26:
            # At this scale halving the largest size is exact.
            last = min(_HBB_LAST, _hbb_floor(hi))
            if _hbb_value(last) < lo:
                return 0, False
        else:
            first, last = _hbb_sizes(lo, hi, centered)
            if first > last:
                return 0, False
        return _hbb_visible_span(anchors, last, centered, frame, clamp)
    return _hbb_search_anchors(low, high, anchors, centered, frame, clamp)


_HbbBlock = tuple[_HbbRange, int, int]


def _hbb_split_grid(block: _HbbRange, first: int, last: int) -> tuple[_HbbBlock, _HbbBlock] | None:
    """Isolate a single spacing on each axis before bounding a wide search."""
    start, end = block
    if start < 0 <= end or abs(start) >> 23 != abs(end) >> 23:
        # Signed keys reverse the order of negative magnitudes.
        edge = (end & ~0x7FFFFF) if end >= 0 else 1 - (abs(start) & ~0x7FFFFF)
        return ((edge, end), first, last), ((start, edge - 1), first, last)
    if first >> 23 != last >> 23:
        edge = last & ~0x7FFFFF
        return (block, first, edge - 1), (block, edge, last)
    return None


def _hbb_sum_cap(anchor: int, size: int, centered: bool, high: int) -> _HbbSpan:
    """Bound the original high corner via the rounded sum on two uniform grids."""
    anchor_step = 1 << max(2, (abs(anchor) >> 23) + 1)
    size_step = 1 << max(2, (size >> 23) + 1)
    # Rounded operands and their sum are multiples of the finer spacing.
    # Add back at most half a step of each original field. A rounded
    # subnormal half can lose two further units, only at an odd size key.
    if centered and size < 1 << 24:
        return high - high % 4 + anchor_step // 2 + 3, False
    offset_step = size_step // 2 if centered else size_step
    step = min(anchor_step, offset_step)
    cap = high - high % step
    # Equality needs even keys for both original fields.
    return cap + (anchor_step + offset_step) // 2, cap % (2 * step) == 0


def _hbb_probe_sizes(
    low: _HbbRange,
    high: _HbbRange,
    block: _HbbRange,
    last: int,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
    upper: _HbbSpan,
) -> _HbbSpan:
    """Try the upper size and a full cycle of subnormal half-size ties."""
    best = (0, False)
    for key in range(last, last - 5, -1):
        left, right = _hbb_anchor_interval(low, high, key, centered)
        left, right = max(block[0], left), min(block[1], right)
        if left <= right:
            best = max(best, _hbb_visible_span((left, right), key, centered, frame, clamp))
            if best >= upper:
                break
    return best


def _hbb_fixed_size(
    low: _HbbRange,
    high: _HbbRange,
    key: int,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    left, right = _hbb_anchor_interval(low, high, key, centered)
    if left > right:
        return 0, False
    return _hbb_visible_span((left, right), key, centered, frame, clamp)


def _hbb_bisect(block: _HbbRange, first: int, last: int) -> tuple[_HbbBlock, _HbbBlock]:
    """Split the narrower range. Put the most promising half on the stack last."""
    start, end = block
    if end - start < last - first:
        middle = (start + end) // 2
        return ((middle + 1, end), first, last), ((start, middle), first, last)
    middle = (first + last) // 2
    return (block, first, middle), (block, middle + 1, last)


def _hbb_search_anchors(
    low: _HbbRange,
    high: _HbbRange,
    anchors: _HbbRange,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Split only ambiguous anchor ranges, pruning by attainable visible length."""
    best = (0, False)
    pending = [(anchors, 1, _HBB_LAST)]
    while pending:
        block, first, last = pending.pop()
        start, end = block
        lo, hi = _hbb_candidate_sizes(low, high, block, centered)
        first, last = max(lo, first), min(hi, last)
        if first > last:
            continue
        upper = _hbb_visible_span(block, last, centered, frame, clamp)
        if upper <= best:
            continue
        # Near zero an entire band of subnormals can normalize to one
        # edge. Independent maxima for the two fields then grossly exceed
        # the visible span. Use the high corner as a joint constraint.
        if end - start >= 16 and last - first >= 16:
            if clamp[0]:
                parts = _hbb_split_grid(block, first, last)
                if parts is not None:
                    pending.extend(parts)
                    continue
                upper = min(upper, _hbb_sum_cap(start, first, centered, high[1]))
            best = max(best, _hbb_probe_sizes(low, high, block, last, centered, frame, clamp, upper))
            if upper <= best:
                continue
        if start == end:
            best = upper
        elif first == last:
            best = max(best, _hbb_fixed_size(low, high, last, centered, frame, clamp))
        else:
            pending.extend(_hbb_bisect(block, first, last))
    return best


def _hbb_size_span(
    lo: _HbbRange,
    hi: _HbbRange,
    size: int,
    path: str,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Maximize the span of a compatible COCO or center-size representation."""
    if lo[0] > lo[1] or hi[0] > hi[1]:
        return 0, False
    centered = path != "C"
    # If a > h >= 0 are float32 center and rounded half-size, a - h
    # is at least a * 2**-24 and a + h at most 2*a. Rounding preserves
    # these bounds. The corners cannot be over 25 binary exponents apart.
    if centered and lo[0] > 0 and hi[0] - lo[1] > 25 << 23:
        return 0, False
    if not centered:
        # The first COCO field is already a pixel key. At the largest
        # possible size find all matching anchors with one subtraction.
        high_min, high_max = _hbb_corner_cells(hi)
        last = min(_HBB_LAST, _hbb_floor(high_max - _hbb_value(lo[0])))
        if last <= 0:
            return 0, False
        width = _hbb_value(last)
        top = min(lo[1], _hbb_floor(high_max - width))
        if top >= lo[0] and _hbb_value(top) >= high_min - width:
            # Without a right cap the largest feasible anchor dominates.
            start = max(lo[0], -_hbb_floor(width - high_min)) if clamp[1] else top
            best = _hbb_visible_span((start, top), last, False, size * _HBB_UNIT, clamp)
            if not (clamp[0] or clamp[1]) or best[0] > _hbb_midpoint(last - 1, 1):
                return best
        elif lo[0] == lo[1]:
            return 0, False
    # COCO's first field is itself the low pixel, with no addition.
    anchors = _hbb_corner_cells(lo) if centered else (_hbb_value(lo[0]), _hbb_value(lo[1]))
    frame = _HBB_UNIT if path == "Y" else size * _HBB_UNIT
    span, closed = _hbb_matching_span(anchors, _hbb_corner_cells(hi), centered, frame, clamp)
    return (span * size if path == "Y" else span), closed


def _hbb_center_span(left: int, right: int, scale: int) -> _HbbSpan:
    """Solve center and size for two positive normal corners on the same float32 grid."""
    # The only possible center is the midpoint. With an odd gap the two
    # nearest centers each need both rounding ties, but one corner is odd.
    gap = right - left
    if gap & 1:
        return 0, False
    # For an even gap, increase the size by one corner step (half a
    # step on each side). This upper size has an odd number of steps,
    # fits in 23 bits, and lies strictly between two powers of two.
    steps = gap + 1
    exponent = left >> 23
    upper = steps << (exponent + 1)
    half_step = 1 << (exponent + steps.bit_length() - 24)
    # Even corners admit upper itself (an even size key). Odd corners
    # admit its predecessor. Recover the original size's outer midpoint.
    if left & 1:
        return (upper - half_step) * scale, False
    return (upper + half_step) * scale, True


_HBB_PACK = struct.Struct("=ff").pack
_HBB_BITS = struct.Struct("=II").unpack


class _HbbAxis:
    """Reuse exact endpoints and inverse pixel ranges within a single filter call."""

    __slots__ = (
        "bounds",
        "clip",
        "high",
        "interior",
        "left",
        "low",
        "native",
        "pixels",
        "right",
        "same_scale",
        "size",
        "touches",
    )

    def __init__(self, low: float, high: float, size: int, clip: bool, native: bool) -> None:
        self.low = low
        self.high = high
        self.size = int(size) if type(size) is not int and isinstance(size, np.integer) else size
        self.clip = clip
        self.native = native
        if native:
            self.left = self.right = 0
        else:
            left, right = _HBB_BITS(_HBB_PACK(low, high))
            self.left = left if left < 0x80000000 else 0x80000000 - left
            self.right = right if right < 0x80000000 else 0x80000000 - right
        self.interior = self.left != 0 and self.right != _HBB_ONE
        # For normal coordinates and a dyadic scale, the P midpoint
        # equals N exactly, or there is no finite pixel preimage.
        self.same_scale = (
            self.size & (self.size - 1) == 0
            and (abs(self.left) > 0x800000 or (clip and self.left == 0))
            and abs(self.right) > 0x800000
        )
        self.touches = not (clip or self.native or self.interior)
        self.pixels: tuple[_HbbRange, _HbbRange] | None = None
        self.bounds: dict[str, _HbbSpan] = {}

    def pixel_span(self) -> _HbbSpan:
        """Invert both cells together when the corners share a float32 spacing."""
        size = self.size
        left, right = self.left, self.right
        if right < 0:
            left, right = -right, -left
        exponent = left >> 23
        # Stay inside normal spacings, away from a power-of-two low
        # corner. Up to 2**24 the frame itself is an exact pixel.
        if self.pixels is None and 0 < exponent == right >> 23 < 224 and left & 0x7FFFFF and size <= 1 << 24:
            # As in _hbb_pixels, scale 25-bit midpoints exactly. Equal
            # bit lengths give one pixel spacing for both ends. The lower
            # product has an odd factor > 1, so it cannot land at a power
            # of two where the first pixel would have a smaller left step.
            step = 2 * size
            lower = (0x800000 | (left & 0x7FFFFF)) * step - size
            upper = lower + (right - left + 1) * step
            # Round inward on each endpoint's own pixel grid. A missed
            # cell rules out P even when the span crosses a power of two.
            low_shift = lower.bit_length() - 24
            high_shift = upper.bit_length() - 24
            first = ((lower - 1 + (left & 1)) >> low_shift) + 1
            last = (upper - (right & 1)) >> high_shift
            if first << low_shift > lower + step - (left & 1) or last << high_shift < upper - step + (right & 1):
                return 0, False
            if low_shift == high_shift:
                return (last - first + 1) << (exponent + low_shift), (first | last) & 1 == 0
        return _hbb_pixel_span(*self.pixel_ranges(), self.left, self.right, size, self.clip)

    def pixel_ranges(self) -> tuple[_HbbRange, _HbbRange]:
        if self.pixels is None:
            self.pixels = _hbb_pixels(self.left, self.size), _hbb_pixels(self.right, self.size)
        return self.pixels

    def center_grid(self) -> bool:
        """Uniform corner spacing, normal half-sizes and no active clamp."""
        return self.left >> 23 == self.right >> 23 >= 24 and bool(self.left & 0x7FFFFF) and self.right < _HBB_ONE

    def fields(self, path: str, clamp: tuple[bool, bool]) -> _HbbSpan:
        if path == "Y":
            lo, hi = (self.left, self.left), (self.right, self.right)
        else:
            lo, hi = self.pixel_ranges()
        if clamp[0] and self.left == 0:
            gap = 1 << max(2, (self.right >> 23) + 1)
            key = _hbb_floor(-gap)
            lo = (key if path == "Y" else -_hbb_last_pixel(-key, self.size), lo[1])
        if clamp[1] and self.right == _HBB_ONE:
            key = _HBB_ONE + 1
            hi = (hi[0], key if path == "Y" else _hbb_last_pixel(key, self.size))
        return _hbb_size_span(lo, hi, self.size, path, clamp)

    def _hbb_side_upper_bound(self, path: str, prior_clip: bool) -> _HbbSpan:
        """Maximal pixel span in exact units, with a flag for midpoint ties."""
        if self.native:
            return _hbb_native_span(self.low, self.high, self.size, self.clip)
        if path == "N":
            if self.clip and not self.interior:
                lo = 0 if self.left == 0 else _hbb_midpoint(self.left, -1)
                hi = _HBB_UNIT if self.right == _HBB_ONE else _hbb_midpoint(self.right, 1)
                units = hi - lo
            else:
                units = _hbb_corner_span(self.left, self.right)
            return units * self.size, (self.left | self.right) & 1 == 0
        if path == "P":
            return self.pixel_span()
        if path == "C" and self.size <= 1 << 24 and self.size & (self.size - 1) == 0:
            return self.dyadic_coco(prior_clip)
        # Require equal spacing on both sides of both corners, room for
        # a normal half-size and no clipping. A power-of-two pixel scale
        # just shifts these exponents without changing any of the ties.
        if (path == "Y" or (path == "X" and self.same_scale and self.size <= 1 << 24)) and self.center_grid():
            return _hbb_center_span(self.left, self.right, self.size)
        return self.size_span(path, prior_clip)

    def dyadic_coco(self, prior_clip: bool) -> _HbbSpan:
        """Solve COCO fields directly where normalization only shifts the exponent."""
        if self.left == 0 and 2.0**-100 <= self.high <= 0.5:
            # Work in normalized units and scale once at the end.
            # Without clipping the near-zero anchor cannot affect a sum
            # this far above the subnormal grid. With clipping the most
            # negative anchor is one high step below zero. Only the
            # next larger size can improve on the unshifted high cell.
            right = self.right
            center = int(self.high * 2.0**151)
            half = 1 << (right >> 23)
            if not (prior_clip or self.clip):
                return (center + half) * self.size, right % 2 == 0
            # The largest permitted anchor is -half for even high keys
            # and its predecessor for odd ones. Its upper midpoint uses
            # the spacing toward zero in the former case. Either the
            # anchor or the new size is odd, excluding equality.
            offset = -(half >> 24) if right & 1 else half >> 25
            next_half = 1 << ((right + 1) >> 23)
            return (center + half + next_half + offset) * self.size, False
        if (
            self.same_scale
            and not prior_clip
            and abs(self.high) < 2.0**100
            and abs(self.low) < 2.0**100
            and (not self.clip or (self.low > 0 and self.high < 1))
        ):
            # A crop through the center leaves opposite signed corners.
            # The anchor is fixed. Twice the high is an exact size and
            # its successor moves the sum two high steps, outside the cell.
            if self.low == -self.high:
                upper_high = int(self.high * 2.0**151) + (1 << (self.right >> 23))
                return 2 * upper_high * self.size, self.right & 1 == 0
            # When normalization is exact, the low pixel is fixed. Round
            # the upper endpoint of the remaining size interval down to a
            # float32 grid point and test the other end of that interval.
            anchor = int(self.low * 2.0**151)
            difference = int(self.high * 2.0**151) - anchor
            half = 1 << (abs(self.right) >> 23)
            odd = self.right & 1
            power = not (self.right & 0x7FFFFF)
            upper = difference + (half >> 1 if power and self.right < 0 else half) - odd
            shift = upper.bit_length() - 24
            if shift > 2:
                mantissa = upper >> shift
                span = mantissa << shift
                if span < difference - (half >> 1 if power and self.right > 0 else half) + odd:
                    return 0, False
                # This anchor realizes the unclipped supremum if its
                # original size cell fits entirely inside the frame.
                bound = span + (1 << (shift - 1))
                if not self.clip or anchor + bound <= _HBB_UNIT:
                    return bound * self.size, mantissa & 1 == 0
        return self.size_span("C", prior_clip)

    def size_span(self, path: str, prior_clip: bool) -> _HbbSpan:
        """Maximize over the eligible clipping histories for a size field."""
        # A full clipped frame is attainable with anchor 0 (COCO) or
        # center D/2 and size D. Normalized center/size uses 1/2 and 1
        # regardless of D. Pixel fields need an exactly representable D.
        if self.clip and self.left == 0 and self.right == _HBB_ONE and (path == "Y" or self.size <= 1 << 24):
            return self.size * _HBB_UNIT, True
        if not prior_clip:
            return self.fields(path, (self.clip, self.clip))
        if self.right != _HBB_ONE:
            return self.fields(path, (True, False))
        if self.left != 0:
            return self.fields(path, (False, True))
        return max(self.fields(path, (True, False)), self.fields(path, (False, True)), self.fields(path, (True, True)))

    def field_ceiling(self) -> int:
        """Exclude a size path even before solving for an anchor at interior edges."""

        # The rounded corner difference cannot exceed P for pixel fields
        # or N for normalized fields. Exclude an open tie before inverting
        # the half-size. A subnormal half may shift the size by one step.
        def ceiling(path: str, scale: int) -> int:
            units, closed = self.bounds[path]
            width = units // scale - int(not closed)
            if width <= 0:
                return 0
            key = min(_HBB_LAST, _hbb_floor(width))
            if width < 1 << 26:
                key = max(key, _hbb_sizes(0, width, centered=True)[1])
            return _hbb_midpoint(key, 1) * scale

        pixel, included = self.bounds["P"]
        native = self.bounds["N"][0]
        # If this open boundary itself is a normal float32 size, even
        # its predecessor's upper midpoint falls strictly below it.
        if (
            not included
            and 1 << 27 <= pixel < 1 << 278
            and pixel & ((1 << (pixel.bit_length() - 24)) - 1) == 0
            and native >= self.size << 26
            and native + (native >> 24) < pixel
        ):
            return pixel - 1
        return max(ceiling("P", 1), ceiling("N", self.size))

    def bound(self, path: str) -> _HbbSpan:
        result = self.bounds.get(path)
        if result is None:
            result = self._hbb_side_upper_bound(path, False)
            if self.touches and path in "CXY":
                result = max(result, self._hbb_side_upper_bound(path, True))
            self.bounds[path] = result
        return result


def _hbb_limit(value: float, shift: int) -> _HbbSpan:
    """Round a binary limit up to lattice units, preserving exact ties."""
    if isinstance(value, float):
        if shift == 151 and 2.0**-98 <= value <= 2.0**127:
            return int(value * 2.0**151), True
        if shift == 302 and 2.0**-249 <= value <= 2.0**255:
            return int(value * 2.0**302), True
    elif isinstance(value, int):
        return value << shift, True
    num, den = value.as_integer_ratio()
    units, remainder = divmod(num << shift, den)
    return (units + 1, False) if remainder else (units, True)


def _hbb_paths(x_axis: _HbbAxis, y_axis: _HbbAxis) -> str:
    """Try likely conversions first, retaining all candidates.

    N and P are normalized and pixel corners. C, X and Y use COCO,
    pixel center/size and normalized center/size fields, respectively.
    """
    if x_axis.native:
        paths = "N"
    elif x_axis.touches or y_axis.touches:
        paths = "CNPXY"
    elif x_axis is y_axis and not x_axis.same_scale:
        # A shared pixel result may prove both dimensions and the area.
        paths = "NPYCX"
    elif x_axis.center_grid() and (x_axis is y_axis or y_axis.center_grid()):
        # Resolve uniform grids before the more expensive inverse pixel search.
        paths = "NXCPY" if x_axis.same_scale and y_axis.same_scale else "NYPCX"
    else:
        paths = "NPCXY"
    return paths


def _hbb_meets_minima(
    x_axis: _HbbAxis,
    y_axis: _HbbAxis,
    width: _HbbSpan,
    height: _HbbSpan,
    area: _HbbSpan,
) -> bool:
    """Resolve independent minima in one pass. Area always uses a single path."""
    check_x, check_y, check_area = width[0] > 0, height[0] > 0, area[0] > 0
    paths = _hbb_paths(x_axis, y_axis)
    for path in paths:
        if path == "P" and x_axis.same_scale and y_axis.same_scale:
            continue
        width_span = x_axis.bound(path) if check_x or check_area or x_axis is y_axis else (0, False)
        # A missing horizontal preimage rules out a positive product.
        # Height can still qualify independently on this path.
        if not width_span[0] and not check_y:
            continue
        height_span = width_span if x_axis is y_axis else y_axis.bound(path) if check_y or check_area else (0, False)
        check_x = check_x and width_span < width
        check_y = check_y and height_span < height
        check_area = check_area and (width_span[0] * height_span[0], width_span[1] and height_span[1]) < area
        if not (check_x or check_y or check_area):
            return True
        # A size field is bounded by the complete pixel cells. Above
        # 2**24 the frame can truncate a cell even at an interior edge,
        # so an open pixel tie cannot rule out a larger center-size box.
        if (
            path == "P"
            and x_axis is y_axis
            and x_axis.interior
            and (not x_axis.clip or x_axis.size <= 1 << 24)
            and (
                (check_x and width_span[0] == width[0])
                or (check_y and width_span[0] == height[0])
                or (check_area and width_span[0] ** 2 == area[0])
            )
        ):
            upper = x_axis.field_ceiling()
            if (check_x and upper < width[0]) or (check_y and upper < height[0]) or (check_area and upper**2 < area[0]):
                return False
    return False


def _hbb_limits(limits: tuple[float, float, float], native: bool) -> _HbbLimits:
    """Convert enabled thresholds once, only when a row requires exact bounds."""
    shift = 1075 if native else 151
    width, height, area = limits
    horizontal = _hbb_limit(width, shift) if width else (0, False)
    vertical = horizontal if height == width else _hbb_limit(height, shift) if height else (0, False)
    return horizontal, vertical, _hbb_limit(area, shift * 2) if area else (0, False)


def _hbb_cached_coco_pass(
    x_axis: _HbbAxis,
    top: float,
    bottom: float,
    height: int,
    limits: _HbbLimits,
    required: tuple[bool, bool, bool],
) -> bool:
    """Try a feasible COCO height before maximizing a second axis for a repeated clipped width."""
    span = x_axis.bounds.get("C")
    if span is None or (required[0] and span < limits[0]):
        return False
    if not (0 < top < bottom < 1 and isinstance(height, int) and 0 < height <= 1 << 24 and height & (height - 1) == 0):
        return False
    # FastTwoSum: bottom dominates top, so the reverse subtraction
    # checks the exact residual. A difference on the 2**-24 grid below
    # one fits float32. Power-of-two scaling preserves both the anchor
    # and the size, and their sum reproduces the stored bottom exactly.
    dy = bottom - top
    if bottom - dy != top or not (dy * 2**24).is_integer():
        return False
    attained = int(dy * height * 2.0**151)
    return (not required[1] or attained >= limits[1][0]) and (span[0] * attained, span[1]) >= limits[2]


def _hbb_uncertain_row(
    coords: tuple[float, float, float, float],
    shape: tuple[int, int],
    limits: _HbbLimits,
    clip: bool,
    native: bool,
    required: tuple[bool, bool, bool],
    axes: dict[tuple[float, float, int], _HbbAxis],
) -> bool:
    """Resolve only undecided predicates, sharing all work on identical axes."""
    # For height alone both references point to the vertical axis.
    # The unused width limit is zero, so no second axis is needed.
    first_key = (coords[0], coords[2], shape[1]) if required[0] or required[2] else (coords[1], coords[3], shape[0])
    x_axis = axes.get(first_key)
    if x_axis is None:
        x_axis = axes[first_key] = _HbbAxis(first_key[0], first_key[1], first_key[2], clip, native)
    elif (
        required[2]
        and x_axis.touches
        and _hbb_cached_coco_pass(x_axis, coords[1], coords[3], shape[0], limits, required)
    ):
        return True
    y_axis = x_axis
    if required[2] or (required[0] and required[1]):
        vertical_key = coords[1], coords[3], shape[0]
        if first_key != vertical_key:
            cached = axes.get(vertical_key)
            if cached is None:
                cached = axes[vertical_key] = _HbbAxis(vertical_key[0], vertical_key[1], vertical_key[2], clip, native)
            y_axis = cached
    width, height, area = limits
    if x_axis.touches or y_axis.touches or (x_axis.same_scale and y_axis.same_scale and not x_axis.center_grid()):
        # COCO can often prove all three limits directly at a frame edge
        # or on dyadic scales. Leave uniform grids to the center shortcut.
        width_span = x_axis.bound("C")
        height_span = width_span if x_axis is y_axis else y_axis.bound("C")
        if (
            (not required[0] or width_span >= width)
            and (not required[1] or height_span >= height)
            and (not required[2] or (width_span[0] * height_span[0], width_span[1] and height_span[1]) >= area)
        ):
            return True
    if x_axis is y_axis and required[0] and required[1]:
        # A single path realizes both identical axes. If the stronger
        # side also proves the area, compare just that side.
        side = max(width, height)
        if not required[2] or (side[0] ** 2, side[1]) >= area:
            return _hbb_meets_minima(x_axis, x_axis, side, (0, False), (0, False))
    return _hbb_meets_minima(
        x_axis,
        y_axis,
        width if required[0] else (0, False),
        height if required[1] else (0, False),
        area if required[2] else (0, False),
    )


def _hbb_scalar_limits(limits: tuple[float, float, float]) -> tuple[float, float, float]:
    """Unbox only for exact HBB screening. Legacy comparisons rely on NumPy scalar promotion."""
    # NumPy 2 can round a Python operand to the scalar's precision,
    # erasing the screening margin. Keep integer thresholds exact.
    min_width, min_height, min_area = limits
    if type(min_width) is type(min_height) is type(min_area) is float:
        return limits
    return (
        min_width.item() if isinstance(min_width, np.generic) else min_width,
        min_height.item() if isinstance(min_height, np.generic) else min_height,
        min_area.item() if isinstance(min_area, np.generic) else min_area,
    )


def _hbb_small_mask(
    rows: np.ndarray,
    shape: tuple[int, int],
    limits: tuple[float, float, float],
    clip: bool,
) -> np.ndarray | None:
    """Avoid building vectors for small, ordered inputs that need no coordinate repair."""
    height, width = shape
    limits = _hbb_scalar_limits(limits)
    min_width, min_height, min_area = limits
    native = rows.dtype.itemsize == 8
    factor, tiny = _HBB_FLOAT64_MARGIN if native else _HBB_FLOAT32_MARGIN
    axes: dict[tuple[float, float, int], _HbbAxis] = {}
    exact = None
    keep = np.empty(len(rows), dtype=bool)
    for index, (left, top, right, bottom) in enumerate(rows[:, :4].tolist()):
        width_px = (right - left) * width
        height_px = (bottom - top) * height
        # Use the original guard arithmetic near its floor or possible
        # overflow, for malformed boxes, and for any actual clipping.
        if not (0.0 < width_px < 1e18 and 0.0 < height_px < 1e18 and width_px * height_px > 1.01e-7):
            return None
        if clip and (left < 0.0 or top < 0.0 or right > 1.0 or bottom > 1.0):
            return None
        want_x = width_px * (1 - 2**-50) < min_width
        want_y = height_px * (1 - 2**-50) < min_height
        area_px = width_px * height_px
        want_area = area_px * (1 - 2**-49) < min_area
        # A float32 edge times a dimension of at most 29 bits is exact
        # in binary64. Test the exact sum if subtraction alone ties.
        # An unresolved area already needs both axes in the exact solver.
        if not native and not want_area:
            if want_x and width_px == min_width and width < 1 << 29:
                want_x = math.fsum((right * width, -left * width, -min_width)) < 0
            if want_y and height_px == min_height and height < 1 << 29:
                want_y = math.fsum((bottom * height, -top * height, -min_height)) < 0
        # As in the batch check, an interior high edge has room to
        # absorb binary64 roundoff on the same normalized path.
        if not (want_x or want_y or want_area) or (
            want_area
            and clip
            and not native
            and right < 1
            and bottom < 1
            and width <= 1 << 24
            and height <= 1 << 24
            and area_px >= min_area
            and width_px >= min_width
            and height_px >= min_height
        ):
            keep[index] = True
            continue
        max_width = width_px + ((abs(left) + abs(right)) * factor + tiny) * width
        max_height = height_px + ((abs(top) + abs(bottom)) * factor + tiny) * height
        if max_width < min_width or max_height < min_height or max_width * max_height < min_area:
            keep[index] = False
            continue
        if exact is None:
            exact = _hbb_limits(limits, native)
        keep[index] = _hbb_uncertain_row(
            (left, top, right, bottom), shape, exact, clip, native, (want_x, want_y, want_area), axes
        )
    return keep


def _hbb_axis_error(rows: np.ndarray, axis: int, size: int, clip: bool) -> float | np.ndarray:
    """Enclose rounding across the candidate conversion paths."""
    # Cover sixteen half-steps of the endpoint magnitude. At a clipped
    # edge eight suffice per endpoint, including the one-step overhang.
    factor, tiny = _HBB_FLOAT32_MARGIN if rows.dtype.itemsize == 4 else _HBB_FLOAT64_MARGIN
    if clip:
        return size * factor
    magnitude = np.abs(rows[:, axis], dtype=float) + np.abs(rows[:, axis + 2], dtype=float)
    return (magnitude * factor + tiny) * size


def _hbb_normalized_pending(
    rows: np.ndarray, pending: np.ndarray, shape: tuple[int, int], limits: tuple[float, float, float]
) -> np.ndarray:
    """Remove strict passes on the normalized path from a clipped float32 batch."""
    height, width = shape
    min_width, min_height, min_area = limits
    corners = rows[pending, :4]
    # Both nextafter and the padding of subnormal scalar limits can
    # underflow. Keep the screening arithmetic local to this context.
    with np.errstate(under="ignore"):
        # Move outward, leaving the clamped endpoints 0 and 1 fixed.
        # Adjacent float32 values sum exactly in binary64.
        neighbor = np.nextafter(corners, (0, 0, 1, 1), dtype=np.float32)
        twice = np.add(corners, neighbor, dtype=float)
        widths = (twice[:, 2] - twice[:, 0]) * (width * 0.5)
        heights = (twice[:, 3] - twice[:, 1]) * (height * 0.5)
        # A strict pass with room for arithmetic error works even with
        # open midpoints. The exact solver handles ties and other paths.
        proven = widths * heights > min_area * _HBB_AREA_FACTOR
        if min_width:
            proven &= widths > min_width * _HBB_SIDE_FACTOR
        if min_height:
            proven &= heights > min_height * _HBB_SIDE_FACTOR
    return pending[~proven]


def _hbb_minimum_mask(
    rows: np.ndarray,
    shape: tuple[int, int],
    limits: tuple[float, float, float],
    clip: bool,
    keep: np.ndarray,
    *,
    check_floor: bool = False,
    interior_highs: bool = False,
) -> bool:
    """Refine the guard mask for finite ordered HBBs, including apparent passes."""
    limits = _hbb_scalar_limits(limits)
    min_width, min_height, min_area = limits
    height, width = shape
    # Tiny auxiliary terms may round to zero. The outward padding
    # covers that loss. The original geometry guards run separately.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        widths = np.subtract(rows[:, 2], rows[:, 0], dtype=float)
        heights = np.subtract(rows[:, 3], rows[:, 1], dtype=float)
        widths *= width
        heights *= height
        area = widths * heights
        # A positive float32 high edge below 1 can grow by at least
        # 2**-26 of itself strictly inside its normalized cell. This
        # covers binary64 roundoff on both sides and their product.
        # Elsewhere allow for subtraction, scaling and the product.
        side_factor = 1 if interior_highs else _HBB_SIDE_FACTOR
        area_factor = 1 if interior_highs else _HBB_AREA_FACTOR
        if check_floor:
            least_width = widths.min()
            least_area = area.min()
            if not (least_width > 0 and least_area > 1.01e-7):
                return False
            if (
                least_area >= min_area * area_factor
                and least_width >= min_width * side_factor
                and (not min_height or heights.min() >= min_height * side_factor)
            ):
                return True
        off = np.zeros(len(rows), dtype=bool)
        check_width = widths < min_width * side_factor if min_width else off
        check_height = heights < min_height * side_factor if min_height else off
        check_area = area < min_area * area_factor if min_area else off
        if min_width or min_area:
            widths += _hbb_axis_error(rows, 0, width, clip)
        if min_height or min_area:
            heights += _hbb_axis_error(rows, 1, height, clip)
        if min_width:
            keep &= widths >= min_width
        if min_height:
            keep &= heights >= min_height
        if min_area:
            # An unclipped float64 side can overflow before multiplication
            # by a tiny second side. The exact area may still be below the limit.
            if not clip and rows.dtype.itemsize == 8:
                check_area |= area == np.inf
            widths *= heights
            keep &= widths >= min_area
    # With area alone neither side can contribute a pending row.
    uncertain = check_width | check_height | check_area if min_width or min_height else check_area
    pending = (keep & uncertain).nonzero()[0]
    _hbb_resolve_pending(rows, shape, limits, clip, keep, pending, (check_width, check_height, check_area))
    return True


def _hbb_resolve_pending(
    rows: np.ndarray,
    shape: tuple[int, int],
    limits: tuple[float, float, float],
    clip: bool,
    keep: np.ndarray,
    pending: np.ndarray,
    checks: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Resolve only surviving rows whose stored coordinates did not prove all active minima."""
    height, width = shape
    check_width, check_height, check_area = checks
    # Amortize the temporary arrays only across enough unresolved rows.
    if pending.size >= 12 and clip and rows.dtype.itemsize == 4 and 0 < width <= 1 << 24 and 0 < height <= 1 << 24:
        pending = _hbb_normalized_pending(rows, pending, shape, limits)
    if not pending.size:
        return
    native = rows.dtype.itemsize == 8
    exact = _hbb_limits(limits, native)
    axes: dict[tuple[float, float, int], _HbbAxis] = {}
    for i in pending.tolist():
        required = check_width[i], check_height[i], check_area[i]
        keep[i] = _hbb_uncertain_row(rows[i, :4].tolist(), shape, exact, clip, native, required, axes)
