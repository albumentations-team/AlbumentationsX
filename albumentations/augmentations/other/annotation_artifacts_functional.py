"""Functional helpers for drawing synthetic annotation artifacts."""

from collections.abc import Callable
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from albumentations.augmentations.pixel._functional_shared import (
    restore_uint8_working_image,
    to_uint8_working_image,
)

LineStyle = Literal["solid", "dashed", "dotted"]
Point = tuple[int, int]


def _clip_point(point: Point, image_shape: tuple[int, int]) -> Point:
    image_height, image_width = image_shape
    point_col, point_row = point
    return (
        int(np.clip(point_col, 0, max(image_width - 1, 0))),
        int(np.clip(point_row, 0, max(image_height - 1, 0))),
    )


def _normalize_color(color: tuple[int, ...], num_channels: int) -> tuple[int, ...]:
    if len(color) >= num_channels:
        return color[:num_channels]

    return (*color, *([color[-1]] * (num_channels - len(color))))


DrawTarget = NDArray[np.uint8] | list[NDArray[np.uint8]]


def _target_shape(target: DrawTarget) -> tuple[int, int]:
    return (target[0].shape[0], target[0].shape[1]) if isinstance(target, list) else (target.shape[0], target.shape[1])


def _draw_channelwise(
    image: DrawTarget,
    color: tuple[int, ...],
    draw_fn: Callable[[NDArray[np.uint8], int | tuple[int, ...]], None],
) -> None:
    if isinstance(image, list):
        channel_colors = _normalize_color(color, len(image))
        for channel, channel_color in zip(image, channel_colors, strict=True):
            draw_fn(channel, channel_color)
        return

    cv_color: int | tuple[int, ...] = (
        color[0] if image.ndim == 2 or image.shape[-1] == 1 else _normalize_color(color, 3)
    )
    draw_fn(image, cv_color)


def _draw_solid_line(
    image: DrawTarget,
    start: Point,
    end: Point,
    color: tuple[int, ...],
    thickness: int,
) -> None:
    def draw(channel: NDArray[np.uint8], channel_color: int | tuple[int, ...]) -> None:
        cv2.line(channel, start, end, channel_color, thickness, cv2.LINE_AA)

    _draw_channelwise(image, color, draw)


def _get_visible_distance_range(
    image_shape: tuple[int, int],
    start: Point,
    end: Point,
    distance: int,
) -> tuple[int, int] | None:
    image_height, image_width = image_shape
    is_visible, clipped_start, clipped_end = cv2.clipLine((0, 0, image_width, image_height), start, end)
    if not is_visible:
        return None

    delta_col = end[0] - start[0]
    delta_row = end[1] - start[1]
    distance_squared = delta_col**2 + delta_row**2
    clipped_distances = (
        round(
            ((point[0] - start[0]) * delta_col + (point[1] - start[1]) * delta_row) * distance / distance_squared,
        )
        for point in (clipped_start, clipped_end)
    )
    visible_start, visible_end = sorted(clipped_distances)
    return max(0, visible_start), min(distance, visible_end)


def _draw_dashed_line(
    image: DrawTarget,
    start: Point,
    end: Point,
    color: tuple[int, ...],
    thickness: int,
    dash_length: int = 8,
    gap_length: int = 6,
) -> None:
    start_col, start_row = start
    end_col, end_row = end
    distance = int(np.hypot(end_col - start_col, end_row - start_row))

    if distance == 0:
        return

    visible_range = _get_visible_distance_range(_target_shape(image), start, end, distance)
    if visible_range is None:
        return

    visible_start, visible_end = visible_range
    period = dash_length + gap_length
    first_segment = max(0, ((visible_start - dash_length) // period) * period)
    last_segment = min(distance, visible_end + thickness + 1)
    for segment_start in range(first_segment, last_segment + 1, period):
        start_fraction = segment_start / distance
        end_fraction = min(segment_start + dash_length, distance) / distance

        dash_start = (
            int(start_col + (end_col - start_col) * start_fraction),
            int(start_row + (end_row - start_row) * start_fraction),
        )
        dash_end = (
            int(start_col + (end_col - start_col) * end_fraction),
            int(start_row + (end_row - start_row) * end_fraction),
        )

        _draw_solid_line(image, dash_start, dash_end, color, thickness)


def _draw_dotted_line(
    image: DrawTarget,
    start: Point,
    end: Point,
    color: tuple[int, ...],
    thickness: int,
    dot_spacing: int = 8,
) -> None:
    start_col, start_row = start
    end_col, end_row = end
    distance = int(np.hypot(end_col - start_col, end_row - start_row))

    if distance == 0:
        return

    radius = max(1, thickness // 2)
    visible_range = _get_visible_distance_range(_target_shape(image), start, end, distance)
    if visible_range is None:
        return

    visible_start, visible_end = visible_range

    def draw_dot(center: Point) -> None:
        def draw(channel: NDArray[np.uint8], channel_color: int | tuple[int, ...]) -> None:
            cv2.circle(channel, center, radius, channel_color, -1, cv2.LINE_AA)

        _draw_channelwise(image, color, draw)

    first_dot = max(0, ((visible_start - radius - 1) // dot_spacing) * dot_spacing)
    last_dot = min(distance - 1, visible_end + radius + 1)
    for dot_position in range(first_dot, last_dot + 1, dot_spacing):
        dot_fraction = dot_position / distance
        dot_center = (
            int(start_col + (end_col - start_col) * dot_fraction),
            int(start_row + (end_row - start_row) * dot_fraction),
        )
        draw_dot(dot_center)


def _draw_styled_line(
    image: DrawTarget,
    start: Point,
    end: Point,
    color: tuple[int, ...],
    thickness: int,
    style: LineStyle,
) -> None:
    if style == "solid":
        _draw_solid_line(image, start, end, color, thickness)
    elif style == "dashed":
        _draw_dashed_line(image, start, end, color, thickness)
    else:
        _draw_dotted_line(image, start, end, color, thickness)


def _draw_arrow_head(
    image: DrawTarget,
    start: Point,
    end: Point,
    color: tuple[int, ...],
    thickness: int,
    tip_length: float,
) -> None:
    start_col, start_row = start
    end_col, end_row = end
    distance = int(np.hypot(end_col - start_col, end_row - start_row))

    if distance == 0:
        return

    arrow_length = max(1.0, distance * tip_length)
    arrow_angle = np.arctan2(end_row - start_row, end_col - start_col)
    left_tip = (
        int(end_col - arrow_length * np.cos(arrow_angle - np.pi / 6)),
        int(end_row - arrow_length * np.sin(arrow_angle - np.pi / 6)),
    )
    right_tip = (
        int(end_col - arrow_length * np.cos(arrow_angle + np.pi / 6)),
        int(end_row - arrow_length * np.sin(arrow_angle + np.pi / 6)),
    )

    _draw_solid_line(image, end, left_tip, color, thickness)
    _draw_solid_line(image, end, right_tip, color, thickness)


def _draw_arrow(
    image: DrawTarget,
    artifact: dict[str, Any],
) -> None:
    start = artifact["start"]
    end = artifact["end"]
    color = artifact["color"]
    thickness = artifact["thickness"]
    style = artifact["style"]
    tip_length = artifact["tip_length"]

    if style == "solid":
        shape = _target_shape(image)
        clipped_start = _clip_point(start, shape)
        clipped_end = _clip_point(end, shape)

        def draw(channel: NDArray[np.uint8], channel_color: int | tuple[int, ...]) -> None:
            cv2.arrowedLine(channel, clipped_start, clipped_end, channel_color, thickness, cv2.LINE_AA, 0, tip_length)

        _draw_channelwise(image, color, draw)
        return

    _draw_styled_line(image, start, end, color, thickness, style)
    _draw_arrow_head(image, start, end, color, thickness, tip_length)


def _draw_text(
    image: DrawTarget,
    artifact: dict[str, Any],
) -> None:
    origin = _clip_point(artifact["origin"], _target_shape(image))
    text = artifact["text"]
    font = artifact["font"]
    font_scale = artifact["font_scale"]
    color = artifact["color"]
    thickness = artifact["thickness"]

    def draw(channel: NDArray[np.uint8], channel_color: int | tuple[int, ...]) -> None:
        cv2.putText(channel, text, origin, font, font_scale, channel_color, thickness, cv2.LINE_AA)

    _draw_channelwise(image, color, draw)


def _draw_rectangle(
    image: DrawTarget,
    artifact: dict[str, Any],
) -> None:
    shape = _target_shape(image)
    top_left = _clip_point(artifact["top_left"], shape)
    bottom_right = _clip_point(artifact["bottom_right"], shape)
    color = artifact["color"]
    thickness = artifact["thickness"]
    line_thickness = -1 if artifact.get("filled", False) else thickness

    def draw(channel: NDArray[np.uint8], channel_color: int | tuple[int, ...]) -> None:
        cv2.rectangle(channel, top_left, bottom_right, channel_color, line_thickness, cv2.LINE_AA)

    _draw_channelwise(image, color, draw)


def _draw_line(
    image: DrawTarget,
    artifact: dict[str, Any],
) -> None:
    _draw_styled_line(
        image,
        artifact["start"],
        artifact["end"],
        artifact["color"],
        artifact["thickness"],
        artifact["style"],
    )


def _draw_callout(
    image: DrawTarget,
    artifact: dict[str, Any],
) -> None:
    _draw_rectangle(image, artifact)

    for start, end in artifact["lines"]:
        _draw_styled_line(image, start, end, artifact["color"], artifact["thickness"], artifact["style"])


def draw_annotation_artifacts(
    image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], artifacts: list[dict[str, Any]]
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Draw generated annotation commands with OpenCV primitives. Used by markup-style
    augmentations that add text, arrows, boxes, lines, or callouts.

    Args:
        image (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image.
        artifacts (list[dict[str, Any]]): Artifact drawing commands generated by the transform.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with annotation artifacts drawn.

    """
    working_image, input_dtype = to_uint8_working_image(image)
    draw_fns: dict[str, Callable[[DrawTarget, dict[str, Any]], None]] = {
        "text": _draw_text,
        "rectangle": _draw_rectangle,
        "arrow": _draw_arrow,
        "line": _draw_line,
        "callout": _draw_callout,
    }

    if working_image.ndim == 2 or working_image.shape[-1] in (1, 3):
        result = (
            np.array(working_image, copy=True, order="C")
            if working_image is image
            else np.ascontiguousarray(working_image)
        )
        for artifact in artifacts:
            draw_fns[artifact["type"]](result, artifact)
        return restore_uint8_working_image(result, input_dtype)

    if not artifacts:
        result = working_image.copy() if working_image is image else working_image
        return restore_uint8_working_image(result, input_dtype)

    channels = [
        np.array(working_image[..., idx], copy=True, order="C")
        if working_image is image
        else np.ascontiguousarray(working_image[..., idx])
        for idx in range(working_image.shape[-1])
    ]
    for artifact in artifacts:
        draw_fns[artifact["type"]](channels, artifact)
    return restore_uint8_working_image(np.stack(channels, axis=-1), input_dtype)
