"""Exact T2VA mask capacity for the demo's pinned 128-row Veda tiling."""

import math

# Miowtion ffbb4c29, vendored SM8x FA4 patch, block_sparsity.py:59,107-115.
DENSE_BLOCK_MASK_MAX_BLOCKS = 2048
LIMIT_SOURCE = "miowtion/kernels/fa4_sm8x/block_sparsity.py:DENSE_BLOCK_MASK_MAX_BLOCKS"
TILE_SIZE = 128


def block_counts(text_rows, audio_rows, video_grid, tile_shapes):
    """Maximum Q/KV blocks over all heads/layers of the selected T2VA plan.

    build_tile_layout concatenates all non-span rows before rounding once;
    packing alignment rows are excluded. ClipTiling pads the target separately
    in each dimension for each head group's shape. T2VA has no condition spans.
    Ulysses keeps the full sequence and partitions heads. Output Overlap uses
    query subsets, so its Q count cannot exceed this full-query count; KV and
    therefore the exact admission maximum are unchanged.
    """
    if any(type(n) is not int or n < 0 for n in (text_rows, audio_rows)):
        raise ValueError("Text and audio rows must be nonnegative integers")
    if len(video_grid) != 3 or any(type(n) is not int or n <= 0 for n in video_grid):
        raise ValueError("Video grid must contain three positive integers")
    shapes = list(tile_shapes)
    if not shapes or any(len(s) != 3 or any(type(n) is not int or n <= 0 for n in s)
                         or math.prod(s) != TILE_SIZE for s in shapes):
        raise ValueError("Veda plan must contain 128-row tile shapes")
    global_blocks = (text_rows + audio_rows + TILE_SIZE - 1) // TILE_SIZE
    visual_blocks = max(math.prod((g + s - 1) // s for g, s in zip(video_grid, shape))
                        for shape in shapes)
    blocks = global_blocks + visual_blocks
    return dict(query_blocks=blocks, kv_blocks=blocks, blocks=blocks,
                global_blocks=global_blocks, visual_blocks=visual_blocks,
                limit=DENSE_BLOCK_MASK_MAX_BLOCKS, limit_source=LIMIT_SOURCE)


def capacity(text_rows, audio_rows, video_grid, tile_shapes):
    details = block_counts(text_rows, audio_rows, video_grid, tile_shapes)
    available = max(details["query_blocks"], details["kv_blocks"]) <= details["limit"]
    return dict(available=available,
                reason=None if available else "veda_capacity", **details)
