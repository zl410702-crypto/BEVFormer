"""PyTorch reference for indexing visible SCA queries and restoring BEV order."""

import torch


def visible_query_blocks(camera_mask, block_size):
    """Yield ordered query-index blocks from a single camera's [Nq, D] mask."""
    if camera_mask.ndim != 2 or camera_mask.dtype != torch.bool or block_size <= 0:
        raise ValueError('Expected a boolean [Nq, D] mask and positive block size')
    indices = camera_mask.any(dim=-1).nonzero(as_tuple=True)[0]
    for start in range(0, indices.numel(), block_size):
        yield indices[start:start + block_size]


def compact_camera_attention(query, references, masks, attention, block_size):
    """Reference gather/compute/scatter with camera-ordered reduction.

    query is [Nq, C], references are [Ncam, Nq, D, 2], and masks are
    [Ncam, Nq, D]. The callback receives camera index, packed queries, and
    packed references and returns [K, C]. The result precedes output_proj.
    """
    if (query.ndim != 2 or masks.ndim != 3
            or references.shape != (*masks.shape, 2)
            or query.shape[0] != masks.shape[1]
            or masks.dtype != torch.bool or block_size <= 0):
        raise ValueError('Invalid SCA compaction inputs')
    slots = torch.zeros_like(query)
    counts = query.new_zeros((query.shape[0], 1))
    for camera, mask in enumerate(masks):
        for indices in visible_query_blocks(mask, block_size):
            packed = attention(camera, query[indices], references[camera, indices])
            if packed.shape != (indices.numel(), query.shape[1]):
                raise ValueError('Attention returned an unexpected shape')
            slots[indices] += packed
            counts[indices] += 1
    return slots / counts.clamp_min(1)
