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
    def gather_and_sample(camera, indices, refs):
        return attention(camera, query[indices], refs)

    return _reduce_camera_blocks(query, references, masks, gather_and_sample, block_size)


def _reduce_camera_blocks(query, references, masks, sample, block_size):
    if (query.ndim != 2 or masks.ndim != 3
            or references.shape != (*masks.shape, 2)
            or query.shape[0] != masks.shape[1]
            or masks.dtype != torch.bool or block_size <= 0):
        raise ValueError('Invalid SCA compaction inputs')
    slots = torch.zeros_like(query)
    counts = query.new_zeros((query.shape[0], 1))
    for camera, mask in enumerate(masks):
        for indices in visible_query_blocks(mask, block_size):
            packed = sample(camera, indices, references[camera, indices])
            if packed.shape != (indices.numel(), query.shape[1]):
                raise ValueError('Attention returned an unexpected shape')
            slots[indices] += packed
            counts[indices] += 1
    return slots / counts.clamp_min(1)


def shared_projection_sca(attention, query, value, references, masks,
                          spatial_shapes, level_start_index, *, block_size=1024,
                          query_pos=None, residual=None, cuda_sampler=None):
    """Base SCA reference with one offsets/weights projection per BEV query.

    Batch size is one. Query has shape [1, Nq, C], value [Ncam, S, 1, C],
    references [Ncam, 1, Nq, D, 2], and masks [Ncam, 1, Nq, D].
    """
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
    from projects.mmdet3d_plugin.bevformer.modules.multi_scale_deformable_attn_function import (
        MultiScaleDeformableAttnFunction_fp32,
    )

    if query.ndim != 3 or query.shape[0] != 1:
        raise ValueError('Shared projection reference expects batch size one')
    residual = query if residual is None else residual
    query = query if query_pos is None else query + query_pos
    num_queries, channels = query.shape[1:]
    deform = attention.deformable_attention
    heads, levels, points = deform.num_heads, deform.num_levels, deform.num_points
    anchors = references.shape[-2]
    if anchors == 0 or points % anchors:
        raise ValueError('Sampling points must be divisible by anchor count')

    offsets = deform.sampling_offsets(query[0]).reshape(
        num_queries, heads, levels, points, 2)
    normalizer = spatial_shapes.flip(-1)[None, None, :, None, :]
    offsets = (offsets / normalizer).reshape(
        num_queries, heads, levels, points // anchors, anchors, 2)
    weights = deform.attention_weights(query[0]).reshape(
        num_queries, heads, levels * points).softmax(-1)
    weights = weights.reshape(num_queries, heads, levels, points)
    camera_values = deform.value_proj(value[:, :, 0]).reshape(
        value.shape[0], value.shape[1], heads, channels // heads)

    if cuda_sampler is not None:
        slots = cuda_sampler(camera_values, references[:, 0], masks[:, 0],
                             offsets, weights, spatial_shapes, level_start_index)
        return attention.dropout(attention.output_proj(slots.unsqueeze(0))) + residual

    def sample(camera, indices, refs):
        locations = (refs[:, None, None, None, :, :] + offsets[indices]).reshape(
            1, indices.numel(), heads, levels, points, 2)
        camera_value = camera_values[camera:camera + 1]
        block_weights = weights[indices].unsqueeze(0)
        if camera_value.is_cuda:
            result = MultiScaleDeformableAttnFunction_fp32.apply(
                camera_value, spatial_shapes, level_start_index, locations,
                block_weights, deform.im2col_step)
        else:
            result = multi_scale_deformable_attn_pytorch(
                camera_value, spatial_shapes, locations, block_weights)
        return result[0]

    # Reduce the camera outputs with the same camera order as the dense path.
    slots = _reduce_camera_blocks(query[0], references[:, 0], masks[:, 0],
                                  sample, block_size)
    return attention.dropout(attention.output_proj(slots.unsqueeze(0))) + residual
