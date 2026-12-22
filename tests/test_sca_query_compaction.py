import pytest
import torch

from tools.deployment.sca_query_compaction import (
    compact_camera_attention, visible_query_blocks)


@pytest.mark.parametrize('count', [0, 1, 1024, 1025, 9705, 40000])
def test_blocks_cover_all_visible_queries(count):
    mask = torch.zeros(40000, 4, dtype=torch.bool)
    mask[-count:, 2] = count != 0
    blocks = list(visible_query_blocks(mask, 1024))
    assert [len(block) for block in blocks] == (
        [1024] * (count // 1024) + ([count % 1024] if count % 1024 else []))
    actual = torch.cat(blocks) if blocks else torch.empty(0, dtype=torch.long)
    assert torch.equal(actual, torch.arange(40000 - count, 40000))


def test_compact_camera_attention_matches_dense_masked_reduction():
    rng = torch.Generator().manual_seed(9)
    query = torch.randn(27, 8, generator=rng)
    references = torch.randn(6, 27, 4, 2, generator=rng)
    masks = torch.rand(6, 27, 4, generator=rng) > 0.8
    masks[:, 0] = False
    masks[0] = False

    def attention(camera, packed, refs):
        return packed + refs[:, 0, 0:1] + camera

    visible = masks.any(dim=-1)
    dense = torch.zeros_like(query)
    for camera in range(6):
        dense += attention(camera, query, references[camera]) * visible[camera, :, None]
    expected = dense / visible.sum(dim=0).clamp_min(1)[:, None]
    actual = compact_camera_attention(query, references, masks, attention, 5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
