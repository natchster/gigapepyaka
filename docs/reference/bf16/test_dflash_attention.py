"""A constant value per head must survive attention at every query position."""
import unittest

import mlx.core as mx
import numpy as np

from dflash import Draft


class ConstantValues:
    def linear(self, x, name):
        length = x.shape[0]
        if name.endswith("kv_b_proj"):
            keys = mx.zeros((length, 32, 128))
            values = mx.broadcast_to(mx.arange(1, 33)[None, :, None], keys.shape)
            return mx.concatenate([keys, values], axis=-1).reshape(length, -1)
        if name.endswith("o_proj"):
            return x
        widths = {"q_a_proj": 1536, "q_b_proj": 6144,
                  "kv_a_proj_with_mqa": 576, "gate_proj": 4096}
        return mx.zeros((length, widths[name.split(".")[-1]]))

    def norm(self, x, name):
        return x


class AttentionTest(unittest.TestCase):
    def test_independent_heads_and_queries(self):
        draft = Draft.__new__(Draft)
        draft.ops = ConstantValues()
        from types import SimpleNamespace
        draft.target = SimpleNamespace(freq=mx.ones(32))
        out = draft.attention(mx.zeros((8, 2560)), mx.zeros((8, 2560)), "attention")
        # A zero gate logit multiplies each head's constant value by 1/2.
        expected = np.broadcast_to(np.arange(1, 33)[None, :, None] / 2, (8, 32, 128))
        np.testing.assert_allclose(np.asarray(out).reshape(expected.shape), expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
