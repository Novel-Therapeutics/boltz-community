import random

import numpy as np
import torch

from boltz.model.modules.utils import capture_rng_state, restore_rng_state


def _draw():
    return torch.rand(4), np.random.rand(4), random.random()


def test_restore_repeats_the_draws_made_after_capture():
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    state = capture_rng_state()
    first = _draw()
    _draw()
    restore_rng_state(state)
    again = _draw()

    assert torch.equal(first[0], again[0])
    assert np.array_equal(first[1], again[1])
    assert first[2] == again[2]
