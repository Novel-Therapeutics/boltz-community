import pytest
import torch

from boltz.model.modules import diffusion, diffusionv2


@pytest.mark.parametrize(
    ("version", "rows", "centered_x"),
    [
        pytest.param(1, [[1, 1, 0]], [[-1, 1]], id="v1-padded"),
        pytest.param(2, [[1, 1, 0]], [[-1, 1]], id="v2-padded"),
        pytest.param(2, [[1, 1, 0], [0, 1, 0]], [[-1, 1], [0]], id="v2-mixed-masks"),
        pytest.param(1, [[1, 1, 1]], [[-4, -2, 6]], id="v1-all-valid"),
        pytest.param(2, [[1, 1, 1]], [[-4, -2, 6]], id="v2-all-valid"),
    ],
)
def test_sample_centers_valid_atoms_at_each_step(
    monkeypatch,
    version,
    rows,
    centered_x,
    v1_atom_diffusion_factory,
    v2_atom_diffusion_factory,
):
    factory = v1_atom_diffusion_factory if version == 1 else v2_atom_diffusion_factory
    sampler = factory([])
    sampler.gamma_0 = 0.2
    sampler.gamma_min = 0.0

    atom_mask = torch.tensor(rows, dtype=torch.float32)
    multiplicity = 3
    batch_size = len(rows)
    valid = atom_mask.bool().repeat_interleave(multiplicity, dim=0)
    initial = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    shape = (batch_size * multiplicity, 3, 3)
    expected_x = torch.cat(
        [torch.tensor(row).repeat(multiplicity) for row in centered_x]
    )
    expected = torch.zeros(expected_x.numel(), 3)
    expected[:, 0] = expected_x
    expected[:, 1] = 3.0

    def augmentation(batch, device, dtype):
        rotation = torch.eye(3, device=device, dtype=dtype).expand(batch, -1, -1)
        translation = torch.tensor([[[0.0, 3.0, 0.0]]], device=device, dtype=dtype)
        return rotation, translation.expand(batch, -1, -1)

    monkeypatch.setattr(
        diffusion if version == 1 else diffusionv2,
        "compute_random_augmentation",
        augmentation,
    )
    native_randn = torch.randn
    for padding_offset in (0.0, 30.0):
        # Change padding at initialization and in the first churn step, so the
        # second centering also sees different padding before the next denoise.
        initial_noise = initial.expand(shape).clone()
        initial_noise[~valid] += padding_offset
        churn_noise = torch.zeros(shape)
        churn_noise[~valid] = padding_offset
        scripted_noise = iter((initial_noise, churn_noise, torch.zeros(shape)))
        chunks = []

        def randn(*args, **kwargs):
            native_randn(*args, **kwargs)
            return next(scripted_noise)

        def denoise(coords, sigma, network_condition_kwargs, **kwargs):
            chunks.append(coords.reshape(batch_size, -1, 3, 3).clone())
            if version == 1:
                return coords, coords.new_zeros((len(coords), 1, 2 * sampler.token_s))
            return coords

        monkeypatch.setattr(torch, "randn", randn)
        monkeypatch.setattr(sampler, "preconditioned_network_forward", denoise)
        with torch.random.fork_rng(devices=[]):
            start = torch.get_rng_state()
            output = sampler.sample(
                atom_mask,
                multiplicity=multiplicity,
                max_parallel_samples=2,
                feats={"token_index": torch.zeros(batch_size, 1, dtype=torch.long)},
            )["sample_atom_coords"]
            end = torch.get_rng_state()
            torch.set_rng_state(start)
            for _ in range(3):
                native_randn(shape, device="cpu")
            assert torch.equal(end, torch.get_rng_state())

        assert [chunk.shape[1] for chunk in chunks] == [2, 1, 2, 1]
        for step in range(2):
            coords = torch.cat(chunks[step * 2 : step * 2 + 2], dim=1).flatten(0, 1)
            torch.testing.assert_close(coords[valid], expected)
        torch.testing.assert_close(output[valid], expected)
