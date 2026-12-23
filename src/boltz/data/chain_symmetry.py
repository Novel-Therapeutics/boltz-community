import itertools
import random

ChainSwap = tuple[int, int, int, int, int, int]
ChainAssignment = tuple[ChainSwap, ...]


def all_different_after_swap(l: ChainAssignment) -> bool:  # noqa: E741
    """Check that the swaps use distinct destination chains."""
    final = [swap[-1] for swap in l]
    return len(final) == len(set(final))


def select_chain_assignments(
    swaps: list[list[ChainSwap]], max_n_symmetries: int
) -> list[ChainAssignment | list[ChainSwap]]:
    """Select bounded legal chain assignments and retain the original mapping."""
    # Bound the product prefix even when many of its assignments are illegal.
    combinations = itertools.product(*swaps)
    prefix = itertools.islice(combinations, max_n_symmetries * 10)
    selected: list[ChainAssignment | list[ChainSwap]] = [
        row for row in prefix if all_different_after_swap(row)
    ]

    if len(selected) > max_n_symmetries:
        selected = random.sample(selected, max_n_symmetries)

    if swaps and max_n_symmetries > 0:
        # Repair omissions after sampling to preserve the existing RNG stream.
        identity = tuple(
            next(swap for swap in options if swap[-2] == swap[-1]) for options in swaps
        )
        if identity not in selected:
            if len(selected) == max_n_symmetries:
                selected[-1] = identity
            else:
                selected.append(identity)

    return selected or [[]]
