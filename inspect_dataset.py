"""Inspect a precomputed behavioural cloning dataset (.npz).

Decodes each example back into human-readable hand / discard display.

Usage:
    python inspect_dataset.py --dataset-path discard_dataset.npz
    python inspect_dataset.py --dataset-path discard_dataset.npz --num-show 20
    python inspect_dataset.py --dataset-path discard_dataset.npz --my-crib-only
"""

import argparse

import numpy as np

from cribbage.agents.base import DISCARD_COMBOS
from cribbage.cards import show_hand


def decode_example(state, label):
    """Decode a single (state, label) pair into readable components.

    Returns:
        hand        : sorted list of 6 card ints
        is_my_crib  : bool
        kept        : list of 4 card ints
        discarded   : list of 2 card ints
    """
    hand = [c for c in range(52) if state[c] == 1.0]  # already sorted (cards 0-51)
    is_my_crib = bool(state[52])
    combo = DISCARD_COMBOS[label]
    kept = [hand[i] for i in range(6) if i not in combo]
    discarded = [hand[i] for i in combo]
    return hand, is_my_crib, kept, discarded


def main():
    parser = argparse.ArgumentParser(description="Inspect a precomputed discard dataset")
    parser.add_argument("--dataset-path", type=str, required=True,
                        help="Path to .npz dataset file")
    parser.add_argument("--num-show", type=int, default=10,
                        help="Number of examples to display (default: 10)")
    parser.add_argument("--random", action="store_true",
                        help="Sample randomly instead of showing the first N examples")
    parser.add_argument("--my-crib-only", action="store_true",
                        help="Only show examples where it is the player's own crib")
    parser.add_argument("--opp-crib-only", action="store_true",
                        help="Only show examples where it is the opponent's crib")
    args = parser.parse_args()

    data = np.load(args.dataset_path)
    states, labels = data["states"], data["labels"]
    total = len(states)
    print(f"Dataset: {args.dataset_path}")
    print(f"Total examples: {total:,}\n")

    # Apply crib filter
    if args.my_crib_only:
        mask = states[:, 52] == 1.0
        states, labels = states[mask], labels[mask]
        print(f"Filtered to my-crib examples: {len(states):,}\n")
    elif args.opp_crib_only:
        mask = states[:, 52] == 0.0
        states, labels = states[mask], labels[mask]
        print(f"Filtered to opp-crib examples: {len(states):,}\n")

    # Select indices
    n = min(args.num_show, len(states))
    if args.random:
        indices = np.random.choice(len(states), size=n, replace=False)
    else:
        indices = np.arange(n)

    # Display
    for rank, idx in enumerate(indices, 1):
        hand, is_my_crib, kept, discarded = decode_example(states[idx], labels[idx])
        crib_label = "my crib " if is_my_crib else "opp crib"
        hand_str = " ".join(show_hand(hand))
        kept_str = " ".join(show_hand(kept))
        disc_str = " ".join(show_hand(discarded))
        print(f"{rank:>3}. [{crib_label}]  Hand: {hand_str:<24}  Keep: {kept_str:<18}  Discard: {disc_str}")


if __name__ == "__main__":
    main()
