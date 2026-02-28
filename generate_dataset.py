"""Generate a behavioural cloning dataset for discard pre-training.

Samples random 6-card hands, computes the greedy-optimal discard for each
(maximising expected hand score over all 46 upcards), and saves the
(state, label) pairs as a .npz file.

The first --debug-samples hands are printed with a full scoring breakdown
so you can visually verify the greedy choices.

Usage:
    python generate_dataset.py --num-hands 100000 --output discard_dataset.npz
    python generate_dataset.py --num-hands 50000 --output ds.npz --debug-samples 10

    # Append 200k new hands to an existing dataset
    python generate_dataset.py --num-hands 200000 --output discard_dataset.npz --append
"""

import argparse
import os

import numpy as np

from cribbage.agents.base import DISCARD_COMBOS, GreedyAgent
from cribbage.cards import deal, show_hand
from cribbage.scoring import score
from cribbage.state import encode_discard_state


def score_all_combos(hand):
    """Compute E[hand_score] for all 15 discard combos, sorted descending.

    Returns:
        list of (combo_index, kept_cards, discarded_cards, hand_ev)
        sorted by hand_ev descending
    """
    possible_upcards = [c for c in range(52) if c not in hand]
    results = []

    for combo_idx, combo in enumerate(DISCARD_COMBOS):
        kept = [hand[i] for i in range(6) if i not in combo]
        discarded = [hand[i] for i in combo]
        hand_ev = sum(score(kept, up, crib=False) for up in possible_upcards) / len(possible_upcards)
        results.append((combo_idx, kept, discarded, hand_ev))

    results.sort(key=lambda x: -x[3])
    return results


def print_debug(hand, greedy_combo_idx, results, hand_number):
    """Print a detailed scoring breakdown for one hand."""
    hand_str = " ".join(show_hand(hand))
    print(f"\n--- Hand {hand_number}: {hand_str} ---")

    for rank, (combo_idx, kept, discarded, hand_ev) in enumerate(results, 1):
        kept_str = " ".join(show_hand(kept))
        disc_str = " ".join(show_hand(discarded))
        chosen = " << chosen" if combo_idx == greedy_combo_idx else ""
        print(f"  #{rank:<2d} Keep: {kept_str:<18s} | Discard: {disc_str:<10s} | E[hand]: {hand_ev:5.2f}{chosen}")


def main():
    parser = argparse.ArgumentParser(description="Generate discard pre-training dataset")
    parser.add_argument("--num-hands", type=int, default=100_000,
                        help="Number of unique 6-card hands to sample (default: 100_000)")
    parser.add_argument("--output", type=str, default="discard_dataset.npz",
                        help="Output .npz file path (default: discard_dataset.npz)")
    parser.add_argument("--debug-samples", type=int, default=5,
                        help="Number of hands to print with full scoring breakdown (default: 5)")
    parser.add_argument("--append", action="store_true",
                        help="Append new hands to existing dataset file instead of overwriting")
    args = parser.parse_args()

    greedy = GreedyAgent()

    states = np.zeros((args.num_hands, 53), dtype=np.float32)
    labels = np.zeros(args.num_hands, dtype=np.int64)

    print(f"Generating {args.num_hands:,} new hands...")
    for hand_i in range(args.num_hands):
        hand = sorted(deal()[0])
        greedy_combo = greedy.choose_discard(hand, is_my_crib=True)
        label = DISCARD_COMBOS.index(greedy_combo)

        # Debug output for first N hands
        if hand_i < args.debug_samples:
            results = score_all_combos(hand)
            print_debug(hand, label, results, hand_i + 1)

        states[hand_i] = encode_discard_state(hand, is_my_crib=True)
        labels[hand_i] = label

        if (hand_i + 1) % 5000 == 0:
            print(f"  {hand_i + 1:>8,} / {args.num_hands:,} hands generated")

    # Append to existing dataset if requested
    if args.append and os.path.exists(args.output):
        existing = np.load(args.output)
        old_states, old_labels = existing["states"], existing["labels"]
        states = np.concatenate([old_states, states])
        labels = np.concatenate([old_labels, labels])
        print(f"\nAppended to existing dataset ({len(old_states):,} old + {args.num_hands:,} new)")

    np.savez(args.output, states=states, labels=labels)
    print(f"Saved to {args.output}: {len(states):,} total examples")


if __name__ == "__main__":
    main()
