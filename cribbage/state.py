import numpy as np


def encode_discard_state(hand_6, is_my_crib):
    """Encode the discard decision state as a 53-dim vector.

    [0:52]  binary — 1 if card is in hand
    [52]    scalar — 1.0 if it's my crib, 0.0 otherwise
    """
    state = np.zeros(53, dtype=np.float32)
    for card in hand_6:
        state[card] = 1.0
    state[52] = 1.0 if is_my_crib else 0.0
    return state


def encode_pegging_state(my_remaining, all_played_cards, current_sequence,
                         running_total, my_score, opp_score):
    """Encode the pegging decision state as a 121-dim vector.

    [0:52]    binary — my remaining cards in hand
    [52:104]  binary — all cards played so far in pegging (by either player)
    [104]     running_total / 31.0
    [105]     len(current_sequence) / 8.0
    [106:119] one-hot rank of last card played (13 dims), zeros if empty
    [119]     my game score / 121.0
    [120]     opponent game score / 121.0
    """
    state = np.zeros(121, dtype=np.float32)

    # My remaining cards
    for c in my_remaining:
        state[c] = 1.0

    # All played cards
    for _, c in all_played_cards:
        state[52 + c] = 1.0

    # Running total (normalized)
    state[104] = running_total / 31.0

    # Sequence length (normalized)
    state[105] = len(current_sequence) / 8.0

    # Last card rank (one-hot)
    if current_sequence:
        last_rank = current_sequence[-1] % 13
        state[106 + last_rank] = 1.0

    # Game scores (normalized)
    state[119] = my_score / 121.0
    state[120] = opp_score / 121.0

    return state
