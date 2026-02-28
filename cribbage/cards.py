import numpy as np


VALUE_NAMES = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUIT_NAMES = ["S", "H", "C", "D"]


def value_suit(card):
    """Returns (value, suit, card_count) for a card integer 0-51.

    value: 0=Ace, 1=2, ..., 9=10, 10=Jack, 11=Queen, 12=King
    suit: 0=Spades, 1=Hearts, 2=Clubs, 3=Diamonds
    card_count: pip value (Ace=1, 2-9 face value, 10/J/Q/K=10)
    """
    value = card % 13
    card_count = min(value + 1, 10)
    suit = card // 13
    return value, suit, card_count


def card_count(card):
    """Returns the pip value of a card (A=1, 2-9 face value, 10/J/Q/K=10)."""
    return min(card % 13 + 1, 10)


def card_rank(card):
    """Returns the rank of a card (0=Ace through 12=King)."""
    return card % 13


def card_suit(card):
    """Returns the suit of a card (0=S, 1=H, 2=C, 3=D)."""
    return card // 13


def show_hand(hand, just_value=False):
    """Convert card integers to human-readable strings like 'JC', '5S'."""
    pretty_hand = []
    for card in hand:
        if just_value:
            pretty_hand.append(card % 13)
        else:
            pretty_hand.append(f"{VALUE_NAMES[card % 13]}{SUIT_NAMES[card // 13]}")
    return pretty_hand


def deal():
    """Deal 6 cards to each player, draw upcard.

    Returns: (p0_hand, p1_hand, upcard, remaining_deck)
    """
    deck = list(range(52))
    np.random.shuffle(deck)
    p0 = list(deck[:6])
    p1 = list(deck[6:12])
    upcard = deck[12]
    remaining = deck[13:]
    return p0, p1, upcard, remaining
