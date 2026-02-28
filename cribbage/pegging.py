from .cards import card_count


class PeggingRound:
    """Manages one complete pegging phase (both players play all 4 cards).

    Pegging scoring rules:
    - Count exactly 15: 2 pts
    - Count exactly 31: 2 pts
    - Pair (same rank as last card): 2 pts
    - Three of a kind: 6 pts
    - Four of a kind: 12 pts
    - Run of 3+ (consecutive ranks in suffix): points = run length
    - Last card (not 31): 1 pt
    - Go (opponent can't play): 1 pt
    """

    def __init__(self, hands, dealer):
        """
        Args:
            hands: dict {0: [cards], 1: [cards]} — 4-card hands after discard
            dealer: 0 or 1 (non-dealer leads first)
        """
        self.remaining = {p: list(h) for p, h in hands.items()}
        self.played_cards = []          # full sequence of (player, card)
        self.current_sequence = []      # cards in the current run-to-31 segment
        self.running_total = 0
        self.scores = {0: 0, 1: 0}
        self.current_player = 1 - dealer  # non-dealer leads
        self.go_given = {0: False, 1: False}
        self.done = False

    def get_legal_actions(self, player):
        """Return list of cards the player can legally play (won't exceed 31)."""
        return [c for c in self.remaining[player]
                if card_count(c) + self.running_total <= 31]

    def play_card(self, player, card):
        """Play a card. Returns points scored by this play."""
        assert card in self.remaining[player], f"Card {card} not in hand"
        assert card_count(card) + self.running_total <= 31, "Would exceed 31"

        self.remaining[player].remove(card)
        self.current_sequence.append(card)
        self.played_cards.append((player, card))
        self.running_total += card_count(card)

        points = 0

        # Check 15
        if self.running_total == 15:
            points += 2

        # Check 31
        if self.running_total == 31:
            points += 2

        # Check pairs / three-of-a-kind / four-of-a-kind
        points += self._score_pairs()

        # Check runs
        points += self._score_runs()

        self.scores[player] += points

        # Reset go flags since a card was played
        self.go_given = {0: False, 1: False}

        return points

    def _score_pairs(self):
        """Score pairs from the tail of current_sequence."""
        if len(self.current_sequence) < 2:
            return 0
        seq = self.current_sequence
        last_rank = seq[-1] % 13
        count = 0
        for i in range(len(seq) - 2, -1, -1):
            if seq[i] % 13 == last_rank:
                count += 1
            else:
                break
        # count=1 -> pair (2pts), count=2 -> trips (6pts), count=3 -> quads (12pts)
        return count * (count + 1)

    def _score_runs(self):
        """Score runs from the tail of current_sequence (must be 3+ cards)."""
        if len(self.current_sequence) < 3:
            return 0
        # Check progressively longer suffixes for a run
        best_run = 0
        for length in range(len(self.current_sequence), 2, -1):
            suffix = self.current_sequence[-length:]
            ranks = sorted(c % 13 for c in suffix)
            if all(ranks[i + 1] - ranks[i] == 1 for i in range(len(ranks) - 1)):
                best_run = length
                break  # longest run wins
        return best_run

    def step(self):
        """Determine what needs to happen next.

        Returns:
            (action_type, player) where action_type is 'play', 'go', or 'done'
        """
        # Check if all cards played
        if all(len(self.remaining[p]) == 0 for p in [0, 1]):
            if not self.done:
                # Last card point
                if self.running_total != 31 and self.current_sequence:
                    last_player = self.played_cards[-1][0]
                    self.scores[last_player] += 1
                self.done = True
            return ("done", None)

        p = self.current_player
        legal = self.get_legal_actions(p)
        if legal:
            return ("play", p)
        else:
            return ("go", p)

    def process_go(self, player):
        """Player says 'go' — they cannot play."""
        self.go_given[player] = True
        opponent = 1 - player

        opp_legal = self.get_legal_actions(opponent)
        if self.go_given[opponent] or not opp_legal:
            # Both players blocked — award last card point and reset
            if self.running_total != 31 and self.current_sequence:
                last_player = self.played_cards[-1][0]
                self.scores[last_player] += 1
            self._reset_count()
            # Next lead goes to the player after the one who played last
            if self.played_cards:
                self.current_player = 1 - self.played_cards[-1][0]
        else:
            # Opponent can still play — pass turn to them
            self.current_player = opponent

    def _reset_count(self):
        """Reset running total for next segment."""
        self.running_total = 0
        self.current_sequence = []
        self.go_given = {0: False, 1: False}
