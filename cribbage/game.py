from .cards import deal
from .scoring import score
from .pegging import PeggingRound


class CribbageGame:
    """Manages a full game of cribbage to 121 points.

    Phases per hand:
    1. Deal (6 cards each)
    2. Nibs check (Jack upcard = 2 pts to dealer)
    3. Discard (each player discards 2 to the crib)
    4. Pegging (alternating plays, non-dealer leads)
    5. Hand scoring (non-dealer first, then dealer, then crib)
    """

    def __init__(self, agent0, agent1, target=121):
        self.agents = {0: agent0, 1: agent1}
        self.scores = {0: 0, 1: 0}
        self.dealer = 0
        self.target = target
        self.hands_played = 0

    def play_game(self):
        """Play a full game. Returns winner (0 or 1)."""
        while max(self.scores.values()) < self.target:
            winner = self.play_hand()
            if winner is not None:
                return winner
            self.dealer = 1 - self.dealer
            self.hands_played += 1
        return 0 if self.scores[0] >= self.target else 1

    def play_hand(self):
        """Play one hand. Returns winner if someone hits target, else None."""
        # 1. Deal
        p0_cards, p1_cards, upcard, _ = deal()
        hands = {0: sorted(p0_cards), 1: sorted(p1_cards)}

        # 2. Nibs — if upcard is a Jack, dealer gets 2 pts
        if upcard % 13 == 10:  # Jack
            self.scores[self.dealer] += 2
            if self.scores[self.dealer] >= self.target:
                return self.dealer

        # 3. Discard phase (simultaneous)
        crib = []
        kept_hands = {}
        for p in [0, 1]:
            is_my_crib = (p == self.dealer)
            discard_indices = self.agents[p].choose_discard(hands[p], is_my_crib)
            discarded = [hands[p][i] for i in discard_indices]
            kept = [hands[p][i] for i in range(6) if i not in discard_indices]
            crib.extend(discarded)
            kept_hands[p] = kept

        # 4. Pegging phase
        pegging = PeggingRound(kept_hands, self.dealer)
        winner = self._run_pegging(pegging)
        if winner is not None:
            return winner

        # 5. Hand scoring — non-dealer first, then dealer, then crib
        for p in [1 - self.dealer, self.dealer]:
            hand_score = score(kept_hands[p], upcard, crib=False)
            self.scores[p] += hand_score
            if self.scores[p] >= self.target:
                return p

        crib_score = score(crib, upcard, crib=True)
        self.scores[self.dealer] += crib_score
        if self.scores[self.dealer] >= self.target:
            return self.dealer

        return None

    def _run_pegging(self, pegging):
        """Drive the pegging phase, asking agents for card choices.

        Points accumulate in pegging.scores and are added to game scores
        at the end. Mid-pegging win checks use the combined total.
        """
        while True:
            action_type, player = pegging.step()

            if action_type == "done":
                break

            elif action_type == "go":
                pegging.process_go(player)
                # Go can award points — check for win
                for p in [0, 1]:
                    if self.scores[p] + pegging.scores[p] >= self.target:
                        self.scores[p] += pegging.scores[p]
                        return p

            elif action_type == "play":
                legal = pegging.get_legal_actions(player)
                opp = 1 - player
                chosen_card = self.agents[player].choose_pegging_card(
                    pegging.remaining[player], legal, pegging,
                    my_score=self.scores[player] + pegging.scores[player],
                    opp_score=self.scores[opp] + pegging.scores[opp],
                )
                pegging.play_card(player, chosen_card)

                # Check for win during pegging
                if self.scores[player] + pegging.scores[player] >= self.target:
                    self.scores[player] += pegging.scores[player]
                    return player

                # If hit 31, reset the count
                if pegging.running_total == 31:
                    pegging._reset_count()

                pegging.current_player = 1 - player

        # Add all pegging scores to game scores
        for p in [0, 1]:
            self.scores[p] += pegging.scores[p]
            if self.scores[p] >= self.target:
                return p
        return None
