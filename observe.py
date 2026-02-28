"""Observe trained agent decisions: deals, discards, pegging, and scoring.

Writes a human-readable log of complete hands to a file.

Usage:
    python observe.py                                      # random agent
    python observe.py --load-path cribbage_dqn.pt         # trained DQN
    python observe.py --load-path model.pt --num-games 5 --num-hands 4 --output games.txt
"""

import argparse

from cribbage.cards import deal, show_hand
from cribbage.scoring import score
from cribbage.pegging import PeggingRound
from cribbage.agents.base import RandomAgent, DISCARD_COMBOS
from cribbage.agents.dqn_agent import DQNAgent


def card_str(card):
    return show_hand([card])[0]


def cards_str(cards):
    return "  ".join(show_hand(cards))


def _pegging_point_note(pts, total, score_before, pegging):
    """Human-readable label for why points were scored."""
    if pts == 0:
        return ""
    notes = []
    if total == 15:
        notes.append("fifteen")
    if total == 31:
        notes.append("thirty-one")
    pair_pts = pegging._score_pairs()
    if pair_pts == 2:
        notes.append("pair")
    elif pair_pts == 6:
        notes.append("three of a kind")
    elif pair_pts == 12:
        notes.append("four of a kind")
    run_pts = pegging._score_runs()
    if run_pts >= 3:
        notes.append(f"run of {run_pts}")
    return "  (" + ", ".join(notes) + ")" if notes else ""


def observe_hand(agent, dealer, scores, lines, hand_num):
    """Play one hand with verbose logging. Returns (winner_or_None, new_scores, new_dealer)."""
    target = 121

    lines.append(f"\n--- Hand {hand_num} (P{dealer} dealing) ---")
    lines.append(f"Scores before: P0={scores[0]}, P1={scores[1]}")

    # Deal
    p0_cards, p1_cards, upcard, _ = deal()
    hands = {0: sorted(p0_cards), 1: sorted(p1_cards)}
    lines.append(f"P0 dealt:  {cards_str(hands[0])}")
    lines.append(f"P1 dealt:  {cards_str(hands[1])}")

    # Nibs — score update happens before discards, but we log it after
    # so the display matches the real information flow (agents never see the upcard during discards)
    nibs_note = None
    if upcard % 13 == 10:
        scores[dealer] += 2
        nibs_note = f"Nibs! Upcard is a Jack — P{dealer} +2"
        if scores[dealer] >= target:
            lines.append(nibs_note)
            lines.append(f"P{dealer} wins on nibs!")
            return dealer, scores, dealer

    # Discard phase
    lines.append("\nDiscards:")
    crib = []
    kept_hands = {}
    for p in [0, 1]:
        is_my_crib = (p == dealer)
        crib_label = "my crib " if is_my_crib else "opp crib"

        # Show Q-values if DQN agent
        if isinstance(agent, DQNAgent):
            ranked = agent.discard_qvalues(hands[p], is_my_crib)
            lines.append(f"  P{p} ({crib_label}) Q-values (top 3):")
            chosen_idx = ranked[0][0]
            for rank, (idx, qval) in enumerate(ranked[:3], 1):
                combo = DISCARD_COMBOS[idx]
                kept_preview = [hands[p][i] for i in range(6) if i not in combo]
                marker = " ←" if rank == 1 else ""
                lines.append(f"    #{rank} keep {cards_str(kept_preview)}  Q={qval:+.2f}{marker}")
            discard_indices = DISCARD_COMBOS[chosen_idx]
        else:
            discard_indices = agent.choose_discard(hands[p], is_my_crib)

        discarded = [hands[p][i] for i in discard_indices]
        kept = [hands[p][i] for i in range(6) if i not in discard_indices]
        crib.extend(discarded)
        kept_hands[p] = kept

        lines.append(f"  P{p} ({crib_label}) → kept: {cards_str(kept)}  | discarded: {cards_str(discarded)}")

    lines.append(f"  Crib: {cards_str(crib)}")
    lines.append(f"\nUpcard: {card_str(upcard)}")
    if nibs_note:
        lines.append(nibs_note)

    # Pegging phase
    lines.append("\nPegging:")
    pegging = PeggingRound(kept_hands, dealer)
    peg_scores_before = {0: 0, 1: 0}
    winner = None

    while True:
        action_type, player = pegging.step()

        if action_type == "done":
            break

        elif action_type == "go":
            lines.append(f"  P{player}: GO")
            before = {p: pegging.scores[p] for p in [0, 1]}
            pegging.process_go(player)
            for p in [0, 1]:
                gained = pegging.scores[p] - before[p]
                if gained > 0:
                    lines.append(f"  P{p}: +{gained}  (last card / go)")
            for p in [0, 1]:
                if scores[p] + pegging.scores[p] >= target:
                    scores[p] += pegging.scores[p]
                    winner = p
                    break
            if winner is not None:
                break

        elif action_type == "play":
            legal = pegging.get_legal_actions(player)
            opp = 1 - player

            chosen_card = agent.choose_pegging_card(
                pegging.remaining[player], legal, pegging,
                my_score=scores[player] + pegging.scores[player],
                opp_score=scores[opp] + pegging.scores[opp],
            )

            score_before = pegging.scores[player]
            pts = pegging.play_card(player, chosen_card)
            note = _pegging_point_note(pts, pegging.running_total, score_before, pegging)
            pts_str = f"+{pts}" if pts > 0 else " 0"
            lines.append(
                f"  P{player}: {card_str(chosen_card):4s} | total={pegging.running_total:2d} | {pts_str}{note}"
            )

            if scores[player] + pegging.scores[player] >= target:
                scores[player] += pegging.scores[player]
                winner = player
                break

            if pegging.running_total == 31:
                lines.append("  -- reset (31) --")
                pegging._reset_count()

            pegging.current_player = 1 - player

    if winner is None:
        lines.append(f"  Pegging totals: P0=+{pegging.scores[0]}, P1=+{pegging.scores[1]}")
        for p in [0, 1]:
            scores[p] += pegging.scores[p]
            if scores[p] >= target:
                winner = p
                break

    # Hand and crib scoring
    if winner is None:
        lines.append("\nScoring:")
        for p in [1 - dealer, dealer]:
            hand_pts = score(kept_hands[p], upcard, crib=False)
            scores[p] += hand_pts
            lines.append(f"  P{p} hand  [{cards_str(kept_hands[p])}] + {card_str(upcard)} : {hand_pts} pts")
            if scores[p] >= target:
                winner = p
                break

        if winner is None:
            crib_pts = score(crib, upcard, crib=True)
            scores[dealer] += crib_pts
            lines.append(f"  P{dealer} crib  [{cards_str(crib)}] + {card_str(upcard)} : {crib_pts} pts")
            if scores[dealer] >= target:
                winner = dealer

    lines.append(f"\nScores after hand {hand_num}: P0={scores[0]}, P1={scores[1]}")
    if winner is not None:
        lines.append(f"*** P{winner} WINS ***")

    return winner, scores, 1 - dealer


def observe_game(agent, game_num, num_hands, lines):
    """Observe one game, logging up to num_hands hands."""
    lines.append(f"\n{'='*50}")
    lines.append(f"=== GAME {game_num} ===")
    lines.append(f"{'='*50}")

    scores = {0: 0, 1: 0}
    dealer = 0
    hand_num = 0

    while max(scores.values()) < 121:
        hand_num += 1
        if hand_num <= num_hands:
            winner, scores, dealer = observe_hand(agent, dealer, scores, lines, hand_num)
        else:
            # Play remaining hands silently to find the winner
            from cribbage.game import CribbageGame
            game = CribbageGame(agent, agent)
            game.scores = dict(scores)
            game.dealer = dealer
            final_winner = game.play_game()
            scores = game.scores
            lines.append(f"\n[Hands {hand_num}+ played silently]")
            lines.append(f"Final scores: P0={scores[0]}, P1={scores[1]}")
            lines.append(f"*** P{final_winner} WINS ***")
            return

        if winner is not None:
            return
        hand_num_after = hand_num  # already incremented in loop

    lines.append(f"Final scores: P0={scores[0]}, P1={scores[1]}")


def main():
    parser = argparse.ArgumentParser(description="Observe cribbage agent decisions")
    parser.add_argument("--load-path", type=str, default=None,
                        help="Path to trained DQN checkpoint (uses RandomAgent if omitted)")
    parser.add_argument("--num-games", type=int, default=3,
                        help="Number of games to observe")
    parser.add_argument("--num-hands", type=int, default=3,
                        help="Number of hands per game to log in detail")
    parser.add_argument("--output", type=str, default="observe.txt",
                        help="Output file path")
    args = parser.parse_args()

    if args.load_path:
        agent = DQNAgent()
        agent.load(args.load_path)
        agent.training = False
        agent_name = f"DQN ({args.load_path})"
    else:
        agent = RandomAgent()
        agent_name = "RandomAgent"

    lines = [
        f"Cribbage Observer",
        f"Agent: {agent_name}",
        f"Games: {args.num_games}, Hands logged per game: {args.num_hands}",
    ]

    for game_num in range(1, args.num_games + 1):
        observe_game(agent, game_num, args.num_hands, lines)

    output = "\n".join(lines) + "\n"
    with open(args.output, "w") as f:
        f.write(output)

    print(f"Wrote {len(lines)} lines to {args.output}")


if __name__ == "__main__":
    main()
