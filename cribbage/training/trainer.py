import numpy as np
import torch
import torch.nn as nn

from ..cards import deal
from ..scoring import score
from ..pegging import PeggingRound
from ..state import encode_discard_state, encode_pegging_state
from ..agents.base import DISCARD_COMBOS, GreedyAgent
from .replay_buffer import ReplayBuffer
from .evaluate import evaluate_vs_random, evaluate_vs_greedy


class SelfPlayTrainer:
    """Self-play DQN trainer for cribbage.

    Both players share the same DQN agent. Experiences from both sides
    are collected into shared replay buffers for maximum data efficiency.

    Discard decisions are treated as a contextual bandit (single-step, done=True).
    Pegging decisions are a sequential MDP with per-play rewards.
    """

    def __init__(
        self,
        agent,
        num_games=100000,
        batch_size=64,
        target_update_freq=1000,
        eval_freq=5000,
        eval_games=500,
        discard_buffer_size=200000,
        pegging_buffer_size=500000,
        gamma=0.99,
        eval_opponent="both",
        train_opponent="self",
        save_path=None,
    ):
        self.agent = agent
        self.num_games = num_games
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.eval_freq = eval_freq
        self.eval_games = eval_games
        self.gamma = gamma
        self.eval_opponent = eval_opponent  # "random", "greedy", or "both"
        self.train_opponent = train_opponent  # "self" or "greedy"
        self.save_path = save_path
        self.opponent = GreedyAgent() if train_opponent == "greedy" else None

        self.discard_buffer = ReplayBuffer(discard_buffer_size)
        self.pegging_buffer = ReplayBuffer(pegging_buffer_size)

        self.history = {
            "discard_loss": [],
            "pegging_loss": [],
            "win_rate_random": [],
            "win_rate_greedy": [],
            "avg_score_diff": [],
        }

    def train(self):
        """Run the full self-play training loop."""
        for game_idx in range(self.num_games):
            self._play_and_collect(game_idx)

            # Train discard network
            if len(self.discard_buffer) >= self.batch_size:
                loss = self._update_discard()
                if game_idx % 100 == 0:
                    self.history["discard_loss"].append(loss)

            # Train pegging network
            if len(self.pegging_buffer) >= self.batch_size:
                loss = self._update_pegging()
                if game_idx % 100 == 0:
                    self.history["pegging_loss"].append(loss)

            # Sync target networks
            if game_idx % self.target_update_freq == 0:
                self.agent.sync_target_networks()

            # Evaluate
            if game_idx % self.eval_freq == 0:
                self.agent.training = False
                r_rand = evaluate_vs_random(self.agent, self.eval_games) \
                    if self.eval_opponent in ("random", "both") else None
                r_grdy = evaluate_vs_greedy(self.agent, self.eval_games) \
                    if self.eval_opponent in ("greedy", "both") else None
                self.agent.training = True

                if r_rand is not None:
                    self.history["win_rate_random"].append(r_rand["win_rate"])
                    self.history["avg_score_diff"].append(r_rand["avg_score_diff"])
                if r_grdy is not None:
                    self.history["win_rate_greedy"].append(r_grdy["win_rate"])

                eps_d = self.agent._epsilon(self.agent.discard_steps)
                eps_p = self.agent._epsilon(self.agent.pegging_steps)
                parts = [f"Game {game_idx:>6d}"]
                if r_rand is not None:
                    parts.append(f"vs Random: {r_rand['win_rate']:.3f}")
                if r_grdy is not None:
                    parts.append(f"vs Greedy: {r_grdy['win_rate']:.3f}")
                ref = r_rand or r_grdy
                parts += [
                    f"Score diff: {ref['avg_score_diff']:+.1f}",
                    f"Eps(d/p): {eps_d:.3f}/{eps_p:.3f}",
                    f"Buf(d/p): {len(self.discard_buffer)}/{len(self.pegging_buffer)}",
                ]
                print(" | ".join(parts))

                # Periodic checkpoint
                if self.save_path:
                    self.agent.save(self.save_path)

    def _get_agent_for(self, player):
        """Return the agent that controls the given player.

        In self-play both players use self.agent.
        With a train_opponent, player 0 is the DQN and player 1 is the opponent.
        """
        if self.opponent is not None and player == 1:
            return self.opponent
        return self.agent

    def _is_learning_player(self, player):
        """Whether this player's experiences should go into the replay buffers."""
        if self.opponent is not None:
            return player == 0
        return True  # self-play: both players contribute

    def _play_and_collect(self, game_idx):
        """Play one full game and collect experiences for learning player(s)."""
        scores = {0: 0, 1: 0}
        dealer = game_idx % 2  # alternate starting dealer
        target = 121

        while max(scores.values()) < target:
            # Deal
            p0_cards, p1_cards, upcard, _ = deal()
            hands = {0: sorted(p0_cards), 1: sorted(p1_cards)}

            # Nibs
            if upcard % 13 == 10:
                scores[dealer] += 2
                if scores[dealer] >= target:
                    break

            # --- Discard phase ---
            crib = []
            kept_hands = {}
            discard_experiences = {}

            for p in [0, 1]:
                is_my_crib = (p == dealer)
                agent_p = self._get_agent_for(p)
                discard_indices = agent_p.choose_discard(hands[p], is_my_crib)

                discarded = [hands[p][i] for i in discard_indices]
                kept = [hands[p][i] for i in range(6) if i not in discard_indices]
                crib.extend(discarded)
                kept_hands[p] = kept

                if self._is_learning_player(p):
                    state = encode_discard_state(hands[p], is_my_crib)
                    action_idx = DISCARD_COMBOS.index(discard_indices)
                    discard_experiences[p] = {
                        "state": state,
                        "action": action_idx,
                    }

            # Compute discard rewards after both players discard
            # Reward = hand_score + crib_sign * crib_score
            for p in [0, 1]:
                if not self._is_learning_player(p):
                    continue
                hand_pts = score(kept_hands[p], upcard, crib=False)
                crib_pts = score(crib, upcard, crib=True)
                crib_sign = 1.0 if (p == dealer) else -1.0
                reward = hand_pts + crib_sign * crib_pts

                self.discard_buffer.push(
                    state=discard_experiences[p]["state"],
                    action=discard_experiences[p]["action"],
                    reward=reward,
                    next_state=np.zeros(53, dtype=np.float32),  # terminal
                    done=1.0,
                )

            # --- Pegging phase ---
            pegging = PeggingRound(kept_hands, dealer)
            # Track per-player pegging transitions
            pending = {0: None, 1: None}  # pending (state, action) awaiting reward

            while True:
                action_type, player = pegging.step()

                if action_type == "done":
                    # Close any pending transitions for learning players
                    for p in [0, 1]:
                        if pending[p] is not None and self._is_learning_player(p):
                            terminal_state = np.zeros(121, dtype=np.float32)
                            self.pegging_buffer.push(
                                state=pending[p]["state"],
                                action=pending[p]["action"],
                                reward=pending[p]["reward"],
                                next_state=terminal_state,
                                done=1.0,
                            )
                        pending[p] = None
                    # Add pegging scores to game scores
                    for p in [0, 1]:
                        scores[p] += pegging.scores[p]
                    break

                elif action_type == "go":
                    pegging.process_go(player)
                    # Go can award points — check for win
                    for p in [0, 1]:
                        if scores[p] + pegging.scores[p] >= target:
                            scores[p] += pegging.scores[p]
                            break

                elif action_type == "play":
                    legal = pegging.get_legal_actions(player)
                    opp = 1 - player
                    agent_p = self._get_agent_for(player)

                    # Get action
                    chosen_card = agent_p.choose_pegging_card(
                        pegging.remaining[player], legal, pegging,
                        my_score=scores[player] + pegging.scores[player],
                        opp_score=scores[opp] + pegging.scores[opp],
                    )
                    action_idx = pegging.remaining[player].index(chosen_card)

                    # Play the card
                    points = pegging.play_card(player, chosen_card)

                    # Only track transitions for learning players
                    if self._is_learning_player(player):
                        peg_state = encode_pegging_state(
                            my_remaining=pegging.remaining[player],
                            all_played_cards=pegging.played_cards,
                            current_sequence=pegging.current_sequence,
                            running_total=pegging.running_total,
                            my_score=scores[player] + pegging.scores[player],
                            opp_score=scores[opp] + pegging.scores[opp],
                        )

                        if pending[player] is not None:
                            self.pegging_buffer.push(
                                state=pending[player]["state"],
                                action=pending[player]["action"],
                                reward=pending[player]["reward"],
                                next_state=peg_state,
                                done=0.0,
                            )

                        pending[player] = {
                            "state": peg_state,
                            "action": action_idx,
                            "reward": float(points),
                        }

                    # Check for win during pegging
                    if scores[player] + pegging.scores[player] >= target:
                        scores[player] += pegging.scores[player]
                        break

                    # If hit 31, reset
                    if pegging.running_total == 31:
                        pegging._reset_count()

                    pegging.current_player = 1 - player

            # Hand scoring (non-dealer first, then dealer, then crib)
            if max(scores.values()) < target:
                for p in [1 - dealer, dealer]:
                    hand_pts = score(kept_hands[p], upcard, crib=False)
                    scores[p] += hand_pts
                    if scores[p] >= target:
                        break

                if max(scores.values()) < target:
                    crib_pts = score(crib, upcard, crib=True)
                    scores[dealer] += crib_pts

            dealer = 1 - dealer

    def _update_discard(self):
        """One DQN update step for the discard network."""
        states, actions, rewards, next_states, dones = self.discard_buffer.sample(
            self.batch_size
        )

        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        # Discard is single-step (done=True always), so no next-state Q needed

        # Current Q-values for chosen actions
        q_values = (
            self.agent.discard_q(states_t)
            .gather(1, actions_t.unsqueeze(1))
            .squeeze(1)
        )

        # Target is just the immediate reward (contextual bandit)
        target = rewards_t

        loss = nn.MSELoss()(q_values, target)
        self.agent.discard_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.discard_q.parameters(), max_norm=1.0)
        self.agent.discard_optimizer.step()
        return loss.item()

    def _update_pegging(self):
        """One DQN update step for the pegging network."""
        states, actions, rewards, next_states, dones = self.pegging_buffer.sample(
            self.batch_size
        )

        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones)

        # Current Q-values for chosen actions
        q_values = (
            self.agent.pegging_q(states_t)
            .gather(1, actions_t.unsqueeze(1))
            .squeeze(1)
        )

        # Target Q-values using target network
        with torch.no_grad():
            next_q = self.agent.pegging_target(next_states_t).max(1)[0]
            target = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = nn.MSELoss()(q_values, target)
        self.agent.pegging_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.agent.pegging_q.parameters(), max_norm=1.0
        )
        self.agent.pegging_optimizer.step()
        return loss.item()
