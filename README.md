# Cribbage RL

Trains an optimal cribbage player using deep reinforcement learning (DQN) via self-play.

The agent learns two distinct decisions:
- **Discard**: which 2 of 6 cards to send to the crib (aware of whose crib it is)
- **Pegging**: which card to play during the play phase to maximise points

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

Trains for 100k self-play games and saves the model to `cribbage_dqn.pt`. Evaluates against a random agent every 5k games.

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--num-games` | 100000 | Number of self-play games |
| `--hidden-dim` | 256 | Hidden layer size |
| `--discard-lr` | 1e-4 | Discard network learning rate |
| `--pegging-lr` | 1e-4 | Pegging network learning rate |
| `--epsilon-decay` | 50000 | Steps for epsilon 1.0 → 0.05 |
| `--eval-freq` | 5000 | Evaluate every N games |
| `--save-path` | cribbage_dqn.pt | Model output path |

## Project Structure

```
cribbage/
  cards.py          Card representation and dealing
  scoring.py        Hand scoring (fifteens, pairs, runs, flush, knobs)
  pegging.py        PeggingRound — full pegging phase logic
  game.py           CribbageGame — complete game orchestration
  state.py          State encodings for the neural networks
  agents/
    base.py         BaseAgent interface + RandomAgent
    networks.py     PyTorch Q-networks (MLP)
    dqn_agent.py    DQNAgent — epsilon-greedy, target networks, save/load
  training/
    replay_buffer.py  Experience replay
    trainer.py        Self-play training loop
    evaluate.py       Win-rate evaluation
train.py            Training entry point
```

## Architecture

Two separate DQN networks share a single agent (self-play):

**Discard network** — treated as a contextual bandit (single-step reward):
- Input: 53-dim (52 binary card indicators + 1 crib flag)
- Output: Q-values for all 15 possible discard pairs C(6,2)
- Reward: `hand_score + crib_sign × crib_score` (computed after upcard is revealed)

**Pegging network** — sequential MDP with per-play rewards (γ=0.99):
- Input: 121-dim (remaining cards, played cards, running total, last card rank, game scores)
- Output: Q-values for up to 4 card slots, with illegal actions masked to −∞
- Reward: points scored by each card play (15s, 31s, pairs, runs, last card)

## Card Encoding

Cards are integers 0–51: `card = suit × 13 + rank`
Suits: 0=Spades, 1=Hearts, 2=Clubs, 3=Diamonds
Ranks: 0=Ace, 1–8=2–9, 9=Ten, 10=Jack, 11=Queen, 12=King
