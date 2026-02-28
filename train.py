"""Entry point for training a DQN cribbage agent via self-play."""

import argparse

from cribbage.agents.dqn_agent import DQNAgent
from cribbage.training.trainer import SelfPlayTrainer


def main():
    parser = argparse.ArgumentParser(description="Train a cribbage DQN agent")
    parser.add_argument("--num-games", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--discard-lr", type=float, default=1e-4)
    parser.add_argument("--pegging-lr", type=float, default=1e-4)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=50000)
    parser.add_argument("--target-update-freq", type=int, default=1000)
    parser.add_argument("--eval-freq", type=int, default=5000)
    parser.add_argument("--eval-games", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--save-path", type=str, default="cribbage_dqn.pt")
    parser.add_argument("--load-path", type=str, default=None,
                        help="Checkpoint to resume from (epsilon continues from saved step count)")
    parser.add_argument("--eval-opponent", type=str, default="both",
                        choices=["random", "greedy", "both"],
                        help="Opponent to evaluate against during training (default: both)")
    parser.add_argument("--train-opponent", type=str, default="self",
                        choices=["self", "greedy"],
                        help="Training opponent: 'self' for self-play, 'greedy' to train against GreedyAgent (default: self)")
    args = parser.parse_args()

    agent = DQNAgent(
        discard_lr=args.discard_lr,
        pegging_lr=args.pegging_lr,
        hidden_dim=args.hidden_dim,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
    )

    trainer = SelfPlayTrainer(
        agent=agent,
        num_games=args.num_games,
        batch_size=args.batch_size,
        target_update_freq=args.target_update_freq,
        eval_freq=args.eval_freq,
        eval_games=args.eval_games,
        gamma=args.gamma,
        eval_opponent=args.eval_opponent,
        train_opponent=args.train_opponent,
        save_path=args.save_path,
    )

    if args.load_path:
        agent.load(args.load_path)
        print(f"  Loaded checkpoint: {args.load_path}")

    opponent_label = "self-play" if args.train_opponent == "self" else f"vs {args.train_opponent}"
    print(f"Starting training ({opponent_label})...")
    print(f"  Games: {args.num_games}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Discard LR: {args.discard_lr}, Pegging LR: {args.pegging_lr}")
    print(f"  Epsilon: {args.epsilon_start} -> {args.epsilon_end} (decay={args.epsilon_decay})")
    print(f"  Train opponent: {args.train_opponent}")
    print()

    trainer.train()

    agent.save(args.save_path)
    print(f"\nModel saved to {args.save_path}")

    # Final evaluation
    agent.training = False
    from cribbage.training.evaluate import evaluate_vs_random, evaluate_vs_greedy

    print("\nFinal evaluation (1000 games each):")
    if args.eval_opponent in ("random", "both"):
        r = evaluate_vs_random(agent, num_games=1000)
        print(f"  vs Random — win rate: {r['win_rate']:.3f}  score diff: {r['avg_score_diff']:+.1f}  hands/game: {r['avg_hands_per_game']:.1f}")
    if args.eval_opponent in ("greedy", "both"):
        r = evaluate_vs_greedy(agent, num_games=1000)
        print(f"  vs Greedy — win rate: {r['win_rate']:.3f}  score diff: {r['avg_score_diff']:+.1f}  hands/game: {r['avg_hands_per_game']:.1f}")


if __name__ == "__main__":
    main()
