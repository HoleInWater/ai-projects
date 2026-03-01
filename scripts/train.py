#!/usr/bin/env python3
import asyncio
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from trainer.automation import SnowRiderController
from trainer.engine import DQNTrainer
from config.settings import config


async def main():
    parser = argparse.ArgumentParser(description='Train Snow Rider 3D AI')
    parser.add_argument('--headless', action='store_true', default=True, help='Run browser in headless mode')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes to train')
    parser.add_argument('--max-steps', type=int, default=10000, help='Max steps per episode')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Snow Rider 3D - AI Training")
    print("=" * 60)
    
    state_shape = (config.OBS_STACK_SIZE, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    n_actions = 6
    
    print(f"\nState shape: {state_shape}")
    print(f"Actions: {n_actions}")
    print(f"Episodes: {args.episodes}")
    print(f"Max steps per episode: {args.max_steps}")
    
    agent = DQNTrainer(state_shape=state_shape, n_actions=n_actions)
    controller = SnowRiderController(headless=args.headless)
    
    print("\nInitializing browser...")
    await controller.initialize()
    
    print("\nStarting training...")
    for episode in range(args.episodes):
        print(f"\nEpisode {episode + 1}/{args.episodes}")
        
        episode_reward, steps, score = await controller.run_episode(
            agent,
            max_steps=args.max_steps
        )
        
        stats = agent.get_stats()
        print(f"  Steps: {steps}")
        print(f"  Score: {score}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Best Score: {stats['best_score']}")
        print(f"  Avg Score: {stats['avg_score_100']:.2f}")
        
        if agent.total_timesteps % config.MODEL['SAVE_FREQ'] == 0:
            checkpoint = agent.save_checkpoint()
            print(f"  Checkpoint saved: {checkpoint}")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best score achieved: {agent.best_score}")
    print("=" * 60)
    
    await controller.close()


if __name__ == "__main__":
    asyncio.run(main())
