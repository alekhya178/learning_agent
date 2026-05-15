import argparse
import os
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from environment import DoublePendulumEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=100000)
    parser.add_argument('--reward_type', type=str, default='shaped', choices=['baseline', 'shaped'])
    parser.add_argument('--save_path', type=str, default='models/ppo_model.zip')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    env = DoublePendulumEnv(reward_type=args.reward_type)
    
    # Monitor appends .monitor.csv automatically
    log_path = os.path.join('logs', f"{args.reward_type}")
    env = Monitor(env, log_path)

    model = PPO('MlpPolicy', env, verbose=1)
    
    print(f"Training PPO with {args.reward_type} reward for {args.timesteps} timesteps...")
    model.learn(total_timesteps=args.timesteps)
    
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}")
    env.close()

if __name__ == "__main__":
    main()
