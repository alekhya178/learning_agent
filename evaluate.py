import argparse
import os
from stable_baselines3 import PPO
from environment import DoublePendulumEnv
import imageio

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--reward_type', type=str, default='shaped')
    parser.add_argument('--save_gif', type=str, default='')
    args = parser.parse_args()

    if os.environ.get('SDL_VIDEODRIVER') == 'dummy' or args.save_gif:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'

    env = DoublePendulumEnv(reward_type=args.reward_type)
    model = PPO.load(args.model_path, env=env)

    obs = env.reset()
    frames = []

    for _ in range(500):  # Run for 500 steps to keep gif reasonable size
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        
        if args.save_gif:
            frame = env.render(mode='rgb_array')
            if frame is not None:
                frames.append(frame)
        else:
            env.render(mode='human')
            
        if done:
            obs = env.reset()

    env.close()

    if args.save_gif and frames:
        os.makedirs(os.path.dirname(args.save_gif), exist_ok=True)
        imageio.mimsave(args.save_gif, frames, fps=60)
        print(f"Saved GIF to {args.save_gif}")

if __name__ == "__main__":
    main()
