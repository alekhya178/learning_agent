# Double Inverted Pendulum RL Environment

This project implements a custom 2D physics-based reinforcement learning environment for a Double Inverted Pendulum using `pymunk` and `pygame`. It trains a Proximal Policy Optimization (PPO) agent using `stable-baselines3` to balance two interconnected poles on a moving cart.

## Environment Design

The environment is built from scratch conforming to the OpenAI Gym interface:
- **Physics Engine**: `pymunk` handles the rigid body dynamics. A `Space` is created with gravity pointing downwards. The system consists of:
  - **Cart**: A box (50x30 units, mass 1.0) constrained to a horizontal track using a `GrooveJoint`.
  - **Pole 1**: Connected to the cart via a `PivotJoint` (length 100 units, mass 0.1).
  - **Pole 2**: Connected to the top of Pole 1 via a `PivotJoint` (length 100 units, mass 0.1).
- **Observation Space**: A continuous 6-dimensional vector representing:
  - Cart Position (x)
  - Cart Velocity (vx)
  - Pole 1 Angle (theta1)
  - Pole 1 Angular Velocity (omega1)
  - Pole 2 Angle (theta2)
  - Pole 2 Angular Velocity (omega2)
- **Action Space**: A 1-dimensional continuous vector representing the force applied to the cart (normalized between -1.0 and 1.0).
- **Visualization**: Handled by `pygame`, rendering the shapes mapped from `pymunk` coordinates.

## Reward Function Design

The core of the reinforcement learning process depends heavily on the reward function. We evaluate two approaches:

### Baseline Reward
The simplest goal is to keep both poles upright. The reward is calculated as:
`reward = cos(theta1) + cos(theta2)`
This gives a maximum reward of 2 when both poles are perfectly vertical. However, this is a sparse reward and makes learning slow and unstable since the agent doesn't get guided on how to achieve stability safely.

### Shaped Reward
To help the agent learn faster and behave more predictably, we shape the reward by adding penalties for undesirable behaviors:
`reward = (cos(theta1) + cos(theta2)) - (abs(cart_x) * 0.1) - ((omega1^2 + omega2^2) * 0.01) - ((action^2) * 0.001)`

**Rationale for each term:**
1. **Upright Bonus (Core Goal)**: `+ (cos(theta1) + cos(theta2))`. The fundamental objective.
2. **Center Penalty**: `- abs(cart_x) * 0.1`. Discourages the cart from drifting towards the edges of the screen, ensuring the agent doesn't just run away from falling poles.
3. **Velocity Penalty**: `- (omega1^2 + omega2^2) * 0.01`. Penalises squared angular velocities — this grows much faster as poles spin wildly, giving the agent a stronger signal to damp oscillations before they escalate.
4. **Action Penalty**: `- (action^2) * 0.001`. Discourages excessive, erratic force applications, promoting energy efficiency and smoother control.

## How to Run

### 1. Build the Docker Image
Ensure you have Docker and docker-compose installed. Run the following command in the root directory:
```bash
docker-compose build
```

### 2. Training
To train the agent using the shaped reward (or baseline by editing docker-compose.yml):
```bash
docker-compose run train
```
This will train the agent and save the model to `models/ppo_model.zip`, and log training metrics to the `logs/` directory.

### 3. Evaluation
To evaluate the trained model and view the agent's performance:
```bash
docker-compose run evaluate
```
*(Note: If you are running Docker on Windows/macOS, you may need to configure an X server like VcXsrv/XQuartz and set the `DISPLAY` environment variable for the Pygame window to appear).*

## Results
The repository includes:
- `reward_comparison.png`: Comparing the learning curves of Baseline vs Shaped rewards.
- `media/agent_initial.gif`: Showing early training performance.
- `media/agent_final.gif`: Showing fully trained performance.
