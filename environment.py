import gym
from gym import spaces
import numpy as np
import pymunk
import pygame
import math

class DoublePendulumEnv(gym.Env):
    metadata = {'render.modes': ['human', 'rgb_array']}

    def __init__(self, reward_type='shaped'):
        super(DoublePendulumEnv, self).__init__()
        
        self.reward_type = reward_type
        
        # Action space: Continuous force [-1.0, 1.0] applied to the cart
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # Observation space: (cart_x, cart_vx, theta1, omega1, theta2, omega2)
        high = np.array([np.inf]*6, dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)
        
        # Physics setup
        self.dt = 1.0 / 60.0
        self.screen_width = 800
        self.screen_height = 600
        
        self.cart_mass = 1.0
        self.cart_size = (50, 30)
        self.pole_mass = 0.1
        self.pole_length = 100
        self.pole_thickness = 10
        self.max_force = 1000.0
        
        self.screen = None
        self.clock = None
        self.space = None
        
        # Don't call reset in init if stable-baselines3 wraps it, but the instruction says:
        # "Call self.reset() to create the initial physical objects."
        self.reset()
        
    def reset(self):
        self.space = pymunk.Space()
        self.space.gravity = (0.0, -900.0) # Gravity points downwards
        
        center_x = self.screen_width / 2
        center_y = self.screen_height / 2
        
        # Create cart
        moment = pymunk.moment_for_box(self.cart_mass, self.cart_size)
        self.cart_body = pymunk.Body(self.cart_mass, moment)
        self.cart_body.position = (center_x, center_y)
        self.cart_shape = pymunk.Poly.create_box(self.cart_body, self.cart_size)
        self.cart_shape.friction = 0.0
        self.cart_shape.filter = pymunk.ShapeFilter(group=1)
        
        # Constrain cart to horizontal line
        static_body = self.space.static_body
        self.groove_joint = pymunk.GrooveJoint(
            static_body, self.cart_body, 
            (0, center_y), (self.screen_width, center_y), 
            (0, 0)
        )
        
        # Create Pole 1
        moment1 = pymunk.moment_for_segment(self.pole_mass, (0, 0), (0, self.pole_length), self.pole_thickness)
        self.pole1_body = pymunk.Body(self.pole_mass, moment1)
        self.pole1_body.position = (center_x, center_y)
        self.pole1_body.angle = np.random.uniform(-0.05, 0.05)
        self.pole1_shape = pymunk.Segment(self.pole1_body, (0, 0), (0, self.pole_length), self.pole_thickness)
        self.pole1_shape.filter = pymunk.ShapeFilter(group=1)
        
        # Connect cart and pole 1
        self.pivot1 = pymunk.PivotJoint(self.cart_body, self.pole1_body, (0, 0), (0, 0))
        self.pivot1.collide_bodies = False
        
        # Create Pole 2
        moment2 = pymunk.moment_for_segment(self.pole_mass, (0, 0), (0, self.pole_length), self.pole_thickness)
        self.pole2_body = pymunk.Body(self.pole_mass, moment2)
        
        pole1_end_x = self.pole1_body.position.x - self.pole_length * math.sin(self.pole1_body.angle)
        pole1_end_y = self.pole1_body.position.y + self.pole_length * math.cos(self.pole1_body.angle)
        
        self.pole2_body.position = (pole1_end_x, pole1_end_y)
        self.pole2_body.angle = self.pole1_body.angle + np.random.uniform(-0.05, 0.05)
        self.pole2_shape = pymunk.Segment(self.pole2_body, (0, 0), (0, self.pole_length), self.pole_thickness)
        self.pole2_shape.filter = pymunk.ShapeFilter(group=1)
        
        # Connect pole 1 and pole 2
        self.pivot2 = pymunk.PivotJoint(self.pole1_body, self.pole2_body, (0, self.pole_length), (0, 0))
        self.pivot2.collide_bodies = False
        
        self.space.add(
            self.cart_body, self.cart_shape,
            self.pole1_body, self.pole1_shape,
            self.pole2_body, self.pole2_shape,
            self.groove_joint, self.pivot1, self.pivot2
        )
        
        self.steps = 0
        return self._get_obs()
        
    def _get_obs(self):
        cart_x = self.cart_body.position.x - (self.screen_width / 2)
        cart_vx = self.cart_body.velocity.x
        
        theta1 = self.pole1_body.angle
        omega1 = self.pole1_body.angular_velocity
        theta2 = self.pole2_body.angle
        omega2 = self.pole2_body.angular_velocity
        
        # Normalize angles to [-pi, pi]
        theta1 = (theta1 + np.pi) % (2 * np.pi) - np.pi
        theta2 = (theta2 + np.pi) % (2 * np.pi) - np.pi
        
        return np.array([cart_x, cart_vx, theta1, omega1, theta2, omega2], dtype=np.float32)

    def step(self, action):
        force = np.clip(action[0], -1.0, 1.0) * self.max_force
        self.cart_body.apply_force_at_local_point((force, 0), (0, 0))
        
        self.space.step(self.dt)
        self.steps += 1
        
        obs = self._get_obs()
        cart_x, cart_vx, theta1, omega1, theta2, omega2 = obs
        
        baseline_reward = math.cos(theta1) + math.cos(theta2)
        
        if self.reward_type == 'baseline':
            reward = baseline_reward
        else: # shaped
            upright_bonus = baseline_reward
            center_penalty = abs(cart_x) * 0.1
            velocity_penalty = (omega1**2 + omega2**2) * 0.01
            action_penalty = (action[0]**2) * 0.001
            reward = upright_bonus - center_penalty - velocity_penalty - action_penalty
            
        done = False
        if abs(theta1) > np.pi / 2 or abs(theta2) > np.pi / 2:
            done = True
        elif abs(cart_x) > self.screen_width / 2:
            done = True
            
        if self.steps >= 1000:
            done = True
            
        return obs, reward, done, {}

    def render(self, mode='human'):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            self.clock = pygame.time.Clock()
            
        self.screen.fill((255, 255, 255))
        
        center_y = self.screen_height / 2
        pygame.draw.line(self.screen, (0, 0, 0), (0, center_y), (self.screen_width, center_y), 2)
        
        def draw_pymunk_shape(shape, color):
            if isinstance(shape, pymunk.Poly):
                vertices = [v.rotated(shape.body.angle) + shape.body.position for v in shape.get_vertices()]
                pygame_vertices = [(v.x, self.screen_height - v.y) for v in vertices]
                pygame.draw.polygon(self.screen, color, pygame_vertices)
            elif isinstance(shape, pymunk.Segment):
                a = shape.a.rotated(shape.body.angle) + shape.body.position
                b = shape.b.rotated(shape.body.angle) + shape.body.position
                pygame.draw.line(self.screen, color, (a.x, self.screen_height - a.y), (b.x, self.screen_height - b.y), int(shape.radius * 2))

        draw_pymunk_shape(self.cart_shape, (0, 0, 255))
        draw_pymunk_shape(self.pole1_shape, (255, 0, 0))
        draw_pymunk_shape(self.pole2_shape, (255, 0, 0))
        
        if mode == 'human':
            pygame.display.flip()
            self.clock.tick(60)
            return None
        elif mode == 'rgb_array':
            # Create rgb array from surface
            # Note: flip because pygame has (width, height) but we want (height, width, channels)
            # Actually, pygame.surfarray.array3d returns (width, height, channels)
            surface_array = pygame.surfarray.array3d(self.screen)
            return np.transpose(surface_array, axes=(1, 0, 2))

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
