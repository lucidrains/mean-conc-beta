# /// script
# dependencies = [
#     "fire",
#     "gymnasium[mujoco]",
#     "numpy",
#     "torch>=2.5",
#     "tqdm",
#     "x-ppo>=0.1.7",
# ]
# ///

from __future__ import annotations

import numpy as np

import torch
from torch import nn
from torch.optim import AdamW

import gymnasium as gym
from tqdm import tqdm
import fire

from x_ppo import calc_gae, clipped_value_loss_fn, hpo_actor_loss

from mean_conc_beta import Beta

# helpers

def exists(val):
    return val is not None

def default_device(device: str | None = None) -> torch.device:
    if exists(device):
        return torch.device(device)

    if torch.cuda.is_available():
        return torch.device('cuda')

    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')

    return torch.device('cpu')

def mlp(dim_in: int, dim_hidden: int, dim_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim_in, dim_hidden),
        nn.Tanh(),
        nn.Linear(dim_hidden, dim_hidden),
        nn.Tanh(),
        nn.Linear(dim_hidden, dim_out)
    )

# running observation normalization

class RunningNorm:
    def __init__(self, dim: int, eps: float = 1e-8, clip: float = 10.):
        self.mean = np.zeros(dim, dtype = np.float64)
        self.var = np.ones(dim, dtype = np.float64)
        self.count = 1e-4
        self.eps = eps
        self.clip = clip

    def update(self, x: np.ndarray):
        n = x.shape[0]
        delta = x.mean(axis = 0) - self.mean
        total = self.count + n

        self.mean += delta * (n / total)
        self.var = (self.var * self.count + x.var(axis = 0) * n + delta ** 2 * (self.count * n / total)) / total
        self.count = total

    def __call__(self, x: np.ndarray, device: torch.device) -> torch.Tensor:
        normed = np.clip((x - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        return torch.from_numpy(normed.astype(np.float32)).to(device)

# networks

class Actor(nn.Module):
    def __init__(
        self,
        bounds = (-1., 1.),
        pos_fn = 'softplus',
        dim_state = 10,
        dim_action = 2,
        dim_hidden = 64,
        use_fused_kernel: bool | None = None
    ):
        super().__init__()
        self.net = mlp(dim_state, dim_hidden, dim_action * 2)
        self.distr = Beta(bounds = bounds, pos_fn = pos_fn, use_fused_kernel = use_fused_kernel)

    def forward(self, x):
        params = self.net(x).view(*x.shape[:-1], -1, 2)
        return self.distr(params)

class Critic(nn.Module):
    def __init__(self, dim_state = 10, dim_hidden = 64):
        super().__init__()
        self.net = mlp(dim_state, dim_hidden, 1)

    def forward(self, x):
        return self.net(x).squeeze(-1)

# vectorized evaluation

def evaluate(actor, obs_norm, eval_env, device, seed = 1000) -> float:
    obs, _ = eval_env.reset(seed = seed)
    returns = np.zeros(eval_env.num_envs, dtype = np.float64)
    active = np.ones(eval_env.num_envs, dtype = bool)

    for _ in range(50):
        with torch.no_grad():
            actions = actor(obs_norm(obs, device)).mean.cpu().numpy()

        obs, rewards, terminated, truncated, _ = eval_env.step(actions)
        returns += rewards * active
        active &= ~(terminated | truncated)

        if not active.any():
            break

    return float(returns.mean())

# hpo training on Reacher-v5

def train_reacher(
    pos_fn: str = 'softplus',
    num_envs: int = 16,
    rollout_len: int = 100,
    batch_size: int = 256,
    epochs: int = 10,
    max_iterations: int = 50,
    eval_every: int = 5,
    num_eval_episodes: int = 10,
    target_score: float = -6.,
    lr: float = 1e-3,
    entropy_coef: float = 0.001,
    max_grad_norm: float = 0.5,
    device: str | None = None,
    use_fused_kernel: bool | None = None,
    seed: int = 42
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = default_device(device)
    env = gym.make_vec('Reacher-v5', num_envs = num_envs)
    eval_env = gym.make_vec('Reacher-v5', num_envs = num_eval_episodes)

    dim_state = env.single_observation_space.shape[0]
    dim_action = env.single_action_space.shape[0]
    bounds = (float(env.single_action_space.low[0]), float(env.single_action_space.high[0]))

    actor = Actor(bounds, pos_fn, dim_state, dim_action, use_fused_kernel = use_fused_kernel).to(dev)
    critic = Critic(dim_state).to(dev)

    actor_opt = AdamW(actor.parameters(), lr = lr)
    critic_opt = AdamW(critic.parameters(), lr = lr)
    obs_norm = RunningNorm(dim_state)

    obs, _ = env.reset(seed = seed)
    score = -100.

    obs_seq = torch.zeros(rollout_len, num_envs, dim_state, device = dev)
    action_seq = torch.zeros(rollout_len, num_envs, dim_action, device = dev)
    log_prob_seq = torch.zeros(rollout_len, num_envs, device = dev)
    val_seq = torch.zeros(rollout_len, num_envs, device = dev)
    reward_seq = torch.zeros(rollout_len, num_envs)
    term_seq = torch.zeros(rollout_len, num_envs, dtype = torch.bool)
    trunc_seq = torch.zeros(rollout_len, num_envs, dtype = torch.bool)

    num_transitions = rollout_len * num_envs
    pbar = tqdm(range(max_iterations), desc = f'training reacher ({dev.type})')

    for iteration in pbar:
        for step in range(rollout_len):
            obs_norm.update(obs)
            obs_t = obs_norm(obs, dev)

            with torch.no_grad():
                dist = actor(obs_t)
                action = dist.sample()
                log_prob = actor.distr.log_prob(dist, action)
                value = critic(obs_t)

            obs, rewards, terms, truncs, _ = env.step(action.cpu().numpy())

            obs_seq[step] = obs_t
            action_seq[step] = action
            log_prob_seq[step] = log_prob
            val_seq[step] = value
            reward_seq[step] = torch.from_numpy(rewards)
            term_seq[step] = torch.from_numpy(terms)
            trunc_seq[step] = torch.from_numpy(truncs)

        # gae

        with torch.no_grad():
            last_value = critic(obs_norm(obs, dev))

        returns, advantages = calc_gae(
            reward_seq.T.to(dev),
            val_seq.T,
            terminated = term_seq.T.to(dev),
            truncated = trunc_seq.T.to(dev),
            next_value = last_value,
            return_advantages = True
        )

        flat_obs = obs_seq.reshape(num_transitions, dim_state)
        flat_action = action_seq.reshape(num_transitions, dim_action)
        flat_old_lp = log_prob_seq.reshape(num_transitions)
        flat_old_val = val_seq.reshape(num_transitions)
        flat_adv = advantages.T.reshape(num_transitions)
        flat_ret = returns.T.reshape(num_transitions)

        # hpo updates

        for _ in range(epochs):
            perm = torch.randperm(num_transitions, device = dev)

            for start in range(0, num_transitions, batch_size):
                idx = perm[start:start + batch_size]

                dist = actor(flat_obs[idx])
                new_log_probs = actor.distr.log_prob(dist, flat_action[idx])
                entropy = actor.distr.entropy(dist).mean()

                policy_loss = hpo_actor_loss(
                    new_log_probs,
                    flat_old_lp[idx],
                    flat_adv[idx],
                    normalize_advantages = True,
                    use_fused_kernel = use_fused_kernel
                ).mean() - entropy_coef * entropy

                actor_opt.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                actor_opt.step()

                value_loss = 0.5 * clipped_value_loss_fn(critic(flat_obs[idx]), flat_old_val[idx], flat_ret[idx], clip = 10.)

                critic_opt.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_opt.step()

        if (iteration + 1) % eval_every == 0 or iteration == max_iterations - 1:
            score = evaluate(actor, obs_norm, eval_env, dev)
            pbar.set_description(f'iter {iteration + 1:2d} ({dev.type}) | eval {score:.2f}')

            if score >= target_score:
                break

    env.close()
    eval_env.close()

    assert score >= target_score, f'expected reacher to reach {target_score}, final eval: {score:.2f}'
    print(f'reacher converged with hpo + {pos_fn} beta on {dev.type} (score: {score:.2f})')
    return score

if __name__ == '__main__':
    fire.Fire(train_reacher)
