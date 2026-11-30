import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
from tqdm.auto import tqdm
from env.gym_wrapper import RobotAlienGarden
from adaptations.frame_stack import FrameStack
from adaptations.rainbow import (
    NoisyDuelingDistributionalNetwork,
    PrioritizedReplayBuffer,
)

BUFFER_SIZE = 5000
GAMMA = 0.99
BATCH_SIZE = 32
TARGET_NETWORK_FREQUENCY = 3000
LEARNING_STARTS = 1000
FRAME_STACK_SIZE = 4

N_STEP = 3
PER_ALPHA = 0.5
PER_BETA_START = 0.4
PER_EPS = 1e-6
N_ATOMS = 51
V_MIN = 0.0
V_MAX = 65.0


def device():
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )


@torch.inference_mode()
def evaluate(model, seeds):
    """Same fixed-episode evaluation protocol as the original train.py."""
    env = FrameStack(RobotAlienGarden(), FRAME_STACK_SIZE)
    model_device = next(model.parameters()).device
    was_training = model.training
    model.eval()  # NoisyLinear uses its noise-free parameters for evaluation.
    scores = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            score = 0
            while True:
                obs_tensor = torch.as_tensor(obs[None], device=model_device)
                q_dist = model(obs_tensor)
                q_values = torch.sum(q_dist * model.support.view(1, 1, -1), dim=2)
                action = int(q_values.argmax(dim=1).item())
                obs, reward, terminated, truncated, _ = env.step(action)
                score += reward
                if terminated or truncated:
                    scores.append(score)
                    break
    finally:
        env.close()
        model.train(was_training)
    return np.array(scores)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    training_device = device()
    print(f"Device: {training_device}")
    env = FrameStack(RobotAlienGarden(), FRAME_STACK_SIZE)
    env.action_space.seed(args.seed)
    q_network = NoisyDuelingDistributionalNetwork(env, N_ATOMS, V_MIN, V_MAX).to(
        training_device
    )
    target_network = NoisyDuelingDistributionalNetwork(env, N_ATOMS, V_MIN, V_MAX).to(
        training_device
    )
    target_network.load_state_dict(q_network.state_dict())
    optimizer = torch.optim.Adam(q_network.parameters(), lr=1e-4)
    replay = PrioritizedReplayBuffer(
        BUFFER_SIZE,
        env.observation_space.shape,
        training_device,
        N_STEP,
        GAMMA,
        PER_ALPHA,
        PER_BETA_START,
        PER_EPS,
    )
    obs, _ = env.reset(seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("steps", "validation_mean_survival", "validation_win_rate"))

        progress = tqdm(
            range(args.total_steps),
            desc=f"Training Rainbow seed {args.seed}",
            unit="step",
            dynamic_ncols=True,
        )

        for global_step in progress:
            # CleanRL Rainbow: anneal PER importance-sampling beta to 1.
            replay.beta = min(
                1.0,
                PER_BETA_START
                + global_step * (1.0 - PER_BETA_START) / args.total_steps,
            )

            # Rainbow uses Noisy Networks instead of epsilon-greedy exploration.
            with torch.no_grad():
                q_dist = q_network(torch.as_tensor(obs[None], device=training_device))
                q_values = torch.sum(q_dist * q_network.support, dim=2)
                action = q_values.argmax().item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, float(reward), next_obs, terminated)
            obs = env.reset()[0] if terminated or truncated else next_obs
            steps = global_step + 1

            if steps > LEARNING_STARTS and steps % 4 == 0:
                q_network.reset_noise()
                target_network.reset_noise()
                data = replay.sample(BATCH_SIZE)

                with torch.no_grad():
                    next_dist = target_network(data.next_observations)
                    support = target_network.support

                    # Double Q-learning: online network selects, target network evaluates.
                    next_dist_online = q_network(data.next_observations)
                    next_q_online = torch.sum(next_dist_online * support, dim=2)
                    best_actions = torch.argmax(next_q_online, dim=1)
                    next_pmfs = next_dist[
                        torch.arange(BATCH_SIZE, device=training_device), best_actions
                    ]

                    # C51 projection of the n-step Bellman target.
                    gamma_n = GAMMA**N_STEP
                    next_atoms = data.rewards + gamma_n * support * (
                        1 - data.dones.float()
                    )
                    tz = next_atoms.clamp(q_network.v_min, q_network.v_max)
                    b = (tz - q_network.v_min) / q_network.delta_z
                    l = b.floor().clamp(0, N_ATOMS - 1)
                    u = b.ceil().clamp(0, N_ATOMS - 1)
                    d_m_l = (u.float() + (l == b).float() - b) * next_pmfs
                    d_m_u = (b - l) * next_pmfs

                    target_pmfs = torch.zeros_like(next_pmfs)
                    for i in range(target_pmfs.size(0)):
                        target_pmfs[i].index_add_(0, l[i].long(), d_m_l[i])
                        target_pmfs[i].index_add_(0, u[i].long(), d_m_u[i])

                dist = q_network(data.observations)
                pred_dist = dist.gather(
                    1,
                    data.actions.unsqueeze(-1).expand(-1, -1, N_ATOMS),
                ).squeeze(1)
                log_pred = torch.log(pred_dist.clamp(min=1e-5, max=1 - 1e-5))
                loss_per_sample = -(target_pmfs * log_pred).sum(dim=1)
                loss = (loss_per_sample * data.weights.squeeze(1)).mean()

                replay.update_priorities(
                    data.indices,
                    loss_per_sample.detach().cpu().numpy(),
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if steps % TARGET_NETWORK_FREQUENCY == 0:
                target_network.load_state_dict(q_network.state_dict())
            if steps % 10000 == 0:
                scores = evaluate(q_network, range(100000, 100050))
                row = steps, scores.mean(), (scores == 100).mean()
                writer.writerow(row)
                file.flush()
                print(*row, flush=True)

                progress.set_postfix(
                    mean_reward=f"{scores.mean():.2f}",
                    win_rate=f"{(scores == 100).mean():.1%}",
                )
                tqdm.write(
                    f"Step {steps:,}: "
                    f"Mean reward = {scores.mean():.2f}, "
                    f"Win rate = {(scores == 100).mean():.1%}"
                )

    torch.save(q_network.state_dict(), args.output / "checkpoint.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--total-steps",
        type=int,
        choices=range(1, 100001),
        metavar="1..100000",
        default=100000,
    )
    parser.add_argument("--output", type=Path, default=Path(f"runs/rainbow"))
    train(parser.parse_args())
