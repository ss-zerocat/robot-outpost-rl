import argparse

import torch

from env.gym_wrapper import RobotAlienGarden
from adaptations.rainbow import NoisyDuelingDistributionalNetwork
from train import (
    evaluate,
    N_ATOMS,
    V_MIN,
    V_MAX,
    FRAME_STACK_SIZE,
)
from adaptations.frame_stack import FrameStack

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()

    torch.set_num_threads(1)
    env = FrameStack(RobotAlienGarden(), FRAME_STACK_SIZE)
    model = NoisyDuelingDistributionalNetwork(env, N_ATOMS, V_MIN, V_MAX)
    env.close()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    scores = evaluate(model, range(200000, 200500))
    print(f"Episodes: {len(scores)}")
    print(f"Mean return: {scores.mean():.2f}/100")
    print(f"Wins: {(scores == 100).sum()}/{len(scores)}")
