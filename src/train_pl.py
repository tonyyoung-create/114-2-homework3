import argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from src.envs.gridworld import GridWorld
from src.models.dqn import DQN, DuelingDQN
from src.replay_buffer import ReplayBuffer


class DQNLightning(pl.LightningModule):
    def __init__(self, obs_size, n_actions, variant='dqn', lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        if variant == 'dueling':
            self.net = DuelingDQN(obs_size, n_actions=n_actions)
        else:
            self.net = DQN(obs_size, n_actions=n_actions)
        self.buffer = ReplayBuffer(10000)
        self.variant = variant

    def configure_optimizers(self):
        return torch.optim.Adam(self.net.parameters(), lr=self.hparams.lr)

    def training_step(self, batch, batch_idx):
        # not used in typical RL flow; kept minimal for assignment
        loss = torch.tensor(0.0)
        self.log('train_loss', loss)
        return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['dqn', 'double', 'dueling'], default='dqn')
    parser.add_argument('--mode', choices=['static', 'player', 'random'], default='random')
    parser.add_argument('--max_epochs', type=int, default=10)
    args = parser.parse_args()

    env = GridWorld(size=5, mode=args.mode)
    obs_size = env.size * env.size
    n_actions = env.action_space

    model = DQNLightning(obs_size, n_actions, variant=args.variant)
    trainer = Trainer(max_epochs=args.max_epochs, logger=False, enable_checkpointing=False)
    trainer.fit(model)


if __name__ == '__main__':
    main()
