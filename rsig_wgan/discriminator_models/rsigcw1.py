from collections import defaultdict
from copy import deepcopy

import torch
from torch import optim
from tqdm import tqdm

from rsig_wgan.config import ACTIVATION_REGISTRY
from rsig_wgan.utils import (fit_lr_rsig, generate_in_chunks, lr_rsig, predict_lr_rsig,
                             sample_indices, select_rsig)
from rsig_wgan.discriminator_models.utils import fixed_rng


class RSigCW1Metric:
    def __init__(
        self,
        x_real: torch.tensor,
        indices,
        config,
        A1: torch.tensor,
        A2: torch.tensor,
        xi1: torch.tensor,
        xi2: torch.tensor,
        device: str,
    ):
        self.indices = indices
        self.res_dim = config.rsigcw1.reservoir_dim_metric
        self.activation = ACTIVATION_REGISTRY[config.neural_sde.activation]
        self.terminal_diff = config.rsigcw1.terminal_diff
        self.zero_pad = config.rsigcw1.get("zero_pad", False)
        self.rsig = select_rsig(self.zero_pad, self.terminal_diff)
        self.device = device

        self.A1, self.A2 = A1, A2
        self.xi1, self.xi2 = xi1, xi2

        self.name = "RSig-Cond-W1-Dist"

        self.x_real = x_real
        self.n_lags = self.x_real.shape[1]
        self.p = config.timeseries.p
        self.q = config.timeseries.q
        self.x_real_past = x_real[:, :self.p, :].to(self.device)
        self.x_real_future = x_real[:, self.p:, :].to(self.device)

        self.res_estimate = lr_rsig(self.x_real_future, self.x_real_past, self.A1, self.A2, self.xi1, self.xi2,
                                    self.res_dim, self.activation, self.device,
                                    self.terminal_diff, self.zero_pad)[self.indices].clone()
        self.x_past_sample = self.x_real_past[self.indices].clone()

    def __call__(self, x_fake):
        expected_reservoir_fake = self.rsig(x_fake, self.A1, self.A2, self.xi1, self.xi2, self.res_dim,
                                            self.activation, self.device).mean(0)
        loss = torch.norm(self.res_estimate - expected_reservoir_fake, p=2, dim=1).mean()
        return loss


class RSigCWGANTraining:
    """
    Class for training procedure with RSig-CW1 discriminator
    """
    def __init__(self, x_train, x_val, batch_size, generator, p, q, dim_res, mc_num, num_grad_steps, learning_rate,
                 activation, device, A1, A2, xi1, xi2, terminal_diff=True, zero_pad=False, past_chunk=None,
                 checkpoint_every: int = 100, checkpoint_seed: int = 12345):

        self.p = p
        self.q = q
        self.x_train = x_train
        self.x_val = x_val
        self.x_train_past = self.x_train[:, :self.p]
        self.x_train_future = self.x_train[:, self.p:]

        self.batch_size = batch_size
        self.best_generator = None
        self.generator = generator
        self.dim_res = dim_res
        self.mc_num = mc_num
        self.num_grad_steps = num_grad_steps
        self.learning_rate = learning_rate
        self.generator_optim = optim.Adam(self.generator.parameters(), lr=self.learning_rate)
        self.activation = activation

        self.A1, self.A2 = A1, A2

        self.xi1, self.xi2 = xi1, xi2

        self.train_losses_history = defaultdict(list)
        self.val_losses_history = defaultdict(list)
        self.device = device
        self.terminal_diff = terminal_diff
        self.zero_pad = zero_pad
        self.rsig = select_rsig(zero_pad, terminal_diff)
        self.past_chunk = past_chunk

        self.res_estimate = lr_rsig(self.x_train_future, self.x_train_past, self.A1, self.A2, self.xi1, self.xi2,
                                    self.dim_res, self.activation, self.device, terminal_diff, zero_pad)

        self.checkpoint_every = checkpoint_every
        self.checkpoint_seed = checkpoint_seed
        # Score checkpoints on held-out pasts: the eq. (38) regression is fitted on train
        # and applied to validation pasts, so the score tests the generator rather than
        # the regression. Falls back to train pasts only if ratio_val is 0.
        self.selection_on_val = self.x_val.shape[0] > 0
        if self.selection_on_val:
            estimator = fit_lr_rsig(self.x_train_future, self.x_train_past, self.A1, self.A2,
                                    self.xi1, self.xi2, self.dim_res, self.activation,
                                    self.device, terminal_diff, zero_pad)
            self.x_sel_past = self.x_val[:, :self.p]
            self.sel_estimate = predict_lr_rsig(estimator, self.x_sel_past, self.A1, self.A2,
                                                self.xi1, self.xi2, self.dim_res,
                                                self.activation, self.device, terminal_diff, zero_pad)
        else:
            self.x_sel_past, self.sel_estimate = self.x_train_past, self.res_estimate
        # a fixed set of pasts, so checkpoint scores are comparable across steps
        self.checkpoint_idx = torch.arange(min(self.batch_size, self.sel_estimate.shape[0]))
        self.scheduler = optim.lr_scheduler.StepLR(optimizer=self.generator_optim, gamma=0.95, step_size=128)
        self.best_loss = None

    def sample_batch(self):
        indices = sample_indices(self.res_estimate.shape[0], self.batch_size)
        rsig_pred = self.res_estimate[indices].clone().to(self.device)
        x_past = self.x_train_past[indices].clone().to(self.device)
        return rsig_pred, x_past

    def sample_rsig_fake(self, mc_batch_size=1000):
        x_past_mc = self.x_train_past.repeat(mc_batch_size, 1, 1).requires_grad_()
        x_fake = self.generator(mc_batch_size, self.q, x_past_mc)
        rsig_fake_future = self.rsig(x_fake, self.A1, self.A2, self.xi1, self.xi2, self.dim_res, self.activation, self.device)
        rsig_fake_ce = rsig_fake_future.reshape(mc_batch_size, self.x_train_past.size(0), -1).mean(0)
        return rsig_fake_ce, x_fake

    def _selection_loss(self) -> float:
        """Score the current generator for checkpoint selection."""
        with fixed_rng(self.checkpoint_seed), torch.no_grad():
            rsig_pred = self.sel_estimate[self.checkpoint_idx].to(self.device)
            x_past = self.x_sel_past[self.checkpoint_idx].to(self.device)
            x = generate_in_chunks(self.generator, self.mc_num, self.q, x_past, self.past_chunk).to(self.device)
            rsig_fake = self.rsig(x, self.A1, self.A2, self.xi1, self.xi2,
                                     self.dim_res, self.activation, self.device)
            rsig_fake_mc = rsig_fake.reshape(len(self.checkpoint_idx), self.mc_num, self.dim_res).mean(1)
            return torch.norm(rsig_pred - rsig_fake_mc, p=2, dim=1).mean().item()

    def _loss_and_backward(self, rsig_pred, x_past) -> float:
        n = x_past.shape[0]
        step = self.past_chunk if self.past_chunk else n
        total = 0.0
        for i in range(0, n, step):
            past = x_past[i:i + step]
            k = past.shape[0]
            fake = self.generator(self.mc_num, self.q, past).to(self.device)
            rsig_fake = self.rsig(fake, self.A1, self.A2, self.xi1, self.xi2,
                                  self.dim_res, self.activation, self.device)
            rsig_fake_mc = rsig_fake.reshape(k, self.mc_num, self.dim_res).mean(1)
            chunk_loss = torch.norm(rsig_pred[i:i + step] - rsig_fake_mc, p=2, dim=1).sum() / n
            chunk_loss.backward()
            total += float(chunk_loss)
        return total

    def fit(self):
        self.generator.to(self.device)

        for j in tqdm(range(self.num_grad_steps)):
            self.generator_optim.zero_grad()
            rsig_pred, x_past = self.sample_batch()
            loss = self._loss_and_backward(rsig_pred, x_past)
            if (j + 1) % 100 == 0:
                print("rsig-c-w1 loss: {:1.2e}, best score: {:1.2e}".format(loss, self.best_loss))
            # score and snapshot before the update, so the weights stored are the ones scored
            if j % self.checkpoint_every == 0:
                score = self._selection_loss()
                if self.best_loss is None or score < self.best_loss:
                    self.best_loss = score
                    self.best_generator = deepcopy(self.generator.state_dict())
            self.generator_optim.step()
            self.scheduler.step()
            self.train_losses_history["RSigCW1Loss"].append(loss)

        self.generator.load_state_dict(self.best_generator)
