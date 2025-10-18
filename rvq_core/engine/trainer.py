import os
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from accelerate import Accelerator

from ..models.autoencoder import EncoderDecoder
from ..models.discriminators import Discriminator
from ..losses.audio import MultiResolutionSTFTLoss
from ..losses.gan import DiscriminatorLoss, GeneratorAdversarialLoss, FeatureMatchingLoss
from ..optim.schedulers import get_warmup_cosine_schedule_fn


@dataclass
class TrainConfig:
    data_dir: str
    ckpt_dir: str = 'checkpoints'
    sample_rate: int = 24000
    segment_length: int = 24000
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 200
    learning_rate: float = 2e-4
    betas: tuple = (0.9, 0.99)
    eps: float = 1e-5
    weight_decay: float = 1e-5

    input_dim: int = 1
    hidden_dims: List[int] = None
    strides: List[int] = None
    kernel_sizes: List[int] = None
    num_embeddings: int = 1024
    embedding_dim: int = 32
    commitment_cost: float = 0.25
    num_quantizers: int = 12

    vq_loss_weight: float = 1.0
    stft_loss_weight: float = 0.2
    adv_weight: float = 0.2
    feat_match_weight: float = 10.0

    resume_path: Optional[str] = None

    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [32, 64, 128, 256, 512]
        if self.strides is None:
            self.strides = [2, 2, 2, 4, 5]
        if self.kernel_sizes is None:
            self.kernel_sizes = [4, 4, 4, 8, 10]


class Trainer:
    def __init__(self, model: EncoderDecoder, discriminator: Discriminator, dataloader: DataLoader, cfg: TrainConfig):
        self.cfg = cfg
        self.accelerator = Accelerator()

        self.model = model
        self.discriminator = discriminator

        self.g_optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )
        self.d_optimizer = torch.optim.AdamW(
            self.discriminator.parameters(),
            lr=cfg.learning_rate,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )

        self.multi_resolution_stft_loss = MultiResolutionSTFTLoss()
        self.d_loss_fn = DiscriminatorLoss()
        self.g_adv_loss_fn = GeneratorAdversarialLoss()
        self.feat_match_loss_fn = FeatureMatchingLoss()

        self.dataloader = dataloader

        steps_per_epoch = len(self.dataloader)
        lr_lambda = get_warmup_cosine_schedule_fn(steps_per_epoch * cfg.epochs // 10, steps_per_epoch * cfg.epochs,
                                                  min_lr_scale=0.5, max_lr_scale=1.0)
        self.g_scheduler = torch.optim.lr_scheduler.LambdaLR(self.g_optimizer, lr_lambda=lr_lambda)
        self.d_scheduler = torch.optim.lr_scheduler.LambdaLR(self.d_optimizer, lr_lambda=lr_lambda)

        (
            self.model,
            self.discriminator,
            self.g_optimizer,
            self.d_optimizer,
            self.dataloader,
            self.g_scheduler,
            self.d_scheduler,
        ) = self.accelerator.prepare(
            self.model,
            self.discriminator,
            self.g_optimizer,
            self.d_optimizer,
            self.dataloader,
            self.g_scheduler,
            self.d_scheduler,
        )

        self.start_epoch = 1
        self.global_step = 0

        if self.accelerator.is_main_process:
            os.makedirs(cfg.ckpt_dir, exist_ok=True)
            self.writer = SummaryWriter(os.path.join(cfg.ckpt_dir, 'logs'))
        else:
            self.writer = None

        if cfg.resume_path and os.path.exists(cfg.resume_path):
            self._load_checkpoint(cfg.resume_path)

        if self.accelerator.is_main_process:
            print('#' * 80)
            print(self.model)
            total_params = sum(p.numel() for p in self.model.parameters())
            print(f"Parameters: {total_params}")
            print(f"Steps per epoch: {steps_per_epoch}")

    def _load_checkpoint(self, path: str):
        print(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        self.g_scheduler.load_state_dict(checkpoint['g_scheduler_state_dict'])
        self.d_scheduler.load_state_dict(checkpoint['d_scheduler_state_dict'])
        self.start_epoch = checkpoint.get('epoch', 0) + 1
        self.global_step = checkpoint.get('global_step', 0)
        print(f"Resuming from epoch {self.start_epoch}")

    def _save_checkpoint(self, epoch: int):
        if not self.accelerator.is_main_process:
            return
        path = os.path.join(self.cfg.ckpt_dir, f'model.epoch{epoch}.step{self.global_step}.pt')
        torch.save({
            'generator_state_dict': self.model.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'g_scheduler_state_dict': self.g_scheduler.state_dict(),
            'd_scheduler_state_dict': self.d_scheduler.state_dict(),
            'epoch': epoch,
            'global_step': self.global_step,
        }, path)

    def _log(self, scalars: Dict[str, float]):
        if not self.accelerator.is_main_process or self.writer is None:
            return
        for k, v in scalars.items():
            self.writer.add_scalar(k, v, self.global_step)

    def fit(self):
        steps_per_epoch = len(self.dataloader)
        for epoch in range(self.start_epoch, self.cfg.epochs + 1):
            self.model.train()
            self.discriminator.train()

            for batch_idx, x in enumerate(self.dataloader):
                self.global_step += 1

                # Generator forward
                x_recon, vq_loss, perplexities, *_ = self.model(x)

                # Train D
                self.d_optimizer.zero_grad(set_to_none=True)
                real_outputs, real_features = self.discriminator(x)
                fake_outputs, _ = self.discriminator(x_recon.detach())
                d_loss = self.d_loss_fn(real_outputs, fake_outputs)
                self.accelerator.backward(d_loss)
                self.d_optimizer.step()

                # Train G
                self.g_optimizer.zero_grad(set_to_none=True)
                fake_outputs, fake_features = self.discriminator(x_recon)
                stft_loss = self.multi_resolution_stft_loss(x, x_recon)
                adv_loss = self.g_adv_loss_fn(fake_outputs)
                feat_loss = self.feat_match_loss_fn(real_features, fake_features)

                g_loss = (
                    self.cfg.vq_loss_weight * vq_loss
                    + self.cfg.stft_loss_weight * stft_loss
                    + self.cfg.adv_weight * adv_loss
                    + self.cfg.feat_match_weight * feat_loss
                )
                self.accelerator.backward(g_loss)
                self.g_optimizer.step()

                self.g_scheduler.step()
                self.d_scheduler.step()

                if self.accelerator.is_main_process:
                    self._log({
                        'Loss/Generator': g_loss.item(),
                        'Loss/Discriminator': d_loss.item(),
                        'Loss/VQ': vq_loss.item(),
                        'Loss/STFT': stft_loss.item(),
                        'Loss/Adversarial': adv_loss.item(),
                        'Loss/FeatureMatching': feat_loss.item(),
                        'LearningRate/Generator': self.g_optimizer.param_groups[0]['lr'],
                        'LearningRate/Discriminator': self.d_optimizer.param_groups[0]['lr'],
                    })
                    for i, perplexity in enumerate(perplexities):
                        self.writer.add_scalar(f'Perplexity/Quantizer_{i+1}', perplexity.item(), self.global_step)

                # Save every 20 epochs worth of steps (like original)
                if self.global_step % (20 * steps_per_epoch) == 0 and self.accelerator.is_main_process:
                    self._save_checkpoint(epoch)

        if self.accelerator.is_main_process and self.writer is not None:
            self.writer.close()

