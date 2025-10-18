import argparse
import os
import torch
from torch.utils.data import DataLoader

from rvq_core import (
    EncoderDecoder,
    Discriminator,
    AudioDataset,
)
from rvq_core.engine.trainer import Trainer, TrainConfig


def build_parser():
    p = argparse.ArgumentParser(description='Train RVQ Autoencoder with GAN losses')
    p.add_argument('--data_dir', type=str, required=True)
    p.add_argument('--ckpt_dir', type=str, default='Genshin41zh_1x32_snake_200e')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--segment_length', type=int, default=24000)
    p.add_argument('--sample_rate', type=int, default=24000)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--resume', type=str, default=None)
    return p


def main():
    args = build_parser().parse_args()

    # Match original perf flags
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    dataset = AudioDataset(args.data_dir, segment_length=args.segment_length, sample_rate=args.sample_rate, augment=False)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=1,
    )

    # Model hyperparameters mirror original defaults
    input_dim = 1
    hidden_dims = [32, 64, 128, 256, 512]
    strides = [2, 2, 2, 4, 5]
    kernel_sizes = [4, 4, 4, 8, 10]
    num_embeddings = 1024
    embedding_dim = 32
    commitment_cost = 0.25
    num_quantizers = 12

    model = EncoderDecoder(
        input_dim=input_dim,
        output_dim=input_dim,
        hidden_dims=hidden_dims,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        commitment_cost=commitment_cost,
        strides=strides,
        kernel_sizes=kernel_sizes,
        num_quantizers=num_quantizers,
    )
    discriminator = Discriminator()

    cfg = TrainConfig(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        learning_rate=args.lr,
        segment_length=args.segment_length,
        sample_rate=args.sample_rate,
        resume_path=args.resume,
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        strides=strides,
        kernel_sizes=kernel_sizes,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        commitment_cost=commitment_cost,
        num_quantizers=num_quantizers,
    )

    trainer = Trainer(model, discriminator, dataloader, cfg)
    trainer.fit()


if __name__ == '__main__':
    main()
