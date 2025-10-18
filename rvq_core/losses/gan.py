import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscriminatorLoss(nn.Module):
    def forward(self, real_outputs, fake_outputs):
        losses = []
        for real_output, fake_output in zip(real_outputs, fake_outputs):
            real_loss = torch.mean((1 - real_output) ** 2)
            fake_loss = torch.mean(fake_output ** 2)
            losses.append(real_loss + fake_loss)
        return sum(losses) / len(losses)


class GeneratorAdversarialLoss(nn.Module):
    def forward(self, fake_outputs):
        losses = [torch.mean((1 - fo) ** 2) for fo in fake_outputs]
        return sum(losses) / len(losses)


class FeatureMatchingLoss(nn.Module):
    def forward(self, real_features, fake_features):
        losses = []
        for real_feats, fake_feats in zip(real_features, fake_features):
            for real_feat, fake_feat in zip(real_feats, fake_feats):
                losses.append(F.l1_loss(fake_feat, real_feat.detach()))
        return sum(losses) / len(losses)

