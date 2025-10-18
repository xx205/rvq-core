import os
import sys
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import librosa
from torch.utils.tensorboard import SummaryWriter

from accelerate import Accelerator

# No acceleration for gaming GPU
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def stft_with_reflect(x, n_fft, hop_length, win_length, window):
    """
    使用反射填充和 torch.stft 计算 STFT 的能量谱。
    
    参数：
        x: 输入信号，形状为 [B, 1, T] 或 [B, T]。
        n_fft: FFT 的窗口大小。
        hop_length: 帧移（步长）。
        win_length: 窗口长度。
        window: 窗口函数（1D Tensor），例如用 torch.hann_window(win_length) 得到的张量。
    
    逻辑：
        1. 如果输入形状为 [B, 1, T]，则 squeeze 为 [B, T]。
        2. 根据公式 pad = (n_fft - hop_length) // 2 计算填充长度，
           这种填充方式在多分辨率场景下能较好地平衡窗口与帧移关系。
        3. 使用反射填充（reflect mode）对信号两端进行填充。
        4. 使用 torch.stft 计算短时傅里叶变换，设置 center=False（因为我们已手动填充）。
        5. 返回每帧能量谱，即复数 STFT 的幅值平方。
    """
    # 保证输入为二维张量 [B, T]
    if x.dim() == 3:
        x = x.squeeze(1)
    
    # 计算填充长度，保持与原代码一致
    pad = int((n_fft - hop_length) // 2)
    
    # 反射填充：在信号两端各填充 pad 个样本
    x = F.pad(x, (pad, pad), mode='reflect')
    
    # 调用 torch.stft 计算短时傅里叶变换，注意 center=False，因为已经手动填充
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window.to(x.device),
        center=False,
        normalized=False,
        onesided=True,
        return_complex=True  # 返回复数Tensor
    )
    
    # 计算能量谱（幅值平方）
    spec = torch.abs(spec) ** 2
    return spec


def snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 初始化 alpha 参数，形状为 (1, channels, 1)，每个通道都有一个独立的可学习参数
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)


def init_weights(m):
    if isinstance(m, nn.Conv1d):
        nn.init.trunc_normal_(m.weight, std=0.02)
        nn.init.constant_(m.bias, 0)


class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost, in_dim=None):
        """VQ-VAE的Vector Quantizer实现
        
        Args:
            num_embeddings (int): 编码本大小
            embedding_dim (int): 嵌入向量维度
            commitment_cost (float): commitment loss权重
            in_dim (int, optional): 输入维度，如果与embedding_dim不同则添加投影层
        """
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        
        # 添加输入输出投影层
        self.in_dim = in_dim
        if in_dim is not None and in_dim != embedding_dim:
            self.in_proj = nn.utils.weight_norm(nn.Conv1d(in_dim, embedding_dim, 1))
            self.out_proj = nn.utils.weight_norm(nn.Conv1d(embedding_dim, in_dim, 1))
        else:
            self.in_proj = nn.Identity()
            self.out_proj = nn.Identity()
        

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, inputs):
        """前向传播
        Args:
            inputs (Tensor): 输入张量 [B, C, T]
        """
        if inputs.dim() != 3:
            raise ValueError(f"Expected 3D input tensor, got {inputs.dim()}D")
            
        # 使用输入投影层
        inputs = self.in_proj(inputs)
        inputs = F.normalize(inputs, dim=1)
        
        # 准备量化
        input_shape = inputs.shape
        flat_input = inputs.permute(0, 2, 1).reshape(-1, self.embedding_dim)  # [BT, C]
        
        # L2归一化编码本
        normalized_embeddings = F.normalize(self.embedding.weight, dim=1)
        # print(self.embedding.weight.norm(dim=1))
        
        # 计算余弦相似度 (等价于L2归一化后的欧氏距离)
        distances = -torch.matmul(flat_input, normalized_embeddings.t())
        
        # 找到最近的编码
        encoding_indices = torch.argmin(distances, dim=1)
        encodings = F.one_hot(encoding_indices, self.num_embeddings).type(inputs.dtype)
        
        # 使用归一化后的编码本进行量化
        # quantized = torch.matmul(encodings, normalized_embeddings)
        # quantized = F.embedding(encoding_indices, self.embedding.weight)
        quantized = F.embedding(encoding_indices, normalized_embeddings)

        # 重塑回原始形状
        quantized = quantized.reshape(input_shape[0], input_shape[2], input_shape[1]).permute(0, 2, 1)
        
        # 计算损失
        e_latent_loss = F.mse_loss(quantized.detach(), inputs, reduction="none").mean([1, 2])
        q_latent_loss = F.mse_loss(quantized, inputs.detach(), reduction="none").mean([1, 2])
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        # Straight-through estimator
        quantized = inputs + (quantized - inputs).detach()
        
        # 使用输出投影层
        quantized = self.out_proj(quantized)
        
        # 计算困惑度
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        return quantized, loss, perplexity, encodings, encoding_indices, distances

    def __repr__(self):
        """自定义模型打印输出"""
        return (f"VectorQuantizer("
                f"num_embeddings={self.num_embeddings}, "
                f"embedding_dim={self.embedding_dim}, "
                f"commitment_cost={self.commitment_cost}, "
                f"in_dim={self.in_dim}"
                f")")


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, num_quantizers, num_embeddings, embedding_dim, commitment_cost, in_dim=None, quantizer_dropout=1.0):
        """残差向量量化器
        
        Args:
            num_quantizers (int): 量化器数量
            num_embeddings (int): 每个量化器的编码本大小
            embedding_dim (int): 嵌入向量维度
            commitment_cost (float): commitment loss权重
            in_dim (int, optional): 输入维度，如果与embedding_dim不同则添加投影层
        """
        super().__init__()
        self.num_quantizers = num_quantizers
        self.quantizer_dropout = quantizer_dropout
        
        # 创建多个VQ层
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                commitment_cost=commitment_cost,
                in_dim=in_dim
            )
            for i in range(num_quantizers)
        ])

    def forward(self, x, n_quantizers=None):
        """前向传播
        
        Args:
            x (Tensor): 输入张量 [B, C, T]
            
        Returns:
            Tensor: 量化后的输出
            Tensor: 总损失
            list: 每个量化器的困惑度
            list: 每个量化器的one-hot编码
            list: 每个量化器的编码索引
            list: 每个量化器的距离矩阵
        """
        total_loss = 0
        perplexities = []
        residual = x
        quantized_out = 0
        
        all_encodings = []
        all_indices = []
        all_distances = []
        
        if n_quantizers is None:
            n_quantizers = self.num_quantizers
        
        batch_size = x.shape[0]
        if self.training:
            n_quantizers = torch.ones((batch_size,)) * self.num_quantizers
            dropout = torch.randint(1, self.num_quantizers + 1, (batch_size,))
            n_dropout = int(batch_size * self.quantizer_dropout)
            n_quantizers[:n_dropout] = dropout[:n_dropout]
            n_quantizers = n_quantizers.to(x.device)
        
        for i in range(self.num_quantizers):
            if self.training is False and i >= n_quantizers:
                break

            # 对残差进行量化
            quantized, loss, perplexity, encodings, indices, distances = self.quantizers[i](residual)
            # 创建 mask 以进行 quantizer dropout
            mask = (torch.full((batch_size,), fill_value=i, device=x.device) < n_quantizers)
            # 累加量化输出
            quantized_out = quantized_out + quantized * mask[:, None, None]
            # 更新残差
            residual = residual - quantized
            
            # 收集结果
            total_loss += (loss * mask).mean()
            perplexities.append(perplexity)
            all_encodings.append(encodings)
            all_indices.append(indices)
            all_distances.append(distances)
            
        return quantized_out, total_loss, perplexities, all_encodings, all_indices, all_distances


    def __repr__(self):
        """自定义模型打印输出"""
        return (f"ResidualVectorQuantizer("
                f"num_quantizers={self.num_quantizers}, "
                f"num_embeddings={self.quantizers[0].num_embeddings}, "
                f"embedding_dim={self.quantizers[0].embedding_dim}, "
                f"commitment_cost={self.quantizers[0].commitment_cost}, "
                f"in_dim={self.quantizers[0].in_dim}"
                f")")


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        output = x.div(keep_prob) * random_tensor
        return output


class ResBlock1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 两个卷积层,每层后接 ReLU
        self.conv1 = nn.utils.weight_norm(
            nn.Conv1d(channels, channels, kernel_size=7, padding=3)
        )
        # self.relu1 = nn.LeakyReLU(0.1)
        self.relu1 = Snake1d(channels)
        
        self.conv2 = nn.utils.weight_norm(
            nn.Conv1d(channels, channels, kernel_size=7, padding=3)
        )
        # self.relu2 = nn.LeakyReLU(0.1)
        self.relu2 = Snake1d(channels)

    def forward(self, x):
        shortcut = x
        
        # 第一个卷积块
        x = self.conv1(x)
        x = self.relu1(x)
        
        # 第二个卷积块
        x = self.conv2(x)
        x = self.relu2(x)
        
        # 添加残差连接
        x = x + shortcut
        return x


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, strides, kernel_sizes):
        """编码器
        
        Args:
            input_dim (int): 输入维度
            hidden_dims (list[int]): 隐藏层维度列表
            levels (list[int]): 量化级别列表，用于确定输出维度
            strides (list[int]): 步长列表
            kernel_sizes (list[int]): 卷积核大小列表
        """
        super().__init__()
        layers = []

        paddings = []
        for k, s in zip(kernel_sizes, strides):
            p = (k - s + 1) // 2
            paddings.append(p)

        in_dims = [input_dim] + hidden_dims[:-1]
        out_dims = hidden_dims

        for i_dim, o_dim, s, k, p in zip(in_dims, out_dims, strides, kernel_sizes, paddings):
            layers.extend([
                nn.utils.weight_norm(
                    nn.Conv1d(i_dim, o_dim, kernel_size=k, stride=s, padding=p)
                ),
                # nn.LeakyReLU(0.1),
                Snake1d(o_dim),
                ResBlock1D(o_dim)
            ])

        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        z_e = self.encoder(x)
        return z_e


class Decoder(nn.Module):
    def __init__(self, hidden_dims, output_dim, strides, kernel_sizes):
        """解码器
        
        Args:
            levels (list[int]): 量化级别列表，用于确定输入维度
            hidden_dims (list[int]): 隐藏层维度列表
            output_dim (int): 输出维度
            strides (list[int]): 步长列表
            kernel_sizes (list[int]): 卷积核大小列表
        """
        super().__init__()
        layers = []

        paddings = []
        output_paddings = []
        for k, s in zip(kernel_sizes, strides):
            p = (k - s + 1) // 2
            paddings.append(p)
            output_padding = s + 2 * p - k
            output_padding = max(0, output_padding)
            output_paddings.append(output_padding)

        in_dims = hidden_dims
        out_dims = hidden_dims[1:] + [output_dim]

        for i_dim, o_dim, s, k, p, op in zip(in_dims, out_dims, strides, kernel_sizes, paddings, output_paddings):
            layers.extend([
                nn.utils.weight_norm(
                    nn.ConvTranspose1d(i_dim, o_dim, kernel_size=k, stride=s, padding=p, output_padding=op)
                ),
                # nn.LeakyReLU(0.1),
                Snake1d(o_dim),
                ResBlock1D(o_dim)
            ])

        # 最后一层
        layers.extend([
            nn.utils.weight_norm(
                nn.ConvTranspose1d(output_dim, output_dim, kernel_size=7, stride=1, padding=3, output_padding=0)
            ),
            nn.Tanh()
        ])
        
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        x_recon = self.decoder(x)
        return x_recon


class EncoderDecoder(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims, num_embeddings, embedding_dim, commitment_cost, strides, kernel_sizes, num_quantizers=1):
        """编码器-解码器模型
        
        Args:
            input_dim (int): 输入维度
            output_dim (int): 输出维度
            hidden_dims (list[int]): 隐藏层维度列表
            num_embeddings (int): 编码本大小
            embedding_dim (int): 嵌入向量维度
            commitment_cost (float): commitment loss 权重
            strides (list[int]): 步长列表
            kernel_sizes (list[int]): 卷积核大小列表
            num_quantizers (int): 残差量化器数量
        """
        super().__init__()
        # 确保 encoder 和 decoder 的 hidden_dims 对称
        encoder_hidden_dims = hidden_dims
        decoder_hidden_dims = hidden_dims[::-1]  # 反转 hidden_dims
        decoder_strides = strides[::-1]  # 反转 strides
        decoder_kernel_sizes = kernel_sizes[::-1]  # 反转 kernel_sizes

        self.encoder = Encoder(input_dim, encoder_hidden_dims, strides, kernel_sizes)
        self.vq_layer = ResidualVectorQuantizer(
            num_quantizers=num_quantizers,
            num_embeddings=num_embeddings, 
            embedding_dim=embedding_dim, 
            commitment_cost=commitment_cost,
            in_dim=hidden_dims[-1]  # 使用encoder输出维度作为投影层输入维度
        )
        self.decoder = Decoder(decoder_hidden_dims, output_dim, decoder_strides, decoder_kernel_sizes)
        self.apply(init_weights)

    def forward(self, x):
        z_e = self.encoder(x)
        z_q, vq_loss, perplexity, encodings, encoding_indices, distances = self.vq_layer(z_e)
        x_recon = self.decoder(z_q)
        return x_recon, vq_loss, perplexity, encodings, encoding_indices, distances


class MultiResolutionSTFTLoss(nn.Module):
    """
    多分辨率频域损失函数。

    通过在多个分辨率（即不同的STFT参数）上计算输入音频和重建音频的频谱MSE损失，
    来衡量重建的质量。多分辨率方法有助于捕捉不同频率分辨率的信息，从而更全面地
    评估重建的频谱特性。
    """
    def __init__(self, scales=None):
        """
        Args:
            scales (list of dict, optional): 每个分辨率的STFT参数。每个字典包含以下字段：
                - n_fft (int): FFT窗口大小。
                - hop_length (int): 帧移。
                - win_length (int): 窗口长度。
                - weight (float): 该分辨率损失的权重，默认为1.0。
        """
        super(MultiResolutionSTFTLoss, self).__init__()
        if scales is None:
            scales = [
                {"n_fft": 512, "hop_length": 128, "win_length": 512, "weight": 1.0},
                {"n_fft": 1024, "hop_length": 256, "win_length": 1024, "weight": 1.0},
                {"n_fft": 2048, "hop_length": 512, "win_length": 2048, "weight": 1.0}
            ]
        self.scales = scales

        # 创建汉宁窗
        self.windows = []
        for scale in scales:
            window = torch.hann_window(scale["win_length"])
            self.register_buffer(f'window_{scale["win_length"]}', window)
            self.windows.append(window)

    # def stft(self, x, n_fft, hop_length, win_length, window):
    #     """
    #     使用PyTorch实现STFT
    #     """
    #     # 将信号分帧并加窗
    #     frame_step = hop_length
    #     frame_size = win_length
        
    #     # 确保输入是2D的 (batch, time)
    #     if x.dim() == 3:
    #         x = x.squeeze(1)
            
    #     # 计算帧数
    #     n_frames = 1 + (x.shape[1] - frame_size) // frame_step
        
    #     # 创建帧索引
    #     indices = torch.arange(0, frame_size, device=x.device).unsqueeze(0)
    #     indices = indices + torch.arange(0, n_frames * frame_step, frame_step, device=x.device).unsqueeze(1)

    #     # 分帧
    #     frames = x[:, indices]

    #     # 加窗
    #     frames = frames * window.to(x.device)

    #     # 执行FFT
    #     spec = torch.fft.rfft(frames, n=n_fft)

    #     # 计算幅度谱
    #     spec = torch.abs(spec) ** 2
        
    #     return spec

    def forward(self, x, y):
        """
        计算多分辨率频谱损失

        对输入音频和重建音频在多个分辨率（不同STFT参数）上计算频谱，
        并基于对数幅度谱平方计算MSE损失。

        Args:
            x (Tensor): 原始音频张量，形状为 (batch_size, 1, time_steps)。
            y (Tensor): 重建音频张量，形状为 (batch_size, 1, time_steps)。

        Returns:
            Tensor: 多分辨率频域MSE损失的加权和。
        """
        losses = []
        for i, scale in enumerate(self.scales):
            # x_spec = self.stft(x, scale["n_fft"], scale["hop_length"], 
            #                    scale["win_length"], self.windows[i])
            # y_spec = self.stft(y, scale["n_fft"], scale["hop_length"], 
            #                    scale["win_length"], self.windows[i])
            x_spec = stft_with_reflect(x, scale["n_fft"], scale["hop_length"],
                                       scale["win_length"], self.windows[i])
            y_spec = stft_with_reflect(y, scale["n_fft"], scale["hop_length"],
                                       scale["win_length"], self.windows[i])
            # 对幅度谱平方取对数，添加一个小的常数避免取log(0)
            epsilon = 1e-5
            x_spec = torch.log(x_spec + epsilon)
            y_spec = torch.log(y_spec + epsilon)

            # 加权计算MSE损失
            losses.append(scale["weight"] * F.mse_loss(y_spec, x_spec))

        # 返回加权损失的平均值
        loss = sum(losses) / len(losses)
        return loss


class AudioDataset(Dataset):
    def __init__(self, data_dir, sample_rate=24000, segment_length=14400, augment=False):
        self.data_dir = data_dir
        self.sample_rate = sample_rate
        self.segment_length = segment_length
        self.augment = augment
        self.audio_files = []
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.endswith('.wav'):
                    self.audio_files.append(os.path.join(root, file))

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx):
        file_path = self.audio_files[idx]
        # 使用 librosa 读取音频
        waveform, sr = librosa.load(file_path, sr=None, mono=True)

        # 如果需要重采样
        if sr != self.sample_rate:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate

        # 添加维度
        waveform = np.expand_dims(waveform, axis=0)

        # 处理长度
        if waveform.shape[1] > self.segment_length:
            max_offset = waveform.shape[1] - self.segment_length
            offset = np.random.randint(0, max_offset)
            waveform = waveform[:, offset:offset + self.segment_length]
        else:
            padding = self.segment_length - waveform.shape[1]
            waveform = np.pad(waveform, ((0, 0), (0,padding)), mode='constant')

        # 数据增强
        if self.augment:
            noise = np.random.normal(0, 0.005, waveform.shape)
            waveform = waveform + noise

        # 最后转换为 torch tensor
        waveform = torch.from_numpy(waveform).float()

        return waveform


class DiscriminatorP(nn.Module):
    """单个周期判别器"""
    def __init__(self, period, kernel_size=5, stride=3, use_spectral_norm=False):
        super(DiscriminatorP, self).__init__()
        self.period = period
        self.use_spectral_norm = use_spectral_norm
        
        # 判别器的通道数逐渐增加
        channels = [1, 32, 64, 128, 256, 512]
        
        layers = []
        in_channels = channels[0]
        
        # 构建卷积层
        for i in range(1, len(channels)):
            out_channels = channels[i]
            conv_layer = nn.Conv2d(
                in_channels,
                out_channels,
                (kernel_size, 1),
                (stride, 1),
                padding=(kernel_size//2, 0)
            )
            
            if use_spectral_norm:
                conv_layer = nn.utils.spectral_norm(conv_layer)
            else:
                conv_layer = nn.utils.weight_norm(conv_layer)
                
            layers.append(conv_layer)
            layers.append(nn.LeakyReLU(0.1))
            in_channels = out_channels
        
        # 最后的判别层
        conv_post = nn.Conv2d(
            in_channels,
            1,
            (3, 1),
            1,
            padding=(1, 0)
        )
        if use_spectral_norm:
            conv_post = nn.utils.spectral_norm(conv_post)
        else:
            conv_post = nn.utils.weight_norm(conv_post)
            
        layers.append(conv_post)
        
        self.convs = nn.ModuleList(layers)
    
    def forward(self, x):
        """
        Args:
            x (Tensor): 输入音频 [B, 1, T]
        """
        # 1d to 2d
        b, c, t = x.shape
        if t % self.period != 0:  # pad first
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        
        # 存储中间特征，用于特征匹配损失
        fmap = []
        for layer in self.convs:
            if isinstance(layer, nn.Conv2d):
                x = layer(x)
                fmap.append(x)
            else:
                x = layer(x)
        
        return x, fmap


class MultiPeriodDiscriminator(nn.Module):
    """多周期判别器"""
    def __init__(self, periods=None, use_spectral_norm=False):
        super(MultiPeriodDiscriminator, self).__init__()
        self.periods = periods or [2, 3, 5, 7, 11]
        
        self.discriminators = nn.ModuleList([
            DiscriminatorP(period, use_spectral_norm=use_spectral_norm)
            for period in self.periods
        ])
    
    def forward(self, x):
        """
        Args:
            x (Tensor): 输入音频 [B, 1, T]
        Returns:
            list of Tensor: 每个判别器的输出
            list of list of Tensor: 每个判别器的特征图
        """
        outputs = []
        feature_maps = []
        
        for disc in self.discriminators:
            out, fmap = disc(x)
            outputs.append(out)
            feature_maps.append(fmap)
            
        return outputs, feature_maps


class DiscriminatorR(nn.Module):
    def __init__(self, resolution, use_spectral_norm=False):
        super(DiscriminatorR, self).__init__()
        self.resolution = resolution
        
        # Create Hann window
        self.register_buffer('window', torch.hann_window(resolution[2]))  # win_length

        # Rest of the initialization code remains the same
        norm_f = nn.utils.spectral_norm if use_spectral_norm else nn.utils.weight_norm
        self.convs = nn.ModuleList([
            norm_f(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            norm_f(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            norm_f(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            norm_f(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            norm_f(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.conv_post = norm_f(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    # def stft(self, x, n_fft, hop_length, win_length, window):
    #     """
    #     使用PyTorch实现STFT
    #     """
    #     # 将信号分帧并加窗
    #     frame_step = hop_length
    #     frame_size = win_length
        
    #     # 确保输入是2D的 (batch, time)
    #     if x.dim() == 3:
    #         x = x.squeeze(1)
            
    #     # 计算帧数
    #     n_frames = 1 + (x.shape[1] - frame_size) // frame_step
        
    #     # 创建帧索引
    #     indices = torch.arange(0, frame_size, device=x.device).unsqueeze(0)
    #     indices = indices + torch.arange(0, n_frames * frame_step, frame_step, device=x.device).unsqueeze(1)

    #     # 分帧
    #     frames = x[:, indices]

    #     # 加窗
    #     frames = frames * window.to(x.device)

    #     # 执行FFT
    #     spec = torch.fft.rfft(frames, n=n_fft)

    #     # 计算幅度谱
    #     spec = torch.abs(spec) ** 2
        
    #     return spec

    def spectrogram(self, x):
        n_fft, hop_length, win_length = self.resolution
        # x = F.pad(x, (int((n_fft - hop_length) / 2), int((n_fft - hop_length) / 2)), mode='reflect')

        # 使用新的stft实现
        # mag = self.stft(x, n_fft, hop_length, win_length, self.window)
        mag = stft_with_reflect(x, n_fft, hop_length, win_length, self.window)
        return mag

    def forward(self, x):
        x = self.spectrogram(x)
        x = x.unsqueeze(1)
        
        fmap = []
        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, 0.1)
            fmap.append(x)
            
        x = self.conv_post(x)
        fmap.append(x)
        
        return x, fmap


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, resolutions=None, use_spectral_norm=False):
        super(MultiResolutionDiscriminator, self).__init__()
        self.resolutions = resolutions or [
            (512, 128, 512),   # (n_fft, hop_length, win_length)
            (1024, 256, 1024),
            (2048, 512, 2048),
        ]
        
        self.discriminators = nn.ModuleList([
            DiscriminatorR(resolution, use_spectral_norm=use_spectral_norm)
            for resolution in self.resolutions
        ])
    
    def forward(self, x):
        """
        Args:
            x (Tensor): Input audio [B, 1, T]
        Returns:
            list of Tensor: Outputs from each discriminator
            list of list of Tensor: Feature maps from each discriminator
        """
        outputs = []
        feature_maps = []
        
        for disc in self.discriminators:
            out, fmap = disc(x)
            outputs.append(out)
            feature_maps.append(fmap)
            
        return outputs, feature_maps


class DiscriminatorLoss(nn.Module):
    """判别器损失"""
    def forward(self, real_outputs, fake_outputs):
        losses = []
        
        for real_output, fake_output in zip(real_outputs, fake_outputs):
            real_loss = torch.mean((1 - real_output) ** 2)
            fake_loss = torch.mean(fake_output ** 2)
            discriminator_loss = real_loss + fake_loss
            losses.append(discriminator_loss)
            
        loss = sum(losses) / len(losses)
        return loss


class GeneratorAdversarialLoss(nn.Module):
    """生成器对抗损失"""
    def forward(self, fake_outputs):
        losses = []
        
        for fake_output in fake_outputs:
            loss = torch.mean((1 - fake_output) ** 2)
            losses.append(loss)
            
        loss = sum(losses) / len(losses)
        return loss


class FeatureMatchingLoss(nn.Module):
    """特征匹配损失"""
    def forward(self, real_features, fake_features):
        losses = []
        
        for real_feats, fake_feats in zip(real_features, fake_features):
            for real_feat, fake_feat in zip(real_feats, fake_feats):
                losses.append(F.l1_loss(fake_feat, real_feat.detach()))

        loss = sum(losses) / len(losses)
        return loss


class Discriminator(nn.Module):
    """组合多周期和多分辨率判别器的判别器类"""
    def __init__(self, 
                 periods=None,
                 resolutions=None, 
                 use_spectral_norm=False):
        super().__init__()
        
        # 初始化多周期判别器
        self.mpd = MultiPeriodDiscriminator(
            periods=periods,
            use_spectral_norm=use_spectral_norm
        )
        
        # 初始化多分辨率判别器
        self.mrd = MultiResolutionDiscriminator(
            resolutions=resolutions,
            use_spectral_norm=use_spectral_norm
        )
    
    def forward(self, x):
        """
        Args:
            x (Tensor): 输入音频 [B, 1, T]
        Returns:
            list of Tensor: 所有判别器的输出
            list of list of Tensor: 所有判别器的特征图
        """
        # 获取多周期判别器的输出
        mpd_outputs, mpd_features = self.mpd(x)
        
        # 获取多分辨率判别器的输出
        mrd_outputs, mrd_features = self.mrd(x)
        
        # 合并输出和特征
        outputs = mpd_outputs + mrd_outputs
        features = mpd_features + mrd_features
        
        return outputs, features


def get_warmup_cosine_schedule_fn(warmup_steps, total_steps, min_lr_scale=0.5, max_lr_scale=1.0):
    def lr_lambda(step):
        # Warmup阶段: 从 0 线性增加到 max_lr_scale
        if step < warmup_steps:
            return max_lr_scale * (float(step) / float(max(1, warmup_steps)))
        # 余弦衰减阶段: 从 max_lr_scale 余弦衰减到 min_lr_scale
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
            return min_lr_scale + (max_lr_scale - min_lr_scale) * cosine
    return lr_lambda


if __name__ == '__main__':
    accelerator = Accelerator()
    
    # 添加resume_path定义
    resume_path = None # 'vq_with_recon_loss_200e/model.epoch140.step41720.pt'  # 如果需要从checkpoint恢复，将此设置为checkpoint文件路径
    
    # 创建数据集实例
    data_dir = sys.argv[1]
    dataset = AudioDataset(data_dir, segment_length=24000, augment=False)

    # 创建数据加载器
    batch_size = 32
    num_workers = 2
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=1
    )

    # 超参数设置
    input_dim = 1  # 音频输入维度
    hidden_dims = [32, 64, 128, 256, 512]
    strides = [2, 2, 2, 4, 5]
    kernel_sizes = [4, 4, 4, 8, 10]
    num_embeddings = 1024  # 编码本大小
    embedding_dim = 32  # 嵌入向量维度
    commitment_cost = 0.25
    learning_rate = 2e-4
    num_epochs = 200
    num_quantizers = 12

    # 损失函数权重
    # recon_loss_weight = 0.2
    vq_loss_weight = 1.0
    stft_loss_weight = 0.2
    adv_weight = 0.2
    # feat_match_weight = 0.2
    feat_match_weight = 10.0

    # 实例化模型并移至 GPU
    model = EncoderDecoder(
        input_dim=input_dim,  # 音频输入通道
        output_dim=input_dim,  # 音频输出通道
        hidden_dims=hidden_dims,
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        commitment_cost=commitment_cost,
        strides=strides,
        kernel_sizes=kernel_sizes,
        num_quantizers=num_quantizers  # 指定残差量化器数量
    )

    discriminator = Discriminator()#.cuda()

    g_optimizer = optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.99),
                              eps=1e-5, weight_decay=1e-5)
    d_optimizer = optim.AdamW(discriminator.parameters(), lr=learning_rate, betas=(0.9, 0.99),
                              eps=1e-5, weight_decay=1e-5)

    if accelerator.is_main_process:
        print('#' * 80)
        print(len(dataloader))

    lr_lambda = get_warmup_cosine_schedule_fn(len(dataloader) * num_epochs // 10, len(dataloader) * num_epochs,
                                              min_lr_scale=0.5, max_lr_scale=1.0)
    g_scheduler = torch.optim.lr_scheduler.LambdaLR(g_optimizer, lr_lambda=lr_lambda)
    d_scheduler = torch.optim.lr_scheduler.LambdaLR(d_optimizer, lr_lambda=lr_lambda)

    # 损失函数
    multi_resolution_stft_loss = MultiResolutionSTFTLoss()
    d_loss_fn = DiscriminatorLoss()
    g_adv_loss_fn = GeneratorAdversarialLoss()
    feat_match_loss_fn = FeatureMatchingLoss()

    model, discriminator, g_optimizer, d_optimizer, dataloader, g_scheduler, d_scheduler = accelerator.prepare(
        model, discriminator, g_optimizer, d_optimizer, dataloader, g_scheduler, d_scheduler
    )

    start_epoch = 1
    # 添加断点重启逻辑
    if resume_path and os.path.exists(resume_path):
        print(f"Loading checkpoint from {resume_path}")
        checkpoint = torch.load(resume_path, weights_only=True)

        model.load_state_dict(checkpoint['generator_state_dict'])
        discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        g_scheduler.load_state_dict(checkpoint['g_scheduler_state_dict'])
        d_scheduler.load_state_dict(checkpoint['d_scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}")

    # 在训练开始前定义 global_step
    lr_update_steps = len(dataloader)
    global_step = (start_epoch - 1) * lr_update_steps  # 考虑断点续训的情况

    # 每隔多少步更新一次学习率
    if accelerator.is_main_process:
        print('#' * 80)
        print(model)
        print(sum(p.numel() for p in model.parameters()))
        print(lr_update_steps)

        # 创建保存模型的目录
        ckpt_dir = 'Genshin41zh_1×32_snake_200e'
        os.makedirs(ckpt_dir, exist_ok=True)
        
        # 创建 TensorBoard writer
        writer = SummaryWriter(os.path.join(ckpt_dir, 'logs'))

    # 修改训练循环
    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        discriminator.train()
        
        for batch_idx, x in enumerate(dataloader):
            # 更新 global_step
            global_step += 1
            
            # x = x.cuda(non_blocking=True)

            # Generator forward
            x_recon, vq_loss, perplexities, *_ = model(x)

            # Train Discriminator
            d_optimizer.zero_grad(set_to_none=True)
            real_outputs, real_features = discriminator(x)
            fake_outputs, _ = discriminator(x_recon.detach())
            d_loss = d_loss_fn(real_outputs, fake_outputs)
            # d_loss.backward()
            accelerator.backward(d_loss)
            
            # nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=10.0)
            d_optimizer.step()

            # Train Generator
            g_optimizer.zero_grad(set_to_none=True)
            fake_outputs, fake_features = discriminator(x_recon)

            # recon_loss = F.l1_loss(x, x_recon)
            stft_loss = multi_resolution_stft_loss(x, x_recon)
            adv_loss = g_adv_loss_fn(fake_outputs)
            feat_loss = feat_match_loss_fn(real_features, fake_features)

            g_loss = (
                # recon_loss_weight * recon_loss + 
                vq_loss_weight * vq_loss + 
                stft_loss_weight * stft_loss + 
                adv_weight * adv_loss + 
                feat_match_weight * feat_loss
            )

            # g_loss.backward()
            accelerator.backward(g_loss)
            # nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            g_optimizer.step()

            # 每 lr_update_steps 步调整一次学习率
            g_scheduler.step()
            d_scheduler.step()

            if accelerator.is_main_process:
                # 使用 TensorBoard 记录损失值
                writer.add_scalar('Loss/Generator', g_loss.item(), global_step)
                writer.add_scalar('Loss/Discriminator', d_loss.item(), global_step)
                # writer.add_scalar('Loss/Reconstruction', recon_loss.item(), global_step)
                writer.add_scalar('Loss/VQ', vq_loss.item(), global_step)
                writer.add_scalar('Loss/STFT', stft_loss.item(), global_step)
                writer.add_scalar('Loss/Adversarial', adv_loss.item(), global_step)
                writer.add_scalar('Loss/FeatureMatching', feat_loss.item(), global_step)
                
                # 记录每个量化器的困惑度
                for i, perplexity in enumerate(perplexities):
                    writer.add_scalar(f'Perplexity/Quantizer_{i+1}', perplexity.item(), global_step)
    
                # 使用 TensorBoard 记录学习率
                writer.add_scalar('LearningRate/Generator', g_optimizer.param_groups[0]['lr'], global_step)
                writer.add_scalar('LearningRate/Discriminator', d_optimizer.param_groups[0]['lr'], global_step)

            # 保存模型检查点
            if global_step % (20 * lr_update_steps) == 0 and accelerator.is_main_process:
                torch.save({
                    'generator_state_dict': model.state_dict(),
                    'discriminator_state_dict': discriminator.state_dict(),
                    'g_optimizer_state_dict': g_optimizer.state_dict(),
                    'd_optimizer_state_dict': d_optimizer.state_dict(),
                    'g_scheduler_state_dict': g_scheduler.state_dict(),
                    'd_scheduler_state_dict': d_scheduler.state_dict(),
                    'epoch': epoch,
                    'global_step': global_step  # 保存累积的 global_step
                }, os.path.join(ckpt_dir, f'model.epoch{epoch}.step{global_step}.pt'))

    if accelerator.is_main_process:
        # 关闭 TensorBoard writer
        writer.close()
