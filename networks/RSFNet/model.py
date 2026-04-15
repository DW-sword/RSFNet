import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

import sys
sys.path.append('/home/lvpin/Desktop/UDE/models/my_model/networks/MyModel')
from miniViT import mViT


# ------------------------
# 轻量级融合（前几个 stage 用）
# ------------------------
class LightFusion(nn.Module):
    """
    轻量多模态融合（RGB 主导，NSTR 辅助）
    - 简单 concat + 1x1 conv + gate
    - 既让 NSTR 参与，又不会太重
    """
    def __init__(self, channels):
        super(LightFusion, self).__init__()
        self.gate = nn.Parameter(torch.zeros(1))
        self.conv = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, feat_rgb, feat_nstr):
        # NSTR 影响力 gate
        alpha = torch.sigmoid(self.gate)
        x = torch.cat([feat_rgb, alpha * feat_nstr], dim=1)  # (B, 2C, H, W)
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


# ------------------------
# 重型融合：跨注意力（只用在最后一层）
# ------------------------
class FeatureFusion(nn.Module):
    """
    跨注意力特征融合模块（RGB 主导，NSTR 辅助）：
    - RGB 特征作为 Query（主干）
    - NSTR 特征作为 Key / Value（辅助）
    - 融合: fused = RGB + α * CrossAttn(RGB <- NSTR) + 小 FFN refine
    """
    def __init__(self, channels, num_heads=4):
        super(FeatureFusion, self).__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm_q  = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels,
                                          num_heads=num_heads,
                                          batch_first=True)
        # 小的前馈网络做 refine
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels * 4, channels)
        )
        self.norm_out = nn.LayerNorm(channels)

        # 控制 NSTR 影响力的可学习标量（通过 sigmoid 限制到 0~1）
        self.nstr_gate = nn.Parameter(torch.zeros(1))

    def forward(self, feat1, feat2):
        """
        Args:
            feat1: RGB 编码特征 (B, C, H, W)  —— 主干
            feat2: NSTR 编码特征 (B, C, H, W) —— 辅助
        Returns:
            fused: 融合后的特征 (B, C, H, W)，以 RGB 为主
        """
        B, C, H, W = feat1.shape
        
        # (B, C, H, W) -> (B, HW, C)
        x_rgb  = feat1.flatten(2).transpose(1, 2)  # RGB
        x_nstr = feat2.flatten(2).transpose(1, 2)  # NSTR
        
        # 跨注意力：Q = RGB，K/V = NSTR
        q  = self.norm_q(x_rgb)
        kv = self.norm_kv(x_nstr)
        attn_out, _ = self.attn(query=q, key=kv, value=kv)  # (B, HW, C)

        # NSTR 影响力门控：α 在 0~1 之间
        alpha = torch.sigmoid(self.nstr_gate)  # 标量
        # 以 RGB 为主，NSTR 提供一个“修正项”
        x = x_rgb + alpha * attn_out

        # 再做一个小的 FFN refine，同样 residual
        x = x + self.ffn(self.norm_out(x))
        
        # 回到 (B, C, H, W)
        fused = x.transpose(1, 2).view(B, C, H, W)
        return fused


# ------------------------
# 双分支 Encoder：RGB=ResNet34 预训练，NSTR=轻量卷积，多 stage 融合
# ------------------------
class DualBranchEncoder(nn.Module):
    """
    RGB 分支：预训练 ResNet34 的前 4 个 stage
    NSTR 分支：轻量 conv blocks，通道数/分辨率对齐 ResNet 各 stage
    多 stage 融合策略：
      - stage1(H/4, C=64)  : LightFusion
      - stage2(H/8, C=128) : LightFusion
      - stage3(H/16, C=256): LightFusion
      - stage4(H/32, C=512): FeatureFusion（跨注意力）
    输出：四个尺度的融合特征 [f1,f2,f3,f4]
    """
    def __init__(self, in_channels1=3, in_channels2=3, base_channels=64):
        super(DualBranchEncoder, self).__init__()

        self.base_channels = base_channels
        self.encoder_channels = [
            base_channels,              # 64
            base_channels * 2,          # 128
            base_channels * 4,          # 256
            base_channels * 8,          # 512
        ]
        self.out_channels = self.encoder_channels[-1]

        # ---- RGB 分支：预训练 ResNet34 backbone ----
        backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        # stem
        self.rgb_conv1 = backbone.conv1   # 7x7, stride 2
        self.rgb_bn1   = backbone.bn1
        self.rgb_relu  = backbone.relu
        self.rgb_maxpool = backbone.maxpool
        # 4 个 stage
        self.rgb_layer1 = backbone.layer1  # 输出 C=64,  H/4
        self.rgb_layer2 = backbone.layer2  # 输出 C=128, H/8
        self.rgb_layer3 = backbone.layer3  # 输出 C=256, H/16
        self.rgb_layer4 = backbone.layer4  # 输出 C=512, H/32

        # ---- NSTR 分支：轻量 Conv blocks ----
        # stem
        self.nstr_conv1 = nn.Conv2d(in_channels2, base_channels,
                                    kernel_size=7, stride=2, padding=3, bias=False)
        self.nstr_bn1   = nn.BatchNorm2d(base_channels)
        self.nstr_relu  = nn.ReLU(inplace=True)
        self.nstr_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 4 个 stage，对应 ResNet 的 layer1~4
        self.nstr_layer1 = self._make_nstr_block(base_channels,      base_channels,      stride=1)  # 64, H/4
        self.nstr_layer2 = self._make_nstr_block(base_channels,      base_channels * 2,  stride=2)  # 128,H/8
        self.nstr_layer3 = self._make_nstr_block(base_channels * 2,  base_channels * 4,  stride=2)  # 256,H/16
        self.nstr_layer4 = self._make_nstr_block(base_channels * 4,  base_channels * 8,  stride=2)  # 512,H/32

        # ---- 多 stage 融合 ----
        self.fuse1 = LightFusion(channels=self.encoder_channels[0])   # 64
        self.fuse2 = LightFusion(channels=self.encoder_channels[1])   # 128
        self.fuse3 = LightFusion(channels=self.encoder_channels[2])   # 256
        self.fuse4 = FeatureFusion(channels=self.encoder_channels[3]) # 512（最深层跨注意力）

    def _make_nstr_block(self, in_ch, out_ch, stride):
        """
        NSTR 分支的轻量 block：Conv-BN-ReLU 两层，
        第一层可 stride=2 做下采样。
        """
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, img1, img2):
        """
        Args:
            img1: (B, 3, H, W)   RGB
            img2: (B, N, H, W)   NSTR
        Returns:
            f1: (B,  64, H/4,  W/4)
            f2: (B, 128, H/8,  W/8)
            f3: (B, 256, H/16, W/16)
            f4: (B, 512, H/32, W/32)
        """
        # ---- RGB stem ----
        x = self.rgb_conv1(img1)   # H/2
        x = self.rgb_bn1(x)
        x = self.rgb_relu(x)
        x = self.rgb_maxpool(x)    # H/4

        # ---- NSTR stem ----
        y = self.nstr_conv1(img2)  # H/2
        y = self.nstr_bn1(y)
        y = self.nstr_relu(y)
        y = self.nstr_maxpool(y)   # H/4

        # ---- Stage 1: H/4, C=64 ----
        c1 = self.rgb_layer1(x)    # (B,64,H/4,W/4)
        s1 = self.nstr_layer1(y)   # (B,64,H/4,W/4)
        f1 = self.fuse1(c1, s1)    # 轻量融合

        # ---- Stage 2: H/8, C=128 ----
        c2 = self.rgb_layer2(f1)   # 下一层以融合特征为输入
        s2 = self.nstr_layer2(s1)
        f2 = self.fuse2(c2, s2)

        # ---- Stage 3: H/16, C=256 ----
        c3 = self.rgb_layer3(f2)
        s3 = self.nstr_layer3(s2)
        f3 = self.fuse3(c3, s3)

        # ---- Stage 4: H/32, C=512 ----
        c4 = self.rgb_layer4(f3)
        s4 = self.nstr_layer4(s3)
        f4 = self.fuse4(c4, s4)    # 最深层才用跨注意力

        return f1, f2, f3, f4


# ------------------------
# U-Net style UpBlock（带跳连接）
# ------------------------
class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super(UpBlock, self).__init__()
        self.use_skip = skip_ch > 0
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + (skip_ch if self.use_skip else 0),
                      out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = self.up(x)  # 上采样

        if self.use_skip and skip is not None:
            # 计算两者公共目标尺寸（取更小的那个）
            _, _, Hs, Ws = skip.shape
            _, _, Hx, Wx = x.shape
            Ht = min(Hs, Hx)
            Wt = min(Ws, Wx)

            # 中心裁剪 skip 到 (Ht, Wt)
            if (Hs != Ht) or (Ws != Wt):
                sh = (Hs - Ht) // 2
                sw = (Ws - Wt) // 2
                skip = skip[:, :, sh:sh + Ht, sw:sw + Wt]

            # 中心裁剪 x 到 (Ht, Wt)
            if (Hx != Ht) or (Wx != Wt):
                sh = (Hx - Ht) // 2
                sw = (Wx - Wt) // 2
                x = x[:, :, sh:sh + Ht, sw:sw + Wt]

            # 现在 x, skip 一定尺寸一致
            x = torch.cat([x, skip], dim=1)

        x = self.conv(x)
        return x



# ------------------------
# Decoder：带跳连接的多层反卷积，输出 [B, decoder_channels, H, W]
# ------------------------
class Decoder(nn.Module):
    """
    Encoder 提供 4 个尺度：64,128,256,512 对应 H/4,H/8,H/16,H/32
    Decoder：
      - bottleneck: H/32, C=512
      - up3: 32->16，带 skip f3 (256)， out 256
      - up2: 16->8， 带 skip f2 (128)， out 128
      - up1: 8 ->4， 带 skip f1 (64)，  out decoder_channels
      - up0a:4 ->2，无 skip， out decoder_channels
      - up0b:2 ->1，无 skip， out decoder_channels
    """
    def __init__(self, encoder_channels, decoder_channels=48):
        super(Decoder, self).__init__()
        c1, c2, c3, c4 = encoder_channels  # [64,128,256,512]

        # 可以加个 bottleneck 1x1 做适配，这里直接用 c4 输入 up3
        self.up3 = UpBlock(in_ch=c4,          skip_ch=c3, out_ch=c3)              # 512->256
        self.up2 = UpBlock(in_ch=c3,          skip_ch=c2, out_ch=c2)              # 256->128
        self.up1 = UpBlock(in_ch=c2,          skip_ch=c1, out_ch=decoder_channels)# 128->dec
        self.up0a = UpBlock(in_ch=decoder_channels, skip_ch=0, out_ch=decoder_channels)
        self.up0b = UpBlock(in_ch=decoder_channels, skip_ch=0, out_ch=decoder_channels)

    def forward(self, features, out_size):
        """
        Args:
            features: (f1,f2,f3,f4) 四个尺度的融合特征
            out_size: 目标空间尺寸 (H, W)
        Returns:
            dec_feat: (B, decoder_channels, H, W)
        """
        f1, f2, f3, f4 = features  # f1:64,H/4; f2:128,H/8; f3:256,H/16; f4:512,H/32

        x = f4
        x = self.up3(x, f3)    # H/16, C=256
        x = self.up2(x, f2)    # H/8,  C=128
        x = self.up1(x, f1)    # H/4,  C=dec
        x = self.up0a(x, None) # H/2,  C=dec
        x = self.up0b(x, None) # H,    C=dec

        # 最后再做一次中心裁剪到精确的 (H, W)
        _, _, Hc, Wc = x.shape
        Ht, Wt = out_size
        if Hc != Ht or Wc != Wt:
            start_h = max((Hc - Ht) // 2, 0)
            start_w = max((Wc - Wt) // 2, 0)
            x = x[:, :, start_h:start_h + Ht, start_w:start_w + Wt]

        return x


# ------------------------
# mViT 全局特征编码（不再用 bins，只用 range_attention_maps）
# ------------------------
class MViTGlobalContext(nn.Module):
    """
    mViT 只做全局特征建模：
    - 输入 / 输出空间分辨率相同 (H,W)
    - 返回 range_attention_maps 作为增强后的特征图 [B,C,H,W]
    """
    def __init__(self, channels):
        super(MViTGlobalContext, self).__init__()
        self.mvit = mViT(
            in_channels=channels,
            n_query_channels=channels,
            patch_size=16,
            embedding_dim=channels,
            num_heads=4,
            max_tokens=2000
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            feat_enhanced: (B, C, H, W)
        """
        range_attention_maps = self.mvit(x)
        return range_attention_maps


# ------------------------
# 深度回归头
# ------------------------
class DepthRegressionHead(nn.Module):
    """深度回归头：在原尺度特征上回归 1 通道深度"""
    def __init__(self, in_channels, hidden_channels=64):
        super(DepthRegressionHead, self).__init__()
        
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            depth: (B, 1, H, W)
        """
        return self.head(x)


# ------------------------
# 总模型
# ------------------------
class Model(nn.Module):
    """
    双分支深度估计模型：
      Encoder: RGB(ResNet34) + NSTR 轻量分支，多 stage 融合（前轻后重）
      Decoder: U-Net 风格多层反卷积 + 跳连接，输出 [B, decoder_channels, H, W]
      mViT   : 在 [B, decoder_channels, H, W] 上做全局特征编码
      Head   : 深度回归头，输出深度图 (B,1,H,W)
    """
    def __init__(
        self,
        in_channels1=3,
        in_channels2=3,
        base_channels=64,
        decoder_channels=48,
        min_depth=0.1,
        max_depth=10.0
    ):
        super(MyModel, self).__init__()
        self.min_depth = min_depth
        self.max_depth = max_depth
        
        # 双分支编码器（内部多 stage 融合）
        self.encoder = DualBranchEncoder(in_channels1, in_channels2, base_channels)
        
        # Decoder：带 skip 的多层反卷积
        self.decoder = Decoder(
            encoder_channels=self.encoder.encoder_channels,
            decoder_channels=decoder_channels
        )
        
        # mViT 全局建模
        self.mvit_block = MViTGlobalContext(channels=decoder_channels)
        
        # 深度回归头
        self.depth_head = DepthRegressionHead(
            in_channels=decoder_channels,
            hidden_channels=64
        )
        self.act = nn.Sigmoid()

    def forward(self, img1, img2):
        """
        Args:
            img1: RGB图像 (B, 3, H, W)
            img2: NSTR特征图 (B, N, H, W)
        Returns:
            depth: (B, 1, H, W)  深度图
        """
        B, _, H, W = img1.shape

        # 1) 双分支编码 + 多 stage 融合
        # print(img1.shape,img1.dtype,img2.shape,img2.dtype)
        f1, f2, f3, f4 = self.encoder(img1, img2)   # 多尺度融合特征
        # print(f1.shape,f2.shape,f3.shape,f4.shape)

        # 2) Decoder + 跳连接，上采样到原尺度 [B, C_dec, H, W]
        dec_feat = self.decoder((f1, f2, f3, f4), out_size=(H, W))
        # print(dec_feat.shape)

        # 3) mViT 全局建模
        glob_feat = self.mvit_block(dec_feat)
        # print(glob_feat.shape)

        # 4) 深度回归
        depth = self.act(self.depth_head(glob_feat))

        depth = depth * (self.max_depth - self.min_depth) + self.min_depth

        return depth
