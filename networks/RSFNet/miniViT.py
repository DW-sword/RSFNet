"""
miniViT module 
Reference Paper: AdaBins: Depth Estimation using Adaptive Bins (Shariq Farooq Bhat, Ibraheem Alhashim, Peter Wonka) https://arxiv.org/abs/2011.14141
Reference Code: https://github.com/shariqfarooq123/AdaBins
"""
import torch
import torch.nn as nn
import torch.nn.functional as F



class PatchTransformerEncoder(nn.Module):
    def __init__(self, in_channels, patch_size=10, embedding_dim=128,
                 num_heads=4, max_tokens=300000):
        super(PatchTransformerEncoder, self).__init__()
        encoder_layers = nn.TransformerEncoderLayer(
            embedding_dim, num_heads, dim_feedforward=1024
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers, num_layers=4
        )  # takes shape S,N,E

        self.embedding_convPxP = nn.Conv2d(
            in_channels, embedding_dim,
            kernel_size=patch_size, stride=patch_size, padding=0
        )

        # 预分配一个比较大的 max_tokens，保证 >= 你可能的最大 HW/patch_size^2
        self.positional_encodings = nn.Parameter(
            torch.rand(max_tokens, embedding_dim), requires_grad=True
        )

    def forward(self, x):
        # x: (B, C, H, W)
        embeddings = self.embedding_convPxP(x).flatten(2)  # (B, E, S), S = H' * W'
        B, E, S = embeddings.shape

        # 如果 S 超过了预设的 max_tokens，就对位置编码做一次插值
        if S > self.positional_encodings.shape[0]:
            # pe: (1, E, max_tokens) -> interpolate -> (1, E, S) -> (S, E)
            pe = self.positional_encodings.T.unsqueeze(0)              # (1, E, max_tokens)
            pe = F.interpolate(pe, size=S, mode='linear',
                               align_corners=False)                     # (1, E, S)
            pe = pe.squeeze(0).T                                        # (S, E)
        else:
            # 直接裁剪前 S 个
            pe = self.positional_encodings[:S, :]                       # (S, E)

        # embeddings: (B, E, S)
        embeddings = embeddings + pe.T.unsqueeze(0)                     # (B, E, S)

        # 变成 Transformer 需要的 S,N,E 格式
        embeddings = embeddings.permute(2, 0, 1)                        # (S, B, E)
        x = self.transformer_encoder(embeddings)                        # (S, B, E)
        return x


class PixelWiseDotProduct(nn.Module):
    def __init__(self):
        super(PixelWiseDotProduct, self).__init__()

    def forward(self, x, K):
        n, c, h, w = x.size()
        _, cout, ck = K.size()
        assert c == ck, "Number of channels in x and Embedding dimension (at dim 2) of K matrix must match"
        y = torch.matmul(x.view(n, c, h * w).permute(0, 2, 1), K.permute(0, 2, 1))  # .shape = n, hw, cout
        return y.permute(0, 2, 1).view(n, cout, h, w)



class mViT(nn.Module):
    def __init__(self, in_channels, n_query_channels=128, patch_size=16,
                 embedding_dim=128, num_heads=4, max_tokens=2000):
        super(mViT, self).__init__()
        self.n_query_channels = n_query_channels
        self.patch_transformer = PatchTransformerEncoder(
            in_channels, patch_size, embedding_dim, num_heads,
            max_tokens=max_tokens
        )
        self.dot_product_layer = PixelWiseDotProduct()

        self.conv3x3 = nn.Conv2d(
            in_channels, embedding_dim, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x):
        # n, c, h, w = x.size()
        tgt = self.patch_transformer(x.clone())  # .shape = S, N, E

        x = self.conv3x3(x)

        regression_head, queries = tgt[0, ...], tgt[1:self.n_query_channels + 1, ...]

        # Change from S, N, E to N, S, E
        queries = queries.permute(1, 0, 2)
        range_attention_maps = self.dot_product_layer(x, queries)  # .shape = n, n_query_channels, h, w

        return range_attention_maps

if __name__ == '__main__':
    a = 48
    ViT = mViT(in_channels=a, n_query_channels=a, patch_size=16,
               embedding_dim=a, num_heads=4, max_tokens=2000)
    x = torch.randn(2, a, 376, 672)
    out = ViT(x)
    print(out.shape)  # (B, n_query_channels, h, w) = (2, 48, 376, 672)

