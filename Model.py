import torch
import torch.nn as nn
from torch.nn.modules.module import T
from torchvision import models
from torchsummary import summary
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """
    将图像分割成 patches 并嵌入到向量空间。
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2

        # 使用卷积层将 patches 投影到嵌入空间
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)  # (B, E, H/P, W/P)
        x = x.flatten(2)  # (B, E, N)
        x = x.transpose(1, 2)  # (B, N, E)
        return x


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        输入: (B, N, E)
        输出: (B, N, E)
        """
        # Layer Normalization
        x_norm = self.norm(x)  # (B, N, E)
        # 调整形状以适应 MultiheadAttention
        x_norm = x_norm.transpose(0, 1)  # (N, B, E)
        # 多头自注意力
        attn_output, _ = self.attn(x_norm, x_norm, x_norm)  # (N, B, E)
        attn_output = self.dropout(attn_output)
        # 恢复形状并添加残差连接
        attn_output = attn_output.transpose(0, 1)  # (B, N, E)
        x = x + attn_output
        return x


class MLPBlock(nn.Module):
    def __init__(self, embed_dim=768, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """
        输入: (B, N, E)
        输出: (B, N, E)
        """
        # Layer Normalization
        x_norm = self.norm(x)  # (B, N, E)
        # MLP
        mlp_output = self.mlp(x_norm)  # (B, N, E)
        # 添加残差连接
        x = x + mlp_output
        return x


class Attn(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        nc=64,
        dropout=0.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.n_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        # 自定义 Transformer 编码器
        self.blocks = nn.ModuleList([
            nn.Sequential(
                MultiHeadAttentionBlock(embed_dim, num_heads, dropout),
                MLPBlock(embed_dim, mlp_ratio, dropout),
            )
            for _ in range(depth)
        ])
        # 分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, nc)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs):
        """
        输入: (B, C, H, W)
        输出: (B, nc)
        """
        B = inputs.shape[0]
        x = self.patch_embed(inputs)  # (B, N, E)
        # 添加 [class] token 和位置编码
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, E)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, N+1, E)
        x = x + self.pos_embed
        x = self.dropout(x)
        # 通过自定义 Transformer 编码器
        for block in self.blocks:
            x = block(x)
        # 提取 [class] token 并分类
        x = self.norm(x)
        cls_output = torch.mean(x, dim=1)  # (B, E)
        logits = self.sigmoid(self.head(cls_output))  # (B, nc)
        out = inputs * logits.unsqueeze(-1).unsqueeze(-1)
        return out


class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, use_attn=None,
                 img_size=64, patch_size=4, embed_dim=64, depth=1, num_heads=8, nc=1, dropout=0):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.use_attn = use_attn
        if use_attn == "attn":
            self.attn = Attn(
                img_size=img_size,
                patch_size=patch_size,
                in_channels=out_channels,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                mlp_ratio=4.0,
                nc=nc,
                dropout=dropout)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        if self.use_attn is not None:
            out = self.attn(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class MResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000, use_attn=None):
        super(MResNet, self).__init__()
        self.in_channels = 64
        self.use_attn = use_attn

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # 残差块阶段
        self.layer1 = self._make_layer(block, 64, layers[0], use_attn=use_attn, img_size=56,
                                       patch_size=4, embed_dim=64, depth=4, num_heads=4, nc=64, dropout=0.1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, use_attn=use_attn, img_size=28,
                                       patch_size=4, embed_dim=64, depth=4, num_heads=4, nc=128, dropout=0.1)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, use_attn=use_attn, img_size=14,
                                       patch_size=2, embed_dim=64, depth=4, num_heads=4, nc=256, dropout=0.1)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, use_attn=use_attn, img_size=7,
                                       patch_size=2, embed_dim=64, depth=4, num_heads=4, nc=512, dropout=0.1)

        # dropout
        self.dropout1 = nn.Dropout2d(p=0.1)
        self.dropout2 = nn.Dropout2d(p=0.1)
        self.dropout3 = nn.Dropout2d(p=0.1)
        self.dropout4 = nn.Dropout2d(p=0.1)

        # 分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_channels, blocks, stride=1, use_attn=False, img_size=224, patch_size=4,
                    embed_dim=64, depth=2, num_heads=8, nc=1, dropout=0.1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample, use_attn, img_size=img_size, patch_size=patch_size,
                                embed_dim=embed_dim, depth=depth, num_heads=num_heads, nc=nc, dropout=dropout))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels, use_attn=use_attn, img_size=img_size, patch_size=patch_size,
                                embed_dim=embed_dim, depth=depth, num_heads=num_heads, nc=nc, dropout=dropout))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.dropout1(x)
        x = self.layer2(x)
        x = self.dropout2(x)
        x = self.layer3(x)
        x = self.dropout3(x)
        x = self.layer4(x)
        x = self.dropout4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# 构建MResNet-50
def resnet50(num_classes=1000, use_attn=False):
    return MResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, use_attn=use_attn)


# 参考pytorch官网例子
def MyModel(model_name, num_classes, use_attn, gray=False, pretrained=True):
    # 先创建初始模型
    model = None
    if model_name == "resnet50":
        model = resnet50(1000, use_attn=use_attn)
        pretrained_model = models.resnet50(pretrained=pretrained)

    # 从 torchvision 加载预训练权重
    pretrained_state_dict = pretrained_model.state_dict()
    model_state_dict = model.state_dict()

    # 只加载 MResNet-50 的权重，跳过 atte 部分
    for name, param in pretrained_state_dict.items():
        if name in model_state_dict and "atte" not in name:
            model_state_dict[name].copy_(param)
    model.load_state_dict(model_state_dict, strict=False)

    # 替换模型的层
    if gray:
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_features = model.fc.in_features  # 获取模型的输出层的输入特征大小
    model.fc = nn.Sequential(  # 替换原来的fc，使用我们自己的输出层
        nn.Linear(num_features, num_classes),
    )
    return model


# 测试代码
if __name__ == "__main__":
    # 创建模型实例
    model50 = MyModel(model_name="resnet50", num_classes=5, use_attn="attn", gray=False, pretrained=True)
    model50.eval()
    # 随机数据
    # x = torch.randn(1, 3, 224, 224)
    # print(model50(x))
    # summary
    summary(model50.cuda(), (3, 224, 224), device="cuda")

