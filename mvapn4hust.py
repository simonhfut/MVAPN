import torch
import pandas as pd
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from scipy.fft import fft
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
import matplotlib
matplotlib.use('Agg')  # 非交互后端
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, f1_score, confusion_matrix, roc_auc_score, roc_curve)
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D


#  数据路径
base_dir = r'/home/u2024171473/cm/merged_csv_HUST'

#  源域 （每个故障 509 个样本，源域共 3825 个样本，训练集共 3060 个样本）
src_files = [
     # (f'{base_dir}/20Hz_0Load.csv', 0), # B
      #  (f'{base_dir}/20Hz_1Load.csv', 2), # A
     #  (f'{base_dir}/30Hz_0Load.csv', 1), # I
        (f'{base_dir}/35Hz_4Load.csv', 0), # C
     #  (f'{base_dir}/20Hz_3Load.csv', 3), # G
      # (f'{base_dir}/40Hz_1Load.csv', 0), # D
       # (f'{base_dir}/40Hz_0Load.csv', 1), # E
       (f'{base_dir}/25Hz_3Load.csv', 1), # O
       (f'{base_dir}/40Hz_3Load.csv', 2) # H
]

#  目标域

tgt_file = f'{base_dir}/40Hz_1Load.csv'
#tgt_file = f'{base_dir}/30Hz_0Load.csv'
#tgt_file = f'{base_dir}/L1Hz_VS_0_40_0Load.csv'
#tgt_file = f'{base_dir}/25Hz_3Load.csv'
#tgt_file = f'{base_dir}/40Hz_3Load.csv'
#tgt_file = f'{base_dir}/35Hz_4Load.csv'
#tgt_file = f'{base_dir}/40Hz_0Load.csv'
#tgt_file = f'{base_dir}/20Hz_3Load.csv'
#tgt_file = f'{base_dir}/20Hz_1Load.csv'
#tgt_file = f'{base_dir}/20Hz_0Load.csv'



# ---------- 数据预处理函数 ----------
def handle_missing(df):
    """处理缺失值"""
    return df.dropna().reset_index(drop=True)



# ------ 源域数据处理 ----------
src_data = []
label_col_name = "label"
OOD_label_original = 1

for file_path, domain_label in src_files:
    df = pd.read_csv(file_path)
    src_label = df.columns[-1]
    feature = df.columns[:-1]

    selected_df = df.copy()
    selected_df['domain'] = domain_label
    #  过滤掉原始OOD标签
    selected_df = selected_df[selected_df[label_col_name] != OOD_label_original].copy()
    #  将所有大于原始OOD标签的ID标签值减1，以保证标签连续性
    selected_df.loc[selected_df[label_col_name] > OOD_label_original, label_col_name] -= 1
    src_data.append(selected_df)

# 合并源域数据并预处理
src_df = pd.concat(src_data, ignore_index=True)
src_df = handle_missing(src_df)

# 在处理源域数据前定义列名划分
x_cols = [col for col in src_df.columns if col.startswith("X_")]
y_cols = [col for col in src_df.columns if col.startswith("Y_")]
z_cols = [col for col in src_df.columns if col.startswith("Z_")]

# 三通道合并成一个 ndarray: shape = (num_samples, 3, 2048)
X_trainval = src_df[x_cols + y_cols + z_cols].values.reshape(-1, 3, 2048).astype(np.float32)
y_trainval = src_df[src_label].values
d_trainval = src_df['domain'].values

# ========== 划分训练集和验证集 ==========
train_indices, val_indices = train_test_split(
    np.arange(len(X_trainval)),
    test_size=0.2,
    random_state=42,
    stratify=y_trainval
)

X_train, y_train, d_train = X_trainval[train_indices], y_trainval[train_indices], d_trainval[train_indices]
X_val, y_val, d_val = X_trainval[val_indices], y_trainval[val_indices], d_trainval[val_indices]


def target_files(tgt_file):
    df = pd.read_csv(tgt_file)
    df.rename(columns={df.columns[-1]: 'label'}, inplace=True)
    tgt_domain_label = tgt_file.split('\\')[-1]
    df = df.copy()
    df['target_domain'] = tgt_domain_label

    # 处理缺失值和归一化
    df = handle_missing(df)

    return df


# 读取并处理单个目标域数据
single_tgt_df = target_files(tgt_file)

# 动态计算最终参数
id_num_classes = len(src_df[label_col_name].unique())
ood_label_new = id_num_classes
num_classes_total = id_num_classes + 1
num_domains = len(src_df['domain'].unique())

print(f"ID_labels: {id_num_classes}, New OOD_label: {ood_label_new},"
      f" Total num_classes : {num_classes_total}, num_domains: {num_domains}\n")

# 创建布尔掩码
is_ood_mask = (single_tgt_df[label_col_name] == OOD_label_original)
is_id_and_greater_mask = (~is_ood_mask) & (single_tgt_df[label_col_name] > OOD_label_original)

# 1. 对ID标签中所有大于原始OOD标签的值减1
single_tgt_df.loc[is_id_and_greater_mask, label_col_name] -= 1
single_tgt_df.loc[is_ood_mask, label_col_name] = ood_label_new  # 2. 将原始OOD标签映射为新的OOD标签

# 特征列和标签列
x_cols = [col for col in single_tgt_df.columns if col.startswith("X_")]
y_cols = [col for col in single_tgt_df.columns if col.startswith("Y_")]
z_cols = [col for col in single_tgt_df.columns if col.startswith("Z_")]

# x (样本数, 3, 2048)
X_test = single_tgt_df[x_cols + y_cols + z_cols].values.reshape(-1, 3, 2048).astype(np.float32)
y_test = single_tgt_df['label'].astype(np.int64).values


# ---------- 对样本分集标准化 ----------
class FrequencyAugmentor(nn.Module):
    def __init__(self, p=0.5, amp_scale=(0.8, 1.2), mask_ratio=0.1, noise_level=0.01):
        super().__init__()
        self.p = p
        self.amp_scale = amp_scale
        self.mask_ratio = mask_ratio
        self.noise_level = noise_level

    # forward 方法现在接收一个额外的 training 参数
    def forward(self, x_fft, training=True):

        if not training or torch.rand(1) > self.p:  # 使用传入的 training 参数
            return x_fft

        # --- 这里的解包现在是安全的，因为只有训练时才会执行 ---
        batch_size, num_channels, seq_len = x_fft.shape
        device = x_fft.device

        # --- 1. 随机幅值调制 ---
        # 为每个样本和通道生成一个随机缩放因子
        scaling_factor = torch.rand(batch_size, num_channels, 1, device=device) * \
                         (self.amp_scale[1] - self.amp_scale[0]) + self.amp_scale[0]
        augmented_fft = x_fft * scaling_factor

        # --- 2. 随机频率遮挡 ---
        num_mask = int(self.mask_ratio * seq_len)
        if num_mask > 0:
            # 为batch中的每个样本独立生成遮挡位置
            for i in range(batch_size):
                mask_start = np.random.randint(0, seq_len - num_mask)
                augmented_fft[i, :, mask_start:mask_start + num_mask] = 0

        # --- 3. 添加随机噪声 ---
        if self.noise_level > 0:
            noise = torch.randn_like(augmented_fft) * self.noise_level * torch.max(augmented_fft)
            augmented_fft += noise
            # 确保增强后的值不为负
            augmented_fft = torch.clamp(augmented_fft, min=0)

        return augmented_fft


#封装
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, scaler_mean, scaler_std, domains=None, training=False, augmentor=None):

        self.X_time_domain = X
        self.y = torch.tensor(y, dtype=torch.long)

        # 存储从训练集计算的标准化参数
        self.scaler_mean = scaler_mean
        self.scaler_std = scaler_std

        self.domains = domains
        if self.domains is not None:
            self.domains = torch.tensor(domains, dtype=torch.long)

        self.has_domain = domains is not None
        self.training = training
        self.augmentor = augmentor

    def __len__(self):
        return len(self.X_time_domain)

    def __getitem__(self, idx):
        # 1. 获取原始时域数据并转为 Tensor
        x_time = torch.tensor(self.X_time_domain[idx], dtype=torch.float32)  # shape: (3, 2048)
        y = self.y[idx]

        # 2. 中心化 (减去均值) - 沿着时间轴
        x_centered = x_time - torch.mean(x_time, dim=-1, keepdim=True)

        # 3. FFT 变换 - 沿着时间轴
        x_fft_full = torch.fft.fft(x_centered, dim=-1)

        # 4. 取幅值谱的前半部分
        N = x_fft_full.shape[-1]
        x_fft_amp = torch.abs(x_fft_full[:, :N // 2])  # shape: (3, 1024)

        # 5. 标准化 (使用从训练集计算的 mean 和 std)
        x_scaled = (x_fft_amp - self.scaler_mean) / self.scaler_std

        # 6. (仅训练时) 应用数据增强
        if self.augmentor is not None:
            x_scaled = self.augmentor(x_scaled.unsqueeze(0), training=self.training).squeeze(0)

        if self.has_domain:
            d = self.domains[idx]
            return x_scaled, y, d
        else:
            return x_scaled, y

    @staticmethod
    def calculate_scalers(X_train_time_domain):

        print("正在从训练集计算标准化参数 (mean, std)...")

        # 对所有训练样本进行中心化和FFT，这可能会消耗一些内存和时间
        num_samples, _, N = X_train_time_domain.shape
        X_centered = X_train_time_domain - np.mean(X_train_time_domain, axis=2, keepdims=True)
        X_fft = fft(X_centered)
        X_fft_amp = np.abs(X_fft[:, :, :N // 2])

        # 计算均值和标准差
        mean = np.mean(X_fft_amp, axis=(0, 2), keepdims=True)
        std = np.std(X_fft_amp, axis=(0, 2), keepdims=True)
        std[std == 0] = 1e-8  # 防止除以零

        mean = torch.from_numpy(mean).float().squeeze(0)  # (1, 3, 1) -> (3, 1)
        std = torch.from_numpy(std).float().squeeze(0)

        print("标准化参数计算完成。")
        return mean, std


scaler_mean, scaler_std = TimeSeriesDataset.calculate_scalers(X_train)
# 2. 实例化您的数据增强器
freq_augmentor = FrequencyAugmentor(
    p=0.7,
    amp_scale=(0.7, 1.3),
    mask_ratio=0.15,
    noise_level=0
)

# 创建数据集实例
train_dataset = TimeSeriesDataset(
    X=X_train,
    y=y_train,
    scaler_mean=scaler_mean,
    scaler_std=scaler_std,
    domains=d_train,
    training=True,
    augmentor=freq_augmentor
)

val_dataset = TimeSeriesDataset(
    X=X_val,
    y=y_val,
    scaler_mean=scaler_mean,  # 使用从训练集得到的 mean
    scaler_std=scaler_std,  # 使用从训练集得到的 std
    domains=None,
    training=False
)

test_dataset = TimeSeriesDataset(
    X=X_test,
    y=y_test,
    scaler_mean=scaler_mean,  # 使用从训练集得到的 mean
    scaler_std=scaler_std,  # 使用从训练集得到的 std
    domains=None,
    training=False
)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)


# ================= 模型架构 =================
#  DANN域判别器
class Discriminator(nn.Module):
    def __init__(self, latent_dim, num_domains):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, num_domains)
        )

    def forward(self, z, alpha):
        z_rev = grad_reverse(z, alpha)
        return self.net(z_rev)  # 返回的是domain-logits（未经过softmax）


# CADN域判别器
class ConditionalDiscriminator(nn.Module):
    def __init__(self, latent_dim, num_classes, num_domains):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.num_domains = num_domains

        self.net = nn.Sequential(
            nn.Linear(latent_dim * num_classes, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, num_domains)
        )

    def forward(self, z, cls_logits, alpha):
        p = torch.softmax(cls_logits, dim=1)

        # 1. 先构造条件特征 (不使用GRL)
        batch_size = z.size(0)
        z_expanded = z.unsqueeze(2)
        p_expanded = p.unsqueeze(1)
        cond_feat = torch.bmm(z_expanded, p_expanded)
        cond_feat = cond_feat.view(batch_size, -1)

        # 2. 对构造好的条件特征应用GRL
        cond_feat_rev = grad_reverse(cond_feat, alpha)

        # 3. 将经过GRL的特征送入判别器
        dom_logit = self.net(cond_feat_rev)

        return dom_logit


#  分类器
class Classifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=256):
        super().__init__()
        self.feature_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, z):
        features = self.feature_layers(z)
        logits = self.output_layer(features)
        return logits

    def get_pre_logits_features(self, z):
        return self.feature_layers(z)


# 反向梯度层
class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x, alpha):
    return GradReverse.apply(x, alpha)


# 单个残差块，应用于encoder
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.drop = nn.Dropout(0.5)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        identity = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.drop(self.bn2(self.conv2(x)))
        x += self.shortcut(identity)
        out = self.relu(x)
        return out


#  encoder 特征提取
class ResNetEncoder(nn.Module):
    def __init__(self, input_channels=1, output_dim=64):
        super(ResNetEncoder, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 64, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc_block = nn.Sequential(
            nn.Linear(128, output_dim),
            nn.ReLU(inplace=True)  # <-- 关键的改动
        )
        self._initialize_weights()

    def _make_layer(self, block, out_channels, num_blocks, stride):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))  # (B, 64, L/2)
        x = self.maxpool(x)  # (B, 64, L/4)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        z = self.fc_block(x)
        return z


# 单分支结构（encoder + classifier + domain discriminator）
class ResNetBranch(nn.Module):
    def __init__(self, input_channels, latent_dim, num_classes, num_domains, use_conditional=False,
                 classifier_hidden_dim=256):
        super().__init__()
        self.encoder = ResNetEncoder(input_channels, latent_dim)
        self.classifier = Classifier(input_dim=latent_dim, num_classes=num_classes, hidden_dim=classifier_hidden_dim)
        self.use_conditional = use_conditional

        if use_conditional:
            self.domain_discriminator = ConditionalDiscriminator(latent_dim, num_classes, num_domains)
        else:
            self.domain_discriminator = Discriminator(latent_dim, num_domains)

    def forward(self, x, alpha):
        z = self.encoder(x)
        cls_logit = self.classifier(z)

        if self.use_conditional:
            dom_logit = self.domain_discriminator(z, cls_logit, alpha)
        else:
            dom_logit = self.domain_discriminator(z, alpha)

        return cls_logit, z, dom_logit


# 将原始特征 z 投影到单位超球面上，用角度区分类别，强化类间边界，使特征具有更强的可判别性
class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50, easy_margin=False):
        super(ArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.easy_margin = easy_margin
        self.cos_m = torch.cos(torch.tensor(m))
        self.sin_m = torch.sin(torch.tensor(m))
        self.th = torch.cos(torch.tensor(torch.pi - m))
        self.mm = torch.sin(torch.tensor(torch.pi - m)) * m

    def forward(self, input, label):
        # --------------------------- cos(theta) & phi(theta) ---------------------------
        # 计算角度cosine相似度
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))

        # 计算cos(θ+m)，角度m
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # --------------------------- convert label to one-hot ---------------------------
        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)  # 应用 margin
        output *= self.s  # 乘上缩放因子 s

        return output  # logits，每个类的“得分”


# ----- 3分支+全局融合模型 ------
class MultiBranchResNet(nn.Module):
    def __init__(self, latent_dim, num_classes, num_domains, num_branches=3):
        super().__init__()

        self.branches = nn.ModuleList([
            ResNetBranch(
                input_channels=1,
                latent_dim=latent_dim,
                num_classes=num_classes,
                num_domains=num_domains
            )
            for _ in range(num_branches)
        ])

        # <-- 新增：定义全局分类器 -->
        # 输入维度是三个分支特征拼接后的维度 (latent_dim * 3)
        self.global_classifier = Classifier(
            input_dim=latent_dim * num_branches,
            num_classes=num_classes
            # 可以为全局分类器设置不同的hidden_dim或dropout
        )

        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.num_branches = num_branches

        self.csct_heads = nn.ModuleList([
            ArcMarginProduct(
                in_features=latent_dim,
                out_features=num_classes
            )
            for _ in range(num_branches)
        ])

        prototypes_tensor = torch.zeros(num_branches, num_classes, latent_dim)
        self.register_buffer('prototypes', prototypes_tensor)

    def forward(self, x, alpha=1.0):
        # 1. 正常通过每个独立分支
        logits_list = []
        z_list = []
        domain_logits_list = []

        for i, branch in enumerate(self.branches):
            xi = x[:, i:i + 1, :]
            cls_logit, z, dom_logit = branch(xi, alpha)
            logits_list.append(cls_logit)
            z_list.append(z)
            domain_logits_list.append(dom_logit)

        # 2. <-- 特征拼接与全局分类 -->
        # 将三个分支的特征 z 在维度1上拼接
        z_fused = torch.cat(z_list, dim=1)

        # 将融合后的特征输入到全局分类器
        global_logits = self.global_classifier(z_fused)

        # 3. <-- 新增：最终预测结果融合 -->
        # 将三个分支的 logits 和全局的 logits 放在一起
        all_logits = logits_list + [global_logits]

        # 使用平均法进行融合，得到最终的预测结果
        final_fused_logits = torch.stack(all_logits, dim=0).mean(dim=0)

        # <-- 返回新的输出 -->
        # 返回最终的融合预测、独立的 logits 列表、全局 logits、特征列表和域预测列表
        return final_fused_logits, logits_list, global_logits, z_list, domain_logits_list


# ------------------------------  损失函数与训练配置 ------------------------------
#  一致性约束损失， 作用于logits  (在视角层面)
def symmetric_mse_loss(logits_list):
    loss = 0.0
    num_branches = len(logits_list)

    for i in range(num_branches):
        for j in range(i + 1, num_branches):
            loss += F.mse_loss(logits_list[i], logits_list[j])

    return loss / (num_branches * (num_branches - 1) / 2)


#  鼓励不同分支（视角）的输出具有差异性,相似度越高，loss越大 互补
def diversity_loss(z_list):
    loss = 0.0
    num_branches = len(z_list)

    for i in range(num_branches):
        zi = F.normalize(z_list[i], dim=1)
        for j in range(i + 1, num_branches):
            zj = F.normalize(z_list[j], dim=1)
            cosine_sim = F.cosine_similarity(zi, zj, dim=1)  # batch-wise sim
            loss += cosine_sim.mean()  # 分支间余弦相似度的均值

    return loss / (num_branches * (num_branches - 1) / 2)


#综合sym+div
def calculate_view_contrastive_loss(logits_list, z_list, lambda_sym, lambda_div):
    loss_consistency = symmetric_mse_loss(logits_list)  # 只对3个独立分支的预测结果做一致性约束
    loss_diversity = diversity_loss(z_list)
    total_view_loss = (lambda_sym * loss_consistency) - (lambda_div * loss_diversity)

    return total_view_loss


def csct_loss(z, yb, arcface_head, lambda_irm=0.5):  # (在类层面作用)

    # 1. 建立一个有“安全边界”的特征空间，强制模型学习一个角度区分性强的特征表示
    arc_logits = arcface_head(z, yb)  # 通过ArcMarginProduct生成修正后的logits
    loss_rmcl_per_sample = F.cross_entropy(arc_logits, yb, reduction='none')  # 记录每个样本的CE损失
    loss_rmcl = loss_rmcl_per_sample.mean()  # 所有样本平均后的交叉熵损失

    # 2. 方差表示控制，最小化同一类别内样本损失值的方差，使类内的表示更为紧凑，提升类内表示的一致性
    loss_irm = 0.0

    for c in torch.unique(yb):
        # 找到属于类别c的样本的损失
        class_mask = (yb == c)
        class_losses = loss_rmcl_per_sample[class_mask]

        # 如果该类别在batch中只有一个样本，方差为0，跳过
        if len(class_losses) > 1:
            loss_irm += torch.var(class_losses)  # 计算属于该类别的所有样本CE损失的方差

    # 如果batch中有类别，则对irm损失取平均，防止batch size影响
    num_unique_classes = len(torch.unique(yb))
    if num_unique_classes > 0:
        loss_irm = loss_irm / num_unique_classes

    # 3. 组合CSCT损失
    total_csct_loss = loss_rmcl + lambda_irm * loss_irm

    return total_csct_loss, loss_rmcl_per_sample


# 合成远离所有类中心的伪OOD样本
def generate_ood(prototypes, num_samples, device, distance_threshold=0.5, noise_magnitude=0.2):
    # 首先计算全局原型（在多分支间取平均）
    global_prototypes = prototypes.mean(dim=0)
    num_classes, feature_dim = global_prototypes.shape

    if num_classes < 2:
        return None

    # === 为了筛选，我们生成比需求更多的候选样本 ===
    # 我们将 num_samples 分配给三种不同的策略
    candidate_samples = int(num_samples * 2.5)  # 增加候选池大小以应对筛选

    # 确定每种策略生成的样本数量
    num_interp = candidate_samples // 3
    num_extrap = candidate_samples // 3
    num_noise = candidate_samples - num_interp - num_extrap

    all_candidates = []

    # --- 策略1: 中心区域插值 (你原来的方法，稍微扩大范围) ---
    if num_interp > 0:
        idx1 = torch.randint(0, num_classes, (num_interp,), device=device)
        idx2 = torch.randint(0, num_classes, (num_interp,), device=device)
        # 确保 idx1 和 idx2 不相同
        mask = (idx1 == idx2)
        while mask.any():
            idx2[mask] = torch.randint(0, num_classes, (mask.sum(),), device=device)
            mask = (idx1 == idx2)

        p1 = global_prototypes[idx1]
        p2 = global_prototypes[idx2]
        # alpha 在 [0.1, 0.9] 之间，覆盖更广的中心区域
        alpha = torch.rand(num_interp, 1, device=device) * 0.8 + 0.1
        interp_ood = alpha * p1 + (1.0 - alpha) * p2
        all_candidates.append(interp_ood)

    # --- 策略2: 大胆外插 ---
    if num_extrap > 0:
        idx1 = torch.randint(0, num_classes, (num_extrap,), device=device)
        idx2 = torch.randint(0, num_classes, (num_extrap,), device=device)
        mask = (idx1 == idx2)
        while mask.any():
            idx2[mask] = torch.randint(0, num_classes, (mask.sum(),), device=device)
            mask = (idx1 == idx2)

        p1 = global_prototypes[idx1]
        p2 = global_prototypes[idx2]
        # alpha 在 [-0.5, 1.5] 之间，允许样本生成在线段的外部
        # (rand * 2 - 1) -> [-1, 1], * 0.5 -> [-0.5, 0.5], + 0.5 -> [0, 1].
        # Let's make it simpler:
        alpha = (torch.rand(num_extrap, 1, device=device) * 2.0 - 0.5)  # alpha in [-0.5, 1.5]
        extrap_ood = alpha * p1 + (1.0 - alpha) * p2
        all_candidates.append(extrap_ood)

    # --- 策略3: 原型加噪 ---
    if num_noise > 0:
        # 随机选择一些原型作为基础
        base_proto_indices = torch.randint(0, num_classes, (num_noise,), device=device)
        base_protos = global_prototypes[base_proto_indices]

        # 生成与原型标准差相关的噪声
        proto_std = global_prototypes.std(dim=0)  # 计算每个特征维度的标准差
        noise = torch.randn(num_noise, feature_dim, device=device) * proto_std * noise_magnitude

        noise_ood = base_protos + noise
        all_candidates.append(noise_ood)

    # 合并所有候选样本
    if not all_candidates:
        return None
    pseudo_ood_candidates = torch.cat(all_candidates, dim=0)

    # === [核心] 统一进行距离筛选 (与之前相同) ===
    with torch.no_grad():
        dists = torch.cdist(pseudo_ood_candidates, global_prototypes, p=2.0)
        min_dists, _ = torch.min(dists, dim=1)
        keep_mask = (min_dists > distance_threshold)

    high_quality_ood = pseudo_ood_candidates[keep_mask]

    if high_quality_ood.shape[0] == 0:
        # 如果筛选后一个都没有，可以尝试返回未筛选的，或者干脆返回None
        # print("Warning: No OOD samples passed the distance threshold.")
        return None

    # 如果筛选后样本仍然过多，随机选择返回
    if high_quality_ood.shape[0] > num_samples:
        indices = torch.randperm(high_quality_ood.shape[0], device=device)[:num_samples]
        high_quality_ood = high_quality_ood[indices]

    return high_quality_ood


@dataclass
class TrainConfig:
    lambda_adv: float = 0.2
    lambda_csct: float = 0.2
    lambda_sym: float = 0.3
    lambda_div: float = 0
    lambda_irm: float = 0.5
    gamma: float = 10.0

    # --- 动态原型更新及OOD合成超参 ---
    proto_beta: float = 0.99
    proto_gamma_update: float = 1e-4

    ood_enable_f1_threshold: float = 0.96  # 当val F1超过此值时启动合成OOD
    ood_lambda_increment: float = 0.05  # 每个epoch增加的权重值
    lambda_pseudo_ood_max: float = 0.5  # OOD损失的最大权重
    lambda_dist_push: float = 0.5
    ood_dist_threshold: float = 0.6


def train_epoch(model, loader, optimizer, epoch, num_epochs,
                config: TrainConfig,
                current_lambda_ood: float):
    model.train()
    total_generated_ood_this_epoch = 0
    all_labels, all_preds = [], []

    total_loss = total_loss_cls = total_loss_domain = total_loss_view = \
        total_loss_csct = total_loss_ood = total_loss_push = 0.0

    steps_per_epoch = len(loader)
    total_steps = num_epochs * steps_per_epoch

    for i, (xb, yb, db) in enumerate(loader):
        p = (epoch * steps_per_epoch + i) / total_steps
        alpha = 2. / (1. + torch.exp(-config.gamma * torch.tensor(p))) - 1
        xb, yb, db = xb.to(device), yb.to(device), db.to(device)

        optimizer.zero_grad()
        final_fused_logits, logits_list, global_logits, z_list, disc_out_list = model(xb, alpha=alpha)

        # === Classification loss  ===
        loss_cls = criterion_cls(final_fused_logits, yb)
        # <-- 计算融合3分支特征额辅助分类损失 -->
        loss_cls_global = criterion_cls(global_logits, yb)
        # === Domain adversarial loss ===
        loss_domain = sum(criterion_domain(disc_out, db) for disc_out in disc_out_list)
        # === sym+cons loss ===
        loss_view = calculate_view_contrastive_loss(
            logits_list,
            z_list,
            config.lambda_sym,
            config.lambda_div
        )

        # === CSCT loss ===
        loss_csct_val = 0.0
        per_sample_csct_losses_list = []
        for branch_idx, z in enumerate(z_list):
            head = model.csct_heads[branch_idx]
            total_loss, per_sample_loss = csct_loss(z, yb, head, config.lambda_irm)
            loss_csct_val += total_loss
            per_sample_csct_losses_list.append(per_sample_loss)
        loss_csct_val /= len(z_list)

        # === OOD loss ===
        loss_pseudo_ood = 0.0
        loss_dist_push = 0.0

        # 只有当权重 > 0 时，才执行生成伪OOD
        if current_lambda_ood > 0:
            current_prototypes = model.prototypes.detach()
            pseudo_z = generate_ood(
                current_prototypes,
                num_samples=xb.size(0),
                device=device,
                distance_threshold=config.ood_dist_threshold
            )

            if pseudo_z is not None:
                total_generated_ood_this_epoch += pseudo_z.shape[0]

                all_pseudo_logits = [branch.classifier(pseudo_z) for branch in model.branches]
                pseudo_z_fused = torch.cat([pseudo_z] * model.num_branches, dim=1)
                all_pseudo_logits.append(model.global_classifier(pseudo_z_fused))

                # for idx, logits in enumerate(all_pseudo_logits):
                #     probs = F.softmax(logits, dim=1)
                #     entropies = (-probs * torch.log(probs + 1e-8)).sum(dim=1)
                #     print(f"[Epoch {epoch}] Branch {idx} avg entropy: {entropies.mean().item():.4f}")

                total_kl_loss = sum(
                    F.kl_div(F.log_softmax(logits, dim=1), torch.full_like(logits, 1.0 / logits.shape[1]),
                             reduction='batchmean') for logits in all_pseudo_logits)
                loss_pseudo_ood = total_kl_loss / len(all_pseudo_logits)

                global_prototypes = current_prototypes.mean(dim=0)
                dists_sq = torch.cdist(pseudo_z, global_prototypes, p=2.0) ** 2
                min_dists_sq, _ = torch.min(dists_sq, dim=1)
                loss_dist_push = -min_dists_sq.mean()

        # =======  Total loss  =======
        loss = (loss_cls + 0.3 * loss_cls_global
                + config.lambda_adv * loss_domain
                + loss_view
                + config.lambda_csct * loss_csct_val
                + config.lambda_dist_push * loss_dist_push
                + current_lambda_ood * loss_pseudo_ood
                )

        loss.backward()
        optimizer.step()

        # --- 核心：动态更新全局原型 ---
        with torch.no_grad():
            for branch_idx in range(len(z_list)):
                z = z_list[branch_idx]
                per_sample_losses = per_sample_csct_losses_list[branch_idx]
                unique_labels = torch.unique(yb)

                for c in unique_labels:
                    class_mask = (yb == c)
                    class_features = z[class_mask]
                    class_losses = per_sample_losses[class_mask]

                    if len(class_features) == 0:
                        continue

                    H_avg = torch.mean(class_features, dim=0)  # 当前batch的类中心
                    P_old = model.prototypes[branch_idx, c, :]
                    N = len(class_features)

                    loss_var = torch.var(class_losses, unbiased=False)
                    loss_var = 0.0 if torch.isnan(loss_var) else loss_var
                    max_loss = torch.max(class_losses) if N > 0 else 1.0
                    normalized_var = loss_var / (max_loss + 1e-6)  # 归一化到[0,1]

                    # --- 动态更新率 ---
                    update_rate = (1.0 - config.proto_beta) / (config.proto_gamma_update + normalized_var * N + 1e-6)
                    # --- 更新原型 ---
                    model.prototypes[branch_idx, c, :] = (
                            config.proto_beta * P_old + update_rate * (H_avg - P_old)
                    )
        all_labels.extend(yb.cpu().numpy())
        all_preds.extend(final_fused_logits.argmax(1).cpu().numpy())

        total_loss += loss.item()
        total_loss_cls += loss_cls.item()
        total_loss_domain += loss_domain.item()
        total_loss_view += loss_view.item()
        total_loss_csct += loss_csct_val.item()

        if isinstance(loss_dist_push, torch.Tensor):
            total_loss_push += loss_dist_push.item()
        else:
            total_loss_push += loss_dist_push

        if isinstance(loss_pseudo_ood, torch.Tensor):
            total_loss_ood += loss_pseudo_ood.item()
        else:
            total_loss_ood += loss_pseudo_ood

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')

    print(f"Generated OODs: {total_generated_ood_this_epoch}")
    if (epoch + 1) % 5 == 0:
        n = len(loader)
        print(f"[Epoch {epoch + 1}] Losses - "
              f"Total: {avg_loss:.2f}, "

              f"Cls: {total_loss_cls / n:.2f}, "
              f"Dom: {total_loss_domain / n:.2f}, "
              f"View: {total_loss_view / n:.2f}, "
              f"CSCT: {total_loss_csct / n:.2f}, "
              f"OOD: {total_loss_ood / n:.2f},"
              f"Push: {total_loss_push / n:.2f}, "

              )

    return acc, f1, avg_loss


# 马氏距离计算
def prepare_mahalanobis_params(model, train_loader, device):
    model.eval()
    all_features, all_labels = [], []
    with torch.no_grad():
        for xb, yb, _ in train_loader:
            xb = xb.to(device)
            _, _, _, z_list, _ = model(xb, alpha=0)
            fused_features = torch.stack(z_list, dim=0).mean(dim=0)
            all_features.append(fused_features.cpu())
            all_labels.append(yb.cpu())

    features_np = torch.cat(all_features, dim=0).numpy()
    labels_np = torch.cat(all_labels, dim=0).numpy()

    # 计算每个类的均值
    unique_labels = np.unique(labels_np)
    class_means = np.array([features_np[labels_np == label].mean(axis=0) for label in sorted(unique_labels)])

    # 计算共享的（池化）协方差矩阵
    feature_dim = features_np.shape[1]
    covariance = np.zeros((feature_dim, feature_dim))
    for label, mean in zip(sorted(unique_labels), class_means):
        class_features = features_np[labels_np == label]
        diff = class_features - mean
        covariance += diff.T @ diff
    covariance /= features_np.shape[0]

    # 计算逆协方差矩阵（精度矩阵）
    precision_matrix = np.linalg.inv(covariance + np.eye(feature_dim) * 1e-6)

    class_means_tensor = torch.tensor(class_means, dtype=torch.float32).to(device)
    precision_matrix_tensor = torch.tensor(precision_matrix, dtype=torch.float32).to(device)
    return class_means_tensor, precision_matrix_tensor


# 根据马氏距离得到每个样本的OOD分数
def get_ood_score_mahalanobis(z_list, class_means, precision_matrix):
    with torch.no_grad():
        features = torch.stack(z_list, dim=0).mean(dim=0)
        all_distances = []
        for mean in class_means:
            diff = features - mean
            dist = torch.sum((diff @ precision_matrix) * diff, dim=1)
            all_distances.append(dist.unsqueeze(1))
        min_distance, _ = torch.min(torch.cat(all_distances, dim=1), dim=1)
    return min_distance


# 评估OOD检测性能的两个关键指标
def calculate_dpu_style_metrics(ood_scores, labels, ood_label, tpr_threshold=0.98):
    binary_labels = (labels == ood_label).astype(int)
    if len(np.unique(binary_labels)) < 2:
        print("警告: 测试数据中只存在一个类别 (全是ID或全是OOD)，无法计算AUROC。")
        return 0.0, 1.0
    auroc = roc_auc_score(binary_labels, ood_scores)
    fpr_list, tpr_list, _ = roc_curve(binary_labels, ood_scores)
    if len(tpr_list[tpr_list >= tpr_threshold]) == 0: return auroc, 1.0
    return auroc, fpr_list[np.argmax(tpr_list >= tpr_threshold)]


# 计算综合性能指标
def calculate_holistic_metrics(all_ood_scores_np, all_preds_np, all_labels_np, OOD_label):
    # 1. 找到使ID样本TPR为95%的阈值
    id_mask = (all_labels_np != OOD_label)
    id_scores = all_ood_scores_np[id_mask]

    if len(id_scores) == 0:
        # 如果没有ID样本，无法计算阈值和相关指标
        return 0.0, 0.0, np.inf

    # OOD分数越高越可能是OOD，所以我们找分位数
    # 我们希望95%的ID样本分数低于阈值，所以找第95百分位数
    threshold = np.percentile(id_scores, 98)

    # 2. 应用阈值生成最终预测
    # 创建一个特殊的标签来代表预测为OOD
    PRED_AS_OOD = -1
    final_preds = np.where(all_ood_scores_np > threshold, PRED_AS_OOD, all_preds_np)

    # 将真实OOD标签也统一表示，方便比较
    true_labels_with_ood = np.where(all_labels_np == OOD_label, PRED_AS_OOD, all_labels_np)

    # 3. 计算综合准确率 (Overall Accuracy)
    # 这就是您提到的 (TP+TN)/(TP+TN+FP+FN) 的多分类版本
    overall_acc = accuracy_score(true_labels_with_ood, final_preds)

    # 4. 计算 H-Score
    # 4.1 Acc_k: 已知类别的准确率
    # 在所有真实为ID的样本中，有多少被正确分类为其真实ID类别
    id_true_labels = all_labels_np[id_mask]
    id_final_preds = final_preds[id_mask]
    acc_k = accuracy_score(id_true_labels, id_final_preds)

    # 4.2 Acc_u: 未知类别的准确率 (召回率)
    # 在所有真实为OOD的样本中，有多少被正确预测为OOD
    ood_mask = (all_labels_np == OOD_label)
    if np.sum(ood_mask) > 0:
        ood_final_preds = final_preds[ood_mask]
        # 真实标签应全部是 PRED_AS_OOD
        acc_u = np.sum(ood_final_preds == PRED_AS_OOD) / len(ood_final_preds)
    else:
        # 如果没有OOD样本，无法计算Acc_u，H-Score无意义
        acc_u = 0.0

    # 4.3 计算 H-Score
    if acc_k + acc_u == 0:
        h_score = 0.0
    else:
        h_score = 2 * (acc_k * acc_u) / (acc_k + acc_u)

    return overall_acc, h_score, threshold, acc_k, acc_u


def val_epoch(model, loader):
    model.eval()
    all_labels, all_preds = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            final_fused_logits, _, _, _, _ = model(xb, alpha=0)  # alpha=0 在评估时是标准做法
            preds = final_fused_logits.argmax(1)
            all_labels.extend(yb.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # --- 评估ID样本的分类性能 ---
    acc_id = accuracy_score(all_labels, all_preds)
    precision_id = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_id = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # 只返回与ID分类相关的性能指标
    return acc_id, precision_id, f1_id


def test_target_domain(model, loader, OOD_label, mahalanobis_params, save_path=None, class_names=None):
    model.eval()
    all_labels, all_preds, all_ood_scores = [], [], []
    class_means, precision_matrix = mahalanobis_params
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            final_fused_logits, _, _, z_list, _ = model(xb, alpha=0)
            preds = final_fused_logits.argmax(1)
            ood_scores = get_ood_score_mahalanobis(z_list, class_means, precision_matrix)
            all_labels.extend(yb.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_ood_scores.extend(ood_scores.cpu().numpy())

    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    all_ood_scores_np = np.array(all_ood_scores)

    # ------------- 计算训练时OOD被正确识别的数量 ------------------
    # 1. 首先，我们需要一个阈值来决定一个样本是否被判定为OOD
    id_mask_for_thresh = (all_labels_np != OOD_label)
    if not np.any(id_mask_for_thresh):
        print("警告: 没有ID样本，无法计算阈值和OOD识别准确率。")
        ood_recognition_accuracy = 0.0
        threshold = np.inf
    else:
        # 在ID样本的OOD分数上找到95分位数作为阈值
        threshold = np.percentile(all_ood_scores_np[id_mask_for_thresh], 98)

        # 2. 识别出目标域中所有真实的OOD样本
        true_ood_mask = (all_labels_np == OOD_label)

        if not np.any(true_ood_mask):
            print("测试集中没有真实的OOD样本，OOD识别准确率为N/A。")
            ood_recognition_accuracy = "N/A"
        else:
            # 3. 获取这些真实OOD样本的OOD分数
            true_ood_scores = all_ood_scores_np[true_ood_mask]

            # 4. 计算有多少真实OOD样本的分数超过了阈值（即被正确识别为OOD）
            correctly_identified_ood_count = np.sum(true_ood_scores > threshold)

            # 5. 计算比例
            total_ood_count = np.sum(true_ood_mask)
            ood_recognition_accuracy = correctly_identified_ood_count / total_ood_count

    # --- 计算综合指标 ---
    overall_acc, h_score, threshold, acc_k, acc_u = calculate_holistic_metrics(
        all_ood_scores_np, all_preds_np, all_labels_np, OOD_label
    )
    print("\n\n--- Holistic Performance (Threshold-based) ---")

    print(f"Accuracy on Knowns (Acc_k): {acc_k:.3f}")
    print(f"Accuracy on Unknowns (Acc_u): {acc_u:.3f}")
    print(f"H-Score: {h_score:.4f}")
    print(f"Overall Accuracy: {overall_acc * 100:.2f}")

    # --- 计算OOD指标 ---
    auroc, fpr_at_95 = calculate_dpu_style_metrics(all_ood_scores_np, all_labels_np, OOD_label, 0.98)
    print("\n\n--- OOD Detection Performance ---")
    print(f"AUROC: {auroc:.3f}\n FPR@95: {fpr_at_95:.3f}")
    if isinstance(ood_recognition_accuracy, float):
        print(f"OOD Recognition Accuracy (TNR @ 95% TPR): {ood_recognition_accuracy * 100:.2f}%")
    else:
        print(f"OOD Recognition Accuracy: {ood_recognition_accuracy}")

    # --- 计算ID指标 ---
    id_mask = (all_labels_np != OOD_label)
    if np.sum(id_mask) > 0:
        # 注意：这里的acc, f1是基于所有真实ID样本的分类性能，不考虑OOD检测的影响
        id_true_labels, id_predictions = all_labels_np[id_mask], all_preds_np[id_mask]
        acc = accuracy_score(id_true_labels, id_predictions)
        precision = precision_score(id_true_labels, id_predictions, average='macro', zero_division=0)
        f1 = f1_score(id_true_labels, id_predictions, average='macro', zero_division=0)
        print("\n--- ID Classification Performance (在所有真实ID样本上) ---")
        print(f"Acc: {acc * 100:.2f}%, F1: {f1:.2f}")

        # --- 绘制混淆矩阵 ---
        cm = confusion_matrix(id_true_labels, id_predictions)
        unique_labels = sorted(np.unique(id_true_labels).tolist())
        display_names = [class_names[i] for i in unique_labels] if class_names else [str(i) for i in unique_labels]
        if cm.shape[0] > 0:
            plt.figure(figsize=(10, 8))
            plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.title('Confusion Matrix (for all true ID samples)')
            plt.colorbar()
            tick_marks = np.arange(len(display_names))
            plt.xticks(tick_marks, display_names, rotation=45, ha="right")
            plt.yticks(tick_marks, display_names)
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                             color="white" if cm[i, j] > thresh else "black")
            plt.ylabel('True Label');
            plt.xlabel('Predicted Label');
            plt.tight_layout()
            if save_path:
                plt.savefig(save_path, bbox_inches='tight');
                print(f"混淆矩阵图已保存至: {save_path}")
            else:
                plt.show()
    else:
        acc, precision, f1 = 0.0, 0.0, 0.0
        print("\n测试集中没有ID样本，无法计算分类性能或绘制混淆矩阵。")
    return acc, f1, auroc, fpr_at_95, h_score, overall_acc, ood_recognition_accuracy


#  -------------------------------模型调用与参数设置------------------------
# Tsne 特征可视化
def visualize_features(model, src_loader, tgt_loader, ood_label, save_path=None):
    model.eval()
    device = next(model.parameters()).device

    all_features = []
    all_labels = []
    all_domains = []  # 0: 源域, 1: 目标域

    # 1. 定义一个辅助函数来提取特征，避免代码重复
    def extract_features(loader, domain_id):
        with torch.no_grad():
            for batch in loader:
                # 统一处理不同loader的输出格式
                xb, yb = batch[0], batch[1]
                xb = xb.to(device)

                # 提取分类器前的特征
                _, _, _, z_list, _ = model(xb, alpha=0)
                pre_logits_features_list = []
                for i, branch in enumerate(model.branches):
                    zi = z_list[i]
                    pre_logits = branch.classifier.get_pre_logits_features(zi)
                    pre_logits_features_list.append(pre_logits)

                fused_features = torch.stack(pre_logits_features_list, dim=0).mean(dim=0)

                all_features.append(fused_features.cpu().numpy())
                all_labels.append(yb.cpu().numpy())
                all_domains.append(np.full(len(yb), domain_id))

    # 2. 提取源域和目标域的特征
    extract_features(src_loader, 0)
    extract_features(tgt_loader, 1)

    # 3. 数据整合与降维
    features_np = np.concatenate(all_features, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    domains_np = np.concatenate(all_domains, axis=0)

    # 如果样本过多，进行随机采样
    num_samples = features_np.shape[0]
    if num_samples > 5000:
        print(f"样本总数 ({num_samples}) 过多，随机抽取 5000 个进行可视化...")
        indices = np.random.choice(num_samples, 5000, replace=False)
        features_np, labels_np, domains_np = features_np[indices], labels_np[indices], domains_np[indices]

    tsne = TSNE(n_components=2, perplexity=50, max_iter=1000, random_state=42, n_jobs=-1)
    features_2d = tsne.fit_transform(features_np)

    # 4. 绘图
    plt.figure(figsize=(20, 9))

    # --- 图1: 按领域着色 (增加了OOD样本的突出显示) ---
    plt.subplot(1, 2, 1)
    src_mask = (domains_np == 0)
    tgt_id_mask = (domains_np == 1) & (labels_np != ood_label)
    tgt_ood_mask = (domains_np == 1) & (labels_np == ood_label)

    plt.scatter(features_2d[src_mask, 0], features_2d[src_mask, 1],
                c='blue', marker='o', alpha=0.4, label='Source (ID)', s=20)
    plt.scatter(features_2d[tgt_id_mask, 0], features_2d[tgt_id_mask, 1],
                c='red', marker='x', alpha=0.7, label='Target (ID)', s=25)
    plt.scatter(features_2d[tgt_ood_mask, 0], features_2d[tgt_ood_mask, 1],
                c='black', marker='d', alpha=0.9, label='Target (OOD)', s=40, edgecolors='w', linewidths=0.5)

    plt.title('t-SNE Visualization by Domain', fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    # --- 图2: 按类别着色 (单独处理OOD) ---
    plt.subplot(1, 2, 2)
    # 找到所有ID类别
    unique_id_labels = sorted([l for l in np.unique(labels_np) if l != ood_label])
    colors = plt.cm.get_cmap('tab10', len(unique_id_labels))

    # 绘制所有ID样本
    for i, label in enumerate(unique_id_labels):
        # 源域ID
        src_class_mask = (labels_np == label) & (domains_np == 0)
        plt.scatter(features_2d[src_class_mask, 0], features_2d[src_class_mask, 1],
                    color=colors(i), marker='o', alpha=0.4, s=20)
        # 目标域ID
        tgt_class_mask = (labels_np == label) & (domains_np == 1)
        plt.scatter(features_2d[tgt_class_mask, 0], features_2d[tgt_class_mask, 1],
                    color=colors(i), marker='x', alpha=0.7, s=25)

    # 单独绘制目标域的OOD样本
    tgt_ood_mask = (labels_np == ood_label) & (domains_np == 1)
    plt.scatter(features_2d[tgt_ood_mask, 0], features_2d[tgt_ood_mask, 1],
                c='black', marker='d', alpha=0.9, s=40, edgecolors='w', linewidths=0.5)

    plt.title('t-SNE Visualization by Class', fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)

    # 创建自定义图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='gray', label='Source (ID)', linestyle='None', markersize=8, alpha=0.5),
        Line2D([0], [0], marker='x', color='gray', label='Target (ID)', linestyle='None', markersize=8, alpha=0.7),
        Line2D([0], [0], marker='d', color='black', label='Target (OOD)', linestyle='None', markersize=8, alpha=0.9)
    ]
    # 为每个ID类别添加图例项
    for i, label in enumerate(unique_id_labels):
        legend_elements.append(
            Line2D([0], [0], marker='s', color=colors(i), label=f'Class {int(label)}', linestyle='None', markersize=8)
        )

    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0, 0.85, 1])

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"t-SNE 可视化图已保存至: {save_path}")
    else:
        plt.show()


# 设置随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


import time
# ---------- 主训练循环 -----------
# 设置随机种子为一个固定的值
seed = 100
set_seed(seed)
num_epochs = 120
latent_dim = 64
best_acc = 0
best_f1_id = 0.0
best_auroc = 0.0
current_lambda_ood = 0.0  # 初始化OOD合成权重
early_stopping_patience = 50
no_improve_epochs = 0
best_state = None
val_accuracies = []
config = TrainConfig()

# 损失函数
criterion_cls = nn.CrossEntropyLoss(label_smoothing=0.1)  #分类(运用标签平滑)
criterion_domain = nn.CrossEntropyLoss()  #对抗
criterion_rec = nn.MSELoss()  #重构
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = MultiBranchResNet(latent_dim=latent_dim,
                          num_classes=id_num_classes,
                          num_domains=num_domains).to(device)


def get_optimizer(name, model, lr=1e-3, weight_decay=1e-4):
    if name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


# 优化器
optimizer = get_optimizer('adam', model, lr=1e-3)

warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                            total_iters=15)
cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - 5, eta_min=1e-6)  # 学习率呈余弦式逐渐减小
scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[5])



# ===> [计时开始] 记录整个训练过程的开始时间
total_training_start_time = time.time()
# ===> [新增] 用于累加每轮时间的列表
epoch_durations = []

for epoch in range(num_epochs):
    # ===> [计时开始] 记录当前 epoch 的开始时间
    epoch_start_time = time.time()
    # 训练配置
    acc_train, f1_train, loss_train = train_epoch(
        model,
        train_loader,
        optimizer,
        epoch,
        num_epochs,
        config=config,
        current_lambda_ood=current_lambda_ood
    )

    # 验证配置
    val_acc, val_pre, val_f1 = val_epoch(model, val_loader)
    # ===> [计时结束] 计算当前 epoch 的耗时
    epoch_end_time = time.time()
    epoch_duration = epoch_end_time - epoch_start_time
    epoch_durations.append(epoch_duration)

    # 在打印信息中加入时间
    print(
        f"Epoch {epoch + 1}/{num_epochs} | " # <--- 增加了总轮数显示
        f"Time: {epoch_duration:.2f}s | "
        f"Train ACC: {acc_train * 100:.2f}%, F1: {f1_train:.2f} | "
        f"Val ID ACC: {val_acc * 100:.2f}%, ID F1: {val_f1:.2f}"
    )

    # 保存最佳模型
    if val_f1 > best_f1_id:
        best_f1_id = val_f1
        best_state = model.state_dict()  # 保存模型状态
        no_improve_epochs = 0

    else:
        no_improve_epochs += 1

    # 增加OOD权重
    if val_f1 > config.ood_enable_f1_threshold and current_lambda_ood < config.lambda_pseudo_ood_max:
        current_lambda_ood = min(
            current_lambda_ood + config.ood_lambda_increment,
            config.lambda_pseudo_ood_max
        )
        print(f"  -> OOD lambda increased to: {current_lambda_ood:.3f}")

    # 6. 早停检查
    if no_improve_epochs >= early_stopping_patience:
        print(f"Early stopping at epoch {epoch + 1}. Best F1 on validation: {best_f1_id:.4f}")
        break

# ===> [计时结束] 计算并打印总训练耗时和平均每轮耗时
total_training_end_time = time.time()
total_training_duration = total_training_end_time - total_training_start_time
avg_epoch_duration = np.mean(epoch_durations) if epoch_durations else 0

print("\n" + "=" * 50)
print("          Training Phase Summary")
print("=" * 50)
print(f"Total Training Time  : {total_training_duration / 60:.2f} minutes ({total_training_duration:.2f} seconds)")
print(f"Actual Epochs Run    : {len(epoch_durations)}")
print(f"Average Time per Epoch: {avg_epoch_duration:.2f} seconds")



# ------------------ 测试目标域 ------------------
# 保存模型

# ------------------ 测试目标域 (添加了计时功能) ------------------
if best_state is not None:
    print("--- Starting Testing Phase ---")
    torch.save(best_state, "best_model_f1.pth")
    model.load_state_dict(best_state)

    # ===> [计时开始] 记录测试阶段的开始时间
    test_start_time = time.time()

    mahalanobis_params = prepare_mahalanobis_params(model, train_loader, device)
    id_class_names_for_test = [str(i) for i in range(id_num_classes)]

    # 调用测试函数
    (test_acc, test_f1, test_auroc, test_fpr_at_95,
     test_h_score, test_overall_acc, ood_recognition_accuracy) = test_target_domain(
        model,
        test_loader,
        OOD_label=ood_label_new,
        mahalanobis_params=mahalanobis_params,
        save_path="/home/u2024171473/cm/conf_matrix_HIT.png",
        class_names=id_class_names_for_test
    )

    # ===> [计时结束] 计算并打印测试阶段的总耗时
    test_end_time = time.time()
    test_duration = test_end_time - test_start_time

    print("\n" + "=" * 50)
    print("           Testing Phase Summary")
    print("=" * 50)
    print(f"Total Testing Time: {test_duration:.2f} seconds")
    print("=" * 50 + "\n")

    # 可视化 t-SNE
    visualize_features(
        model=model,
        src_loader=train_loader,
        tgt_loader=test_loader,
        ood_label=ood_label_new,
        save_path="/home/u2024171473/cm/Tsne.png"
    )
