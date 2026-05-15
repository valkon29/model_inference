import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class FrozenResNetFeatureExtractor(nn.Module):
    def __init__(self, feature_dim: int = 256):
        super(FrozenResNetFeatureExtractor, self).__init__()

        resnet = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(resnet.children())[:-1])

        for m in self.features.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        for param in self.features.parameters():
            param.requires_grad = False

        self.projection = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
        x_normalized = (x - mean) / std

        with torch.no_grad():
            features = self.features(x_normalized)

        features = features.view(features.size(0), -1)
        features = self.projection(features)
        features = torch.clamp(features, -10.0, 10.0)

        return features


class ParameterGenerator(nn.Module):
    def __init__(self, feature_dim: int = 256, n_params: int = 32):
        super(ParameterGenerator, self).__init__()

        self.fc1 = nn.Linear(feature_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, n_params)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight, gain=0.1)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)
        nn.init.constant_(self.fc3.bias, 0.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(features))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return torch.tanh(x) * 0.5


class LUTGenerator(nn.Module):
    def __init__(self, lut_size: int = 33, n_params: int = 32):
        super(LUTGenerator, self).__init__()
        self.lut_size = lut_size

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        batch_size = params.size(0)
        device = params.device

        coords = torch.linspace(0, 1, self.lut_size, device=device)
        r, g, b = torch.meshgrid(coords, coords, coords, indexing='ij')
        base_lut = torch.stack([r, g, b], dim=-1)
        base_lut = base_lut.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)

        brightness = params[:, :3].view(batch_size, 1, 1, 1, 3) * 0.2
        contrast = 1.0 + params[:, 3:6].view(batch_size, 1, 1, 1, 3) * 0.3
        gamma = 1.0 + params[:, 6:9].view(batch_size, 1, 1, 1, 3) * 0.3
        gamma = torch.clamp(gamma, 0.5, 2.0)
        color_balance = params[:, 9:12].view(batch_size, 1, 1, 1, 3) * 0.1
        saturation = 1.0 + params[:, 12:13].view(batch_size, 1, 1, 1, 1) * 0.3

        lut = base_lut.clone()
        lut = lut + color_balance
        lut = lut + brightness
        lut = (lut - 0.5) * contrast + 0.5

        lum = 0.299 * lut[..., 0:1] + 0.587 * lut[..., 1:2] + 0.114 * lut[..., 2:3]
        lut = lum + (lut - lum) * saturation
        lut = torch.pow(torch.clamp(lut, 0, 1), 1.0 / gamma)
        lut = torch.clamp(lut, 0, 1)

        return lut


class LUTApplier(nn.Module):
    def __init__(self, lut_size: int = 33):
        super(LUTApplier, self).__init__()
        self.lut_size = lut_size

    def forward(self, images: torch.Tensor, luts: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = images.shape
        device = images.device

        scaled = images * (self.lut_size - 1)
        r, g, b = scaled[:, 0], scaled[:, 1], scaled[:, 2]

        r0 = torch.floor(r).long().clamp(0, self.lut_size - 1)
        r1 = torch.ceil(r).long().clamp(0, self.lut_size - 1)
        g0 = torch.floor(g).long().clamp(0, self.lut_size - 1)
        g1 = torch.ceil(g).long().clamp(0, self.lut_size - 1)
        b0 = torch.floor(b).long().clamp(0, self.lut_size - 1)
        b1 = torch.ceil(b).long().clamp(0, self.lut_size - 1)

        fr = (r - r0.floor()).unsqueeze(1)
        fg = (g - g0.floor()).unsqueeze(1)
        fb = (b - b0.floor()).unsqueeze(1)

        def gather_lut(r_idx, g_idx, b_idx):
            batch_indices = torch.arange(batch_size, device=device).view(batch_size, 1, 1, 1)
            batch_indices = batch_indices.expand(-1, height, width, 1).contiguous()
            r_idx = r_idx.view(batch_size, height, width, 1)
            g_idx = g_idx.view(batch_size, height, width, 1)
            b_idx = b_idx.view(batch_size, height, width, 1)
            indices = torch.cat([batch_indices, r_idx, g_idx, b_idx], dim=-1)
            lut_values = luts[indices[..., 0], indices[..., 1], indices[..., 2], indices[..., 3]]
            return lut_values.permute(0, 3, 1, 2)

        c000 = gather_lut(r0, g0, b0)
        c001 = gather_lut(r0, g0, b1)
        c010 = gather_lut(r0, g1, b0)
        c011 = gather_lut(r0, g1, b1)
        c100 = gather_lut(r1, g0, b0)
        c101 = gather_lut(r1, g0, b1)
        c110 = gather_lut(r1, g1, b0)
        c111 = gather_lut(r1, g1, b1)

        c00 = c000 * (1 - fr) + c100 * fr
        c01 = c001 * (1 - fr) + c101 * fr
        c10 = c010 * (1 - fr) + c110 * fr
        c11 = c011 * (1 - fr) + c111 * fr
        c0 = c00 * (1 - fg) + c10 * fg
        c1 = c01 * (1 - fg) + c11 * fg

        return c0 * (1 - fb) + c1 * fb


class AdaptiveLUT(nn.Module):
    def __init__(self, lut_size: int = 33, feature_dim: int = 256, n_params: int = 32):
        super(AdaptiveLUT, self).__init__()

        self.feature_extractor = FrozenResNetFeatureExtractor(feature_dim=feature_dim)
        self.parameter_generator = ParameterGenerator(feature_dim=feature_dim, n_params=n_params)
        self.lut_generator = LUTGenerator(lut_size=lut_size, n_params=n_params)
        self.lut_applier = LUTApplier(lut_size=lut_size)
        self.lut_size = lut_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(images)
        params = self.parameter_generator(features)
        luts = self.lut_generator(params)
        enhanced = self.lut_applier(images, luts)
        return enhanced