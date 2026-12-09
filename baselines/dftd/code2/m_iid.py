"""
M_IID: Imputation-Induced Distillation Module
Paper Section III.C

Components:
- U_LIT: lateral inter-modality transition (encoder E + decoder D), translates c_a → c'_b
- Student branch S: mono-modality classification from f_a only
- Teacher branch T: multi-modality classification with lateral connections from S and U_LIT
- Knowledge distillation: feature (L^F_Dis) + soft-label (L^P_Dis)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class U_LIT(nn.Module):
    """Lateral Inter-Modality Transition Unit (Eq. 15).
    Paper: 3 FC + ReLU in encoder, 3 FC + ReLU in decoder.
    Each layer down-/up-samples by factor 2.
    """
    def __init__(self, c_dim=256):
        super().__init__()
        d1, d2, d3 = c_dim // 2, c_dim // 4, c_dim // 8
        self.encoder = nn.Sequential(
            nn.Linear(c_dim, d1), nn.ReLU(True),
            nn.Linear(d1, d2),    nn.ReLU(True),
            nn.Linear(d2, d3),    nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d3, d2),    nn.ReLU(True),
            nn.Linear(d2, d1),    nn.ReLU(True),
            nn.Linear(d1, c_dim),
        )

    def forward(self, c_a):
        return self.decoder(self.encoder(c_a))


class Branch(nn.Module):
    """Student or Teacher branch.
    Paper: 4 FC layers with output dims 512, 256, 64, num_classes.
    Returns logits AND intermediate features (for distillation).
    """
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, 512), nn.ReLU(True)),
            nn.Sequential(nn.Linear(512, 256),       nn.ReLU(True)),
            nn.Sequential(nn.Linear(256, 64),        nn.ReLU(True)),
        ])
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        logits = self.classifier(x)
        return logits, features


class M_IID(nn.Module):
    LAYER_DIMS = [512, 256, 64]

    def __init__(self, c_dim=256, f_dim=512, num_classes=2):
        super().__init__()
        self.c_dim = c_dim
        self.f_dim = f_dim

        self.u_lit = U_LIT(c_dim)

        # Initial fusion: Conv(f_a, f_b, c'_b) → unified vector (Eq. 16)
        self.init_fusion = nn.Sequential(
            nn.Linear(f_dim + f_dim + c_dim, f_dim),
            nn.ReLU(True),
        )

        # Student and Teacher branches
        self.student = Branch(f_dim, num_classes)
        self.teacher = Branch(f_dim, num_classes)

        # Lateral fusion layers (Eq. 17): fuse o^s_i, proj(c'_b), o^t_i → next T input
        self.lateral_fusions = nn.ModuleList()
        self.c_projections = nn.ModuleList()
        for dim in self.LAYER_DIMS:
            self.lateral_fusions.append(nn.Sequential(
                nn.Linear(dim * 3, dim),
                nn.ReLU(True),
            ))
            self.c_projections.append(nn.Linear(c_dim, dim))

    def forward(self, f_a, c_a, f_b=None, c_b=None):
        """
        Args:
            f_a: [B, f_dim] global representation of modality a
            c_a: [B, c_dim] inter-modality relevant of modality a
            f_b: [B, f_dim] or None (missing modality)
            c_b: [B, c_dim] or None (for L_LIT supervision)
        """
        # Impute missing modality's inter-modality relevant representation
        c_b_hat = self.u_lit(c_a)

        # Initial teacher input (Eq. 16)
        f_b_input = f_b if f_b is not None else torch.zeros_like(f_a)
        j_t_0 = self.init_fusion(torch.cat([f_a, f_b_input, c_b_hat], dim=1))

        # Student forward (independent, no lateral connections)
        s_logits, s_features = self.student(f_a)

        # Teacher forward with lateral connections
        t_features = []
        x_t = j_t_0
        for i, t_layer in enumerate(self.teacher.layers):
            x_t = t_layer(x_t)
            t_features.append(x_t)
            # Lateral fusion (Eq. 17)
            c_proj = self.c_projections[i](c_b_hat)
            x_t = self.lateral_fusions[i](
                torch.cat([s_features[i], c_proj, x_t], dim=1)
            )
        t_logits = self.teacher.classifier(x_t)

        # U_LIT loss (Eq. 15): only for modality-complete data
        lit_loss = torch.norm(c_b_hat - c_b, p=2, dim=1).mean() if c_b is not None else torch.tensor(0.0, device=f_a.device)

        return dict(
            s_logits=s_logits,
            t_logits=t_logits,
            s_features=s_features,
            t_features=t_features,
            lit_loss=lit_loss,
            c_b_hat=c_b_hat,
        )
