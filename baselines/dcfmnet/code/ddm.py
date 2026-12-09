import torch
from torch import nn


class Class_linear(nn.Module):
    def __init__(self, dim=500, conf=None):
        super(Class_linear, self).__init__()

        self.conf = conf
        self.finally_layer = nn.Sequential(
            nn.Linear(dim, 128),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        out = self.finally_layer(x)
        return torch.sigmoid(out)


class ddm(nn.Module):
    """Disease Diagnosis Module (DDM).

    Paper: F_com = omega_m * com_m + omega_p * com_p   (weighted sum, 100-dim)
           F_spe = [spe_m, spe_p]                       (concat, 400-dim)
           F     = [F_com, F_spe]                        (500-dim) -> classifier -> y_hat
    """

    def __init__(self, args):
        super(ddm, self).__init__()
        self.args = args
        # Learnable scalar weights for each modality's common feature
        self.omega = nn.Parameter(torch.ones(2) * 0.5)
        # Classifier: F_com(100) + F_spe(200+200=400) = 500
        self.classifier = Class_linear(dim=500)

    def forward(self, com_m, com_p, spe_m, spe_p):
        w = torch.softmax(self.omega, dim=0)        # (2,)
        f_com = w[0] * com_m + w[1] * com_p        # (B, 100)
        f_spe = torch.cat([spe_m, spe_p], dim=1)   # (B, 400)
        f = torch.cat([f_com, f_spe], dim=1)        # (B, 500)
        return self.classifier(f)                    # (B, 1)
