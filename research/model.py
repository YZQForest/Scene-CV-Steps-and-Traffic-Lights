"""Single-stage four-class center detector. No Ultralytics, attention or custom CUDA kernels."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

CLASSES = ("stairs_up", "stairs_down", "pedestrian_red", "pedestrian_green")
STRIDE = 4


def conv(a, b, k=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, padding=k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
    )


class StateMixer(nn.Module):
    """Adapted from MLVLab EfficientViM HSM-SSD (MIT, see ../licenses/EfficientViM.txt).
    Fixed spatial shapes at export. Operates on a compact hidden state, no L x L map.
    """

    def __init__(self, width, states):
        super().__init__()
        self.norm = nn.BatchNorm2d(width)
        self.params = nn.Sequential(
            nn.Conv2d(width, 3 * states, 1),
            nn.Conv2d(3 * states, 3 * states, 3, padding=1, groups=3 * states),
        )
        self.mix = nn.Conv2d(width, 2 * width, 1)
        self.project = nn.Conv2d(width, width, 1)
        self.skip = nn.Parameter(torch.ones(1, width, 1, 1))
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), 0.1))
        self.refine = nn.Sequential(conv(width, width, 3, width), conv(width, width))

    def forward(self, x):
        f = self.norm(x)
        # Input-dependent state aggregation over the complete spatial grid.
        B, C, dt = self.params(f).flatten(2).chunk(3, dim=1)
        write = B * dt.softmax(dim=-1)
        state = torch.bmm(f.flatten(2), write.transpose(1, 2))
        val, gate = self.mix(state.unsqueeze(-1)).chunk(2, dim=1)
        state = self.project(val * (F.silu(gate) + self.skip)).squeeze(-1)
        read = torch.bmm(state, C).reshape_as(x)
        out = x + self.scale * read
        return out + self.refine(out)


class Detector(nn.Module):
    def __init__(self, pretrained=False, cnn=False):
        super().__init__()
        base = mobilenet_v3_small(weights=None)
        if pretrained:
            sd = torch.hub.load_state_dict_from_url(
                "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
                check_hash=True,
                weights_only=True,
                map_location="cpu",
            )
            base.load_state_dict(sd)
        layers = list(base.features.children())
        self.backbone = nn.ModuleList(
            nn.Sequential(*layers[i:j]) for i, j in [(0, 2), (2, 4), (4, 9), (9, 12)]
        )
        ch = 64
        self.lateral = nn.ModuleList(conv(c, ch) for c in (16, 24, 48, 96))
        self.s32 = (
            nn.Sequential(conv(ch, ch, 3, ch), conv(ch, ch))
            if cnn
            else StateMixer(ch, 16)
        )
        self.s16 = (
            nn.Sequential(conv(ch, ch, 3, ch), conv(ch, ch))
            if cnn
            else StateMixer(ch, 24)
        )
        self.f8 = nn.Sequential(conv(ch, ch, 3, ch), conv(ch, ch))
        self.f4 = nn.Sequential(conv(ch, ch, 3, ch), conv(ch, ch))
        self.center = nn.Sequential(conv(ch, 48, 3), nn.Conv2d(48, len(CLASSES), 1))
        self.box = nn.Sequential(conv(ch, 48, 3), nn.Conv2d(48, 4, 1))
        nn.init.constant_(self.center[-1].bias, -2.19)
        nn.init.constant_(self.box[-1].bias, 0.0)
        with torch.no_grad():
            self.box[-1].bias[2:].fill_(2.0)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def features(self, rgb):
        f = (rgb - self.mean) / self.std
        features = []
        for block, lat in zip(self.backbone, self.lateral):
            f = block(f)
            features.append(lat(f))
        p4, p8, p16, p32 = features

        def up(t):
            return F.interpolate(t, scale_factor=2.0, mode="nearest")

        f = self.s16(p16 + up(self.s32(p32)))
        f = self.f8(p8 + up(f))
        f = self.f4(p4 + up(f))
        return f

    def forward(self, rgb):
        f = self.features(rgb)
        return self.center(f), self.box(f)
