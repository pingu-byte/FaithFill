import torch, torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, r=4, alpha=4):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding, bias=False)
        self.B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))

def build_lora_resnet(num_classes=20, r=4, alpha=4, stages=("layer4",)):
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    for p in model.parameters():
        p.requires_grad = False
    for stage in stages:
        for block in getattr(model, stage):
            block.conv2 = LoRAConv2d(block.conv2, r=r, alpha=alpha)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model