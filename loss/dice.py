from monai.losses import DiceCELoss, DiceFocalLoss
import torch
import torch.nn.functional as F
import math
import torch.nn as nn
from loss.jdt_loss import JDTLoss

class DeepSupervisionWrapper(nn.Module):
    def __init__(self, loss, weight_factors=None):
        """
        Wraps a loss function so that it can be applied to multiple outputs. Forward accepts an arbitrary number of
        inputs. Each input is expected to be a tuple/list. Each tuple/list must have the same length. The loss is then
        applied to each entry like this:
        l = w0 * loss(input0[0], input1[0], ...) +  w1 * loss(input0[1], input1[1], ...) + ...
        If weights are None, all w will be 1.
        """
        super(DeepSupervisionWrapper, self).__init__()
        self.weight_factors = weight_factors
        self.loss = loss

    def forward(self, *args):
        if self.weight_factors is None:
            weights = (1, ) * len(args[0])
        else:
            weights = self.weight_factors

        return sum([weights[i] * self.loss(*inputs) for i, inputs in enumerate(zip(*args)) if weights[i] != 0.0])


class DiceCELS(DiceCELoss):
    def __init__(self, smooth=1e-2, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.smooth = smooth

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # smooth label 
        target_smooth = target.float().clone()
        target_smooth = target_smooth * (1 - self.smooth) + self.smooth * (1 - target_smooth)

        # calculate loss
        dice_loss = self.dice(input, target_smooth)
        ce_loss = self.bce(input, target_smooth)
        total_loss: torch.Tensor = self.lambda_dice * dice_loss + self.lambda_ce * ce_loss

        return total_loss
    
class DiceCELSV2(nn.Module):
    def __init__(self, smooth=1e-2): # for less false negatives increase alpha
        super(DiceCELSV2, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):

        # Flatten predictions and targets
        preds = preds.view(-1).contiguous().float()
        targets = targets.view(-1).contiguous().float()

        # smooth label
        targets = targets * (1 - self.smooth) + self.smooth * (1 - targets)

        # Cross Entropy Loss
        ce_loss = F.binary_cross_entropy_with_logits(preds, targets)

        # Dice Loss
        preds = torch.sigmoid(preds).clamp(self.smooth, 1 - self.smooth)
        
        intersection = (preds * targets).sum()
        preds = preds.pow(2).sum()
        targets = targets.pow(2).sum()

        dice_loss = 1 - ((2 * intersection) / (preds + targets))
        return ce_loss + dice_loss

class DiceCELSJDT(nn.Module):
    def __init__(self, smooth=1e-2): # for less false negatives increase alpha
        super(DiceCELSJDT, self).__init__()
        self.smooth = smooth
        self.loss_fn = JDTLoss(alpha=0.5, beta=0.5, gamma=1.0)

    def forward(self, preds, targets):

        dice_loss = self.loss_fn(preds, targets)

        # Flatten predictions and targets
        preds = preds.view(-1).contiguous().float()
        targets = targets.view(-1).contiguous().float()

        # smooth label
        targets = targets * (1 - self.smooth) + self.smooth * (1 - targets)

        # Cross Entropy Loss
        ce_loss = F.binary_cross_entropy_with_logits(preds, targets)

        return ce_loss + dice_loss


dice_bce = DiceCELoss(
    include_background=True,
    to_onehot_y=False,
    sigmoid=True,
    reduction='mean',
    batch=True
)

dice_focal = DiceFocalLoss(
    include_background=True,
    to_onehot_y=False,
    sigmoid=True,
    reduction='mean',
    batch=True
)

dice_bce_ls = DiceCELS(
    include_background=True,
    to_onehot_y=False,
    sigmoid=True,
    reduction='mean',
    batch=True,
    smooth_nr=0,
    smooth_dr=0,  
    squared_pred=False,
)

dice_bce_ls_v2 = DiceCELSV2(smooth=1e-2)

dice_bce_ls_jdt = DiceCELSJDT(smooth=1e-2)