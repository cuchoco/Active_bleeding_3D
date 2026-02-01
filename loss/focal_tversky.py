import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn.functional as F
from loss.jdt_loss import JDTLoss, JDTLossV2
from loss.tversky import TverskyLoss

def sigmoid_focal_loss(
    input: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha=None) -> torch.Tensor:
    """
    FL(pt) = -alpha * (1 - pt)**gamma * log(pt)

    where p = sigmoid(x), pt = p if label is 1 or 1 - p if label is 0
    """

    loss: torch.Tensor = input - input * target - F.logsigmoid(input)
    invprobs = F.logsigmoid(-input * (target * 2 - 1))  # reduced chance of overflow
    loss = (invprobs * gamma).exp() * loss

    if alpha is not None:
        alpha_factor = target * alpha + (1 - target) * (1 - alpha)
        loss = alpha_factor * loss

    return loss

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, gamma=0.75, smooth=1e-4): # for less false negatives increase alpha
        """
        alpha: weight for false positives
        beta: weight for false negatives
        gamma: focusing parameter to penalize small errors
        smooth: smoothing constant to prevent division by zero
        """
        super(FocalTverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = 1 - alpha
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, preds, targets):
        """
        preds: predicted probabilities, expected shape (batch_size, num_classes, ...)
        targets: ground truth binary masks, expected shape (batch_size, num_classes, ...)
        """
        # Flatten predictions and targets
        preds = torch.sigmoid(preds.view(-1))
        targets = targets.view(-1)

        # True positives, false positives, false negatives
        TP = (preds * targets).sum()
        FP = ((1 - targets) * preds).sum()
        FN = (targets * (1 - preds)).sum()

        # Tversky Index 
        tversky_index = (TP + self.smooth) / (TP + self.alpha * FN + self.beta * FP + self.smooth)
        
        # Focal Tversky Loss
        focal_tversky_loss = (1 - tversky_index) ** self.gamma

        return focal_tversky_loss
    

class FocalTverskyLossWithCEEmpty(nn.Module):
    def __init__(self, alpha=0.7, gamma=0.75, smooth=1e-4):
        super(FocalTverskyLossWithCEEmpty, self).__init__()
        self.alpha = alpha
        self.beta = 1 - alpha
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, preds, targets):

        sample_losses = []

        for i in range(preds.size(0)):
            pred = preds[i]
            target = targets[i]
            ce_loss = sigmoid_focal_loss(pred, target, gamma=2, alpha=0.25).mean()

            if target.sum() == 0:
                sample_losses.append(ce_loss)
            else:
                # Flatten predictions and targets
                pred = torch.sigmoid(pred.view(-1))
                target = target.view(-1)

                # True positives, false positives, false negatives
                TP = (pred * target).sum()
                FP = ((1 - target) * pred).sum()
                FN = (target * (1 - pred)).sum()

                # Tversky Index 
                tversky_index = (TP + self.smooth) / (TP + self.alpha * FN + self.beta * FP + self.smooth)
                
                # Focal Tversky Loss
                tversky_loss = (1 - tversky_index) ** self.gamma
                sample_losses.append(ce_loss + tversky_loss)

        return torch.mean(torch.stack(sample_losses))
    
# class TverskyLossWithCEBatch(nn.Module):
#     def __init__(self, alpha=0.3, gamma=1, smooth=1e-4): # for less false negatives increase alpha
#         """
#         alpha: weight for false positives
#         beta: weight for false negatives
#         gamma: focusing parameter to penalize small errors
#         smooth: smoothing constant to prevent division by zero
#         """
#         super(TverskyLossWithCEBatch, self).__init__()
#         self.dice = JDTLoss(alpha=alpha, beta=1-alpha, gamma=gamma, smooth=smooth, log_loss=True)


#     def forward(self, preds, targets):
#         # Compute CE loss
#         targets = targets.float()
#         ce_loss = F.binary_cross_entropy_with_logits(preds, targets, reduction='mean')
#         log_dice = self.dice(preds, targets)
        
#         return ce_loss + log_dice
    
class FocalTverskyLossWithCEEmpty2(nn.Module):
    def __init__(self, alpha=0.7, gamma=0.75, smooth=1e-4):
        super(FocalTverskyLossWithCEEmpty2, self).__init__()
        self.alpha = alpha
        self.beta = 1 - alpha
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, preds, targets):

        sample_losses = []

        for i in range(preds.size(0)):
            pred = preds[i]
            target = targets[i]
            
            if target.sum() == 0:
                pass
            else:
                # Flatten predictions and targets
                pred = torch.sigmoid(pred.view(-1))
                target = target.view(-1)

                # True positives, false positives, false negatives
                TP = (pred * target).sum()
                FP = ((1 - target) * pred).sum()
                FN = (target * (1 - pred)).sum()

                # Tversky Index 
                tversky_index = (TP + self.smooth) / (TP + self.alpha * FN + self.beta * FP + self.smooth)
                
                # Focal Tversky Loss
                tversky_loss = (1 - tversky_index) ** self.gamma
                ce_loss = sigmoid_focal_loss(preds, targets, gamma=2, alpha=0.25).mean()
                sample_losses.append(ce_loss + tversky_loss)

        return torch.mean(torch.stack(sample_losses))
    
class FocalTverskyLossCELS(nn.Module):
    def __init__(self, alpha=0.3, gamma=1, label_smoothing=1e-2): # for less false negatives increase alpha
        super(FocalTverskyLossCELS, self).__init__()
        self.loss_fn = JDTLoss(alpha=alpha, beta=1-alpha, gamma=gamma)
        self.label_smoothing = label_smoothing

    def forward(self, preds, targets):
        # Compute CE loss
        targets_smooth = targets * (1 - self.label_smoothing) + self.label_smoothing * (1 - targets)
        ce_loss = sigmoid_focal_loss(preds, targets_smooth, gamma=2, alpha=0.25).mean()

        # Flatten predictions and targets
        focal_tversky_loss = self.loss_fn(preds, targets)

        return ce_loss + focal_tversky_loss

class FocalTverskyLossLS(nn.Module):    
    def __init__(self, alpha=0.3, gamma=1, label_smoothing=1e-2): 
        super(FocalTverskyLossLS, self).__init__()
        self.label_smoothing = label_smoothing
        self.loss_fn = JDTLoss(alpha=alpha, beta=1-alpha, gamma=gamma)

    def forward(self, preds, targets):

        return self.loss_fn(preds, targets)

class FocalTverskyLossCELSV2(nn.Module):
    def __init__(self, alpha=0.3, gamma=1, label_smoothing=1e-3): # for less false negatives increase alpha
        super(FocalTverskyLossCELSV2, self).__init__()
        self.loss_fn = JDTLossV2(alpha=alpha, beta=1-alpha, gamma=gamma, label_smoothing=label_smoothing)
        self.label_smoothing = label_smoothing

    def forward(self, preds, targets):
        # Compute CE loss
        targets_smooth = targets * (1 - self.label_smoothing) + self.label_smoothing * (1 - targets)
        ce_loss = sigmoid_focal_loss(preds, targets_smooth, gamma=2, alpha=0.25).mean()

        # Flatten predictions and targets
        focal_tversky_loss = self.loss_fn(preds, targets)

        return ce_loss + focal_tversky_loss

class TverskyLossBatch(nn.Module):
    def __init__(self, alpha=0.3, gamma=1, smooth=1e-4): # for less false negatives increase alpha
        """
        alpha: weight for false positives
        beta: weight for false negatives
        gamma: focusing parameter to penalize small errors
        smooth: smoothing constant to prevent division by zero
        """
        super(TverskyLossBatch, self).__init__()
        self.dice = JDTLoss(alpha=alpha, beta=1-alpha, gamma=gamma, smooth=smooth, log_loss=True)

    def forward(self, preds, targets):
        # Compute CE loss
        targets = targets.float()    
        return self.dice(preds, targets)
    

tversky_loss_positive = TverskyLoss(include_background=True, sigmoid=True, 
                                    alpha=0.2, beta=0.8, smooth_dr=1e-4, smooth_nr=1e-4, 
                                    batch=False)

class TverskyLossWithCEBatch(nn.Module):
    def __init__(self, alpha=0.3, gamma=1, smooth=1e-4, loss_smooth_alpha=None): # for less false negatives increase alpha
        """
        alpha: weight for false positives
        beta: weight for false negatives
        gamma: focusing parameter to penalize small errors
        smooth: smoothing constant to prevent division by zero
        """
        super(TverskyLossWithCEBatch, self).__init__()
        
        self.dice = TverskyLoss(
                        include_background=True,
                        sigmoid=True,
                        alpha=alpha, 
                        beta=1-alpha, 
                        smooth_dr=smooth, 
                        smooth_nr=smooth,
                        batch=True,
                        loss_smooth_alpha=loss_smooth_alpha
                        )

    def forward(self, preds, targets):
        # Compute CE loss
        targets = targets.float()
        ce_loss = F.binary_cross_entropy_with_logits(preds, targets, reduction='mean')
        log_dice = self.dice(preds, targets)
        
        return ce_loss + log_dice