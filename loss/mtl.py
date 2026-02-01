import torch
import torch.nn as nn
import torch.nn.functional as F
from loss.dice import DeepSupervisionWrapper
from monai.losses import DiceFocalLoss
from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss
from typing import Union, List
import numpy as np

dice_ce = DC_and_BCE_loss(bce_kwargs={}, soft_dice_kwargs={'batch_dice': True, 'do_bg': True, 'smooth': 1e-5, 'ddp':False})

class MultiTaskLoss(nn.Module):
    def __init__(self,
                seg_weight: float = 1.0,
                cls_weight: float = 1.0,
                deep_supervision: bool = True,
                consistency: bool = False
                ) -> None:
        super().__init__()
        self.seg_loss = dice_ce
        self.deep_supervision = deep_supervision
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight
        self.consistency = consistency

        if deep_supervision:
            weights = np.array([(1/2)**i for i in range(4)])
            weights = weights / weights.sum()
            self.seg_loss = DeepSupervisionWrapper(self.seg_loss, weight_factors=weights)

        self.cls_loss = nn.CrossEntropyLoss()
        
    def forward(self, 
                cls_output: torch.Tensor, 
                cls_target: torch.Tensor, 
                seg_output: Union[torch.Tensor, List[torch.Tensor]],
                seg_target: Union[torch.Tensor, List[torch.Tensor]]
                ):
        
        loss_dict = {
            "seg_loss": None,
            "cls_loss": None,
            "consistency_loss": None
           }
        
        # label smoothing for cls
        epsilon = 0.1
        cls_target_smooth = cls_target * (1 - epsilon) + (1 - cls_target) * epsilon

        loss = self.cls_weight * F.binary_cross_entropy_with_logits(cls_output, cls_target_smooth)
        loss_dict["cls_loss"] = loss.item()

        if self.consistency:
            if self.deep_supervision:
                seg_out_temp = seg_output[0]
            else:
                seg_out_temp = seg_output

            seg_out_temp = torch.max(seg_out_temp.view(seg_out_temp.size(0), -1), dim=1)[0]
            consistency_loss = F.l1_loss(seg_out_temp, cls_output.view(-1)) * 0.1

            loss_dict["consistency_loss"] = consistency_loss.item()
            loss += consistency_loss

        seg_loss = self.seg_loss(seg_output, seg_target)
        loss_dict["seg_loss"] = seg_loss.item()
        loss += self.seg_weight * seg_loss

        return loss, loss_dict

class MultiTaskLossBatch(nn.Module):
    def __init__(self,
                reconstruction: bool = False,
                seg_weight: float = 1.0,
                cls_weight: float = 1.0,
                deep_supervision: bool = False,
                consistency: bool = False
                ) -> None:
        super().__init__()
        self.reconstruction = reconstruction
        self.deep_supervision = deep_supervision
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight
        self.consistency = consistency
        self.seg_loss = dice_ce

        if deep_supervision:
            weights = np.array([(1/2)**i for i in range(4)])
            weights = weights / weights.sum()
            self.seg_loss = DeepSupervisionWrapper(self.seg_loss, weight_factors=weights)

        if reconstruction:
            self.recon_loss = nn.MSELoss()
        
    def forward(self, 
                cls_output: torch.Tensor, 
                cls_target: torch.Tensor, 
                seg_output: Union[torch.Tensor, List[torch.Tensor]],
                seg_target: Union[torch.Tensor, List[torch.Tensor]]
                ):
        
        loss_dict = {
            "seg_loss": None,
            "cls_loss": None,
            "consistency_loss": None
           }
        
        # device = cls_output.device
        # loss = self.cls_weight * F.binary_cross_entropy_with_logits(cls_output, cls_target, pos_weight=torch.tensor([2.0]).to(device))
        loss = self.cls_weight * F.binary_cross_entropy_with_logits(cls_output, cls_target)
        loss_dict["cls_loss"] = loss.item()

        if self.consistency:
            if self.deep_supervision:
                seg_out_temp = seg_output[0]
            else:
                seg_out_temp = seg_output

            seg_out_temp = torch.max(seg_out_temp.view(seg_out_temp.size(0), -1), dim=1)[0]
            consistency_loss = F.l1_loss(seg_out_temp, cls_output.view(-1)) * 0.1
            loss_dict["consistency_loss"] = consistency_loss.item()
            loss += consistency_loss

        seg_loss = self.seg_loss(seg_output, seg_target)
        loss_dict["seg_loss"] = seg_loss.item()
        loss += self.seg_weight * seg_loss

        return loss, loss_dict