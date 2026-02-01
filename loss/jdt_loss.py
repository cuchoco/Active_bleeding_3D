import torch
import torch.nn.functional as F
from torch.nn.modules.loss import _Loss

# Modification of https://github.com/zifuwanggg/JDTLosses/blob/master/losses/jdt_loss.py

class JDTLoss(_Loss):
    def __init__(self,
                 alpha=0.3,
                 beta=0.7,
                 gamma=1,
                 norm=1,
                 log_loss=True,
                 smooth=1e-4,
                 ):
        """
        Arguments:
            alpha (float): The coefficient of false positives in the Tversky loss.
            beta (float): The coefficient of false negatives in the Tversky loss.
            gamma (float): When `gamma` > 1, the loss focuses more on
                less accurate predictions that have been misclassified.
            smooth (float): A floating number to avoid `NaN` error.
            norm (int): The norm to compute the cardinality.
            log_loss (bool): Compute the log loss or not.
        Comments:
            Jaccard: `alpha`  = 1.0, `beta`  = 1.0
            Dice:    `alpha`  = 0.5, `beta`  = 0.5
            Tversky: `alpha` >= 0.0, `beta` >= 0.0
        """
        super().__init__()

        # assert alpha >= 0 and beta >= 0 and gamma >= 1
        # assert isinstance(norm, int) and norm > 0

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.norm = norm
        self.log_loss = log_loss
        self.smooth = smooth

    def forward(self, logits, label):
        """
        Arguments:
            logits (torch.Tensor): Its shape should be (B, C, D1, D2, ...).
            label (torch.Tensor):
                If it is soft label, its shape should be (B, C, D1, D2, ...).
        """
        logits = logits.view(-1).contiguous()
        label = label.view(-1).contiguous().float()
    
        # for binary classification
        prob = F.logsigmoid(logits).exp().view(-1).contiguous()
   
        prob_card = torch.norm(prob, p=self.norm) 
        label_card = torch.norm(label, p=self.norm) 
        diff_card = torch.norm(prob - label, p=self.norm) 

        if self.norm > 1:
            prob_card = torch.pow(prob_card, self.norm)
            label_card = torch.pow(label_card, self.norm)
            diff_card = torch.pow(diff_card, self.norm)
            
        tp = (prob_card + label_card - diff_card) / 2
        fp = prob_card - tp
        fn = label_card - tp

        loss = self.forward_loss_mIoUD(tp, fp, fn)

        return loss

    def forward_loss_mIoUD(self, tp, fp, fn):

        tp = torch.sum(tp, dim=0)
        fp = torch.sum(fp, dim=0)
        fn = torch.sum(fn, dim=0)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)

        if self.log_loss:
            loss_mIoUD = -torch.log(tversky)
        else:
            loss_mIoUD = 1.0 - tversky

        if self.gamma > 1:
            loss_mIoUD **= self.gamma

        loss_mIoUD = torch.mean(loss_mIoUD)

        return loss_mIoUD

class JDTLossV2(_Loss):
    def __init__(self,
                 alpha=0.3,
                 beta=0.7,
                 gamma=1,
                 norm=2,
                 log_loss=False,
                 label_smoothing=1e-3
                 ):
        """
        Arguments:
            alpha (float): The coefficient of false positives in the Tversky loss.
            beta (float): The coefficient of false negatives in the Tversky loss.
            gamma (float): When `gamma` > 1, the loss focuses more on
                less accurate predictions that have been misclassified.
            smooth (float): A floating number to avoid `NaN` error.
            norm (int): The norm to compute the cardinality.
            log_loss (bool): Compute the log loss or not.
        Comments:
            Jaccard: `alpha`  = 1.0, `beta`  = 1.0
            Dice:    `alpha`  = 0.5, `beta`  = 0.5
            Tversky: `alpha` >= 0.0, `beta` >= 0.0
        """
        super().__init__()

        # assert alpha >= 0 and beta >= 0 and gamma >= 1
        # assert isinstance(norm, int) and norm > 0

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.norm = norm
        self.log_loss = log_loss
        self.label_smoothing = label_smoothing

    def forward(self, logits, label):
        """
        Arguments:
            logits (torch.Tensor): Its shape should be (B, C, D1, D2, ...).
            label (torch.Tensor):
                If it is soft label, its shape should be (B, C, D1, D2, ...).
        """
        logits = logits.view(-1).contiguous()
        label = label.view(-1).contiguous().float()
    
        # for binary classification
        if self.label_smoothing is None:
            prob = F.logsigmoid(logits).exp().view(-1).contiguous()
        else:
            prob = torch.clamp(F.logsigmoid(logits).exp(), min=self.label_smoothing, max=1 - self.label_smoothing).view(-1).contiguous()
            label = label * (1 - self.label_smoothing) + (1 - label) * self.label_smoothing
                    
        prob_card = torch.norm(prob, p=self.norm) 
        label_card = torch.norm(label, p=self.norm) 
        diff_card = torch.norm(prob - label, p=self.norm) 

        if self.norm > 1:
            prob_card = torch.pow(prob_card, self.norm)
            label_card = torch.pow(label_card, self.norm)
            diff_card = torch.pow(diff_card, self.norm)
            
        tp = (prob_card + label_card - diff_card) / 2
        fp = prob_card - tp
        fn = label_card - tp

        loss = self.forward_loss_mIoUD(tp, fp, fn)

        return loss

    def forward_loss_mIoUD(self, tp, fp, fn):

        tp = torch.sum(tp, dim=0)
        fp = torch.sum(fp, dim=0)
        fn = torch.sum(fn, dim=0)

        tversky = (tp) / (tp + self.alpha * fp + self.beta * fn)

        if self.log_loss:
            loss_mIoUD = -torch.log(tversky)
        else:
            loss_mIoUD = 1.0 - tversky

        if self.gamma > 1:
            loss_mIoUD **= self.gamma

        loss_mIoUD = torch.mean(loss_mIoUD)

        return loss_mIoUD
