import os, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import gather_object
from accelerate.utils import DistributedDataParallelKwargs
from accelerate import InitProcessGroupKwargs, DataLoaderConfiguration
from datetime import timedelta

from loss.dice import DeepSupervisionWrapper, dice_bce, dice_focal
from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss

from data.data import get_data_loaders
from model.nnunet import get_nnunet_model
from model.resunet import get_resunet_model
from utils.misc import *

def get_args_parser():
    parser = argparse.ArgumentParser('Active-bleeding 3D training', add_help=False)

    # Training parameters
    parser.add_argument('--epochs',  default=1200, type=int)
    parser.add_argument('--n_iter_per_epoch',  default=250, type=int)
    parser.add_argument('--n_iter_valid',  default=50, type=int)
    parser.add_argument('--val_interval',  default=1, type=int)
    parser.add_argument('--loss',  default='dice_bce', type=str)
    parser.add_argument('--tversky_alpha',  default=0.5, type=float)
    parser.add_argument('--tversky_gamma',  default=1, type=float)
    parser.add_argument('--mixed_precision',  default='fp16', type=str)
    parser.add_argument('--label_smoothing',  default=1e-3, type=float)

    # Dataset parameters  
    parser.add_argument('--channels',  default=3, type=int)
    parser.add_argument('--batch_size',  default=2, type=int)
    parser.add_argument('--num_workers',  default=6, type=int)
    parser.add_argument('--seed',  default=42, type=int)
    parser.add_argument('--fold',  default=0, type=int)
    parser.add_argument('--positive_ratio',  default=0.5, type=float)
    parser.add_argument('--patch_size',  default=[32,64,64], type=int, nargs=3)

    # Model parameters 
    parser.add_argument('--model', default='mednext', type=str)
    parser.add_argument('--deep_supervision', default=True, type=str2bool)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--aspp', default=True, type=str2bool)

    # Continue Training (Resume)
    parser.add_argument('--pretrained',       default=None,  help='pretrained checkpoint')

    # Save setting
    parser.add_argument('--checkpoint_dir', default='', help='path where to save checkpoint or output')
    parser.add_argument('--experiment_name', default='default', help='name of the experience')
    
    return parser


def main(args):
    seed_everything()
    
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    
    ipg_handler = InitProcessGroupKwargs(
        timeout=timedelta(seconds=5400)
    )

    data_config = DataLoaderConfiguration(
        split_batches=False,
    )

    accelerator = Accelerator(
        mixed_precision = args.mixed_precision,
        log_with='wandb',
        kwargs_handlers=[kwargs, ipg_handler],
        dataloader_config=data_config
    )

    accelerator.init_trackers("Active-Patch-V3")
    world_size = accelerator.num_processes

    ### data loader ###
    train_dl, valid_dl = get_data_loaders(fold=args.fold, 
                                          batch_size=args.batch_size, 
                                          num_workers=args.num_workers, 
                                          deep_supervision=args.deep_supervision,
                                          positive_ratio=args.positive_ratio,
                                          patch_size=args.patch_size
                                          )

    train_dl, valid_dl = cycle(train_dl), cycle(valid_dl)

    ### model and config ###
    EPOCHS = args.epochs
    N_VAL_EPOCH = args.val_interval

    if args.model == 'nnunet':
        model = get_nnunet_model(3, True, 1, False, False, aspp=args.aspp)
    elif args.model == 'resunet':
        model = get_resunet_model(3, True, 1, False, False, aspp=args.aspp)
    

    accelerator.print('parameters:', count_params(model))

    ### load pretrained model ###
    if args.pretrained is not None:
        ckpt_path = args.pretrained
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
            print('Loaded pretrained model')
        else:
            print('No pretrained model')

    weights = np.array([(1/2)**i for i in range(4)])
    weights = weights / weights.sum()

    if args.loss == 'dice_focal':
        seg_loss = dice_focal
    elif args.loss == 'dice_bce':
        seg_loss = dice_bce
    elif args.loss == "nnunet":
        seg_loss = DC_and_BCE_loss(bce_kwargs={}, soft_dice_kwargs={'batch_dice': True, 'do_bg': True, 'smooth': 1e-5, 'ddp':False})

    if args.deep_supervision:
        loss_fn = DeepSupervisionWrapper(seg_loss, weight_factors=weights)
    else:
        loss_fn = seg_loss

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 
                                                  start_factor=1, 
                                                  end_factor=0.01, 
                                                  total_iters=args.n_iter_per_epoch * EPOCHS * world_size)

    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    global_valid_sensitivity = 0
    global_valid_sensitivity_ema = 0

    for epoch in range(1, EPOCHS+1):
        accelerator.print("Epoch:", epoch)        
        model.train()
        epoch_train_loss = []

        progress_bar = tqdm(
                        range(args.n_iter_per_epoch), 
                        desc=f'Epoch {epoch}/{EPOCHS}', 
                        dynamic_ncols=True,
                        disable=not accelerator.is_local_main_process
                            )

        for n_iter in progress_bar:
            
            data = next(train_dl)
            optimizer.zero_grad()
                
            image = data['data'].to(accelerator.device)
            mask = data['target']

            if args.deep_supervision:
                mask = [m.to(accelerator.device).float() for m in mask]
            else:
                mask = mask.to(accelerator.device).float()
            
            with accelerator.autocast():
                output = model(image)

                loss = loss_fn(
                    output['seg_logits'], mask,
                )

                accelerator.backward(loss)
                
            optimizer.step()
            scheduler.step()
            accelerator.wait_for_everyone()

            epoch_train_loss.append(loss.item())
            progress_bar.set_postfix({'loss': loss.item()})

            # log every 20 iterations
            if n_iter % 20 == 0:
                accelerator.log({'seg_loss': loss.item()}, step=n_iter + (epoch-1)*args.n_iter_per_epoch)
                accelerator.log({"lr": scheduler.get_last_lr()[-1]}, step=n_iter + (epoch-1)*args.n_iter_per_epoch)

        # gather loss from all processes
        epoch_train_loss = gather_object(epoch_train_loss)
        accelerator.print(f'Epoch {epoch} train loss: {np.mean(epoch_train_loss)}')
        accelerator.log({"epoch_train_loss": np.mean(epoch_train_loss)}, step=epoch*args.n_iter_per_epoch)
        
        if epoch % N_VAL_EPOCH == 0:   
            model.eval()
            epoch_valid_loss = []
            epoch_valid_tp = []
            epoch_valid_fp = []
            epoch_valid_fn = []

            progress_bar = tqdm(
                            range(args.n_iter_valid), 
                            desc=f'Validation {epoch}/{EPOCHS}', 
                            dynamic_ncols=True,
                            disable=not accelerator.is_local_main_process
                                )   
            
            with torch.no_grad():
                for n_iter in progress_bar:
                    data = next(valid_dl)
                    image = data['data'].to(accelerator.device)
                    mask = data['target']
                    
                    if args.deep_supervision:
                        mask = [m.to(accelerator.device).float() for m in mask]
                    else:
                        mask = mask.to(accelerator.device).float()

                    output = model(image)

                    loss = loss_fn(
                        output['seg_logits'], mask,
                    )
                    
                    epoch_valid_loss.append(loss.item())
                    
                    # dice
                    prediction = output['seg_logits']

                    if args.deep_supervision:
                        prediction = prediction[0]
                        mask = mask[0]
                    
                    prediction = torch.sigmoid(prediction)
                    prediction = (prediction > 0.5).float()

                    # calculate dice and sensitivity
                    for i in range(prediction.shape[0]):
                        temp_pred = prediction[i].detach().cpu().numpy().squeeze()
                        temp_mask = mask[i].detach().cpu().numpy().squeeze()

                        if temp_pred.sum() == 0:
                            epoch_valid_fp.append(temp_mask.sum())
                        else:
                            epoch_valid_tp.append((temp_pred * temp_mask).sum())
                            epoch_valid_fp.append(((1 - temp_mask) * temp_pred).sum())
                            epoch_valid_fn.append((temp_mask * (1 - temp_pred)).sum())

                
            # gather loss from all processes
            epoch_valid_loss = gather_object(epoch_valid_loss)
            epoch_valid_tp = gather_object(epoch_valid_tp)
            epoch_valid_fp = gather_object(epoch_valid_fp)
            epoch_valid_fn = gather_object(epoch_valid_fn)

            # calculate sensitivity
            epoch_valid_tp = np.sum(epoch_valid_tp)
            epoch_valid_fp = np.sum(epoch_valid_fp)
            epoch_valid_fn = np.sum(epoch_valid_fn)

            epoch_valid_sensitivity = epoch_valid_tp / (epoch_valid_tp + epoch_valid_fn + 1e-6)
            epoch_valid_dice = 2 * epoch_valid_tp / (2 * epoch_valid_tp + epoch_valid_fp + epoch_valid_fn + 1e-6)

            accelerator.print(f'Epoch {epoch} valid loss: {np.mean(epoch_valid_loss):.4f}')
            accelerator.print(f'Epoch {epoch} valid sensitivity: {np.mean(epoch_valid_sensitivity):.4f}')
            accelerator.print(f'Epoch {epoch} valid dice: {np.mean(epoch_valid_dice):.4f}')

            # logging
            accelerator.log({
                "epoch_valid_loss": np.mean(epoch_valid_loss), 
                "epoch_valid_sensitivity": np.mean(epoch_valid_sensitivity),
                "epoch_valid_dice": np.mean(epoch_valid_dice),
            }, step=epoch*args.n_iter_per_epoch)

            # global_valid_dice_ema = np.mean(epoch_valid_dice) * 0.1 + global_valid_dice_ema * 0.9
            global_valid_sensitivity_ema = np.mean(epoch_valid_sensitivity) * 0.1 + global_valid_sensitivity_ema * 0.9
            global_valid_dice = np.mean(epoch_valid_dice)

            if global_valid_sensitivity_ema > global_valid_sensitivity:
                global_valid_sensitivity = global_valid_sensitivity_ema
                unwrapped_model = accelerator.unwrap_model(model)
                accelerator.save(unwrapped_model.state_dict(), os.path.join(args.checkpoint_dir, f'best_model_sen{global_valid_sensitivity:.3f}_dice{global_valid_dice:.3f}.pth'))
                accelerator.print(f'Best model saved with\nDSC: {global_valid_dice:.3f}\nSensitivity EMA: {global_valid_sensitivity:.3f}\nEpoch {epoch}')

    # end training & save model
    unwrapped_model = accelerator.unwrap_model(model)
    accelerator.save(unwrapped_model.state_dict(), os.path.join(args.checkpoint_dir, f'final_model.pth'))
    accelerator.end_training()
    
if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, f'fold{args.fold}')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # save args
    with open(os.path.join(args.checkpoint_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)

    main(args)
