from functools import lru_cache
import numpy as np
import torch
from torch.utils.data import DataLoader

from typing import Union, Tuple, List
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from scipy.ndimage import gaussian_filter
from tqdm.auto import tqdm
import itertools

def calculate_segmentation_metrics(predictions, masks):
    tp, fp, fn = [], [], []
    for pred, mask in zip(predictions, masks):
        temp_pred = pred.detach().cpu().numpy().squeeze()
        temp_mask = mask.detach().cpu().numpy().squeeze()

        if temp_pred.sum() == 0:
            fp.append(temp_mask.sum())
        else:
            tp.append((temp_pred * temp_mask).sum())
            fp.append(((1 - temp_mask) * temp_pred).sum())
            fn.append((temp_mask * (1 - temp_pred)).sum())
    return np.sum(tp), np.sum(fp), np.sum(fn)


def calculate_classification_metrics(cls_outputs, cls_targets):
    tp_cls = ((cls_outputs == 1) & (cls_targets == 1)).sum().item()
    tn_cls = ((cls_outputs == 0) & (cls_targets == 0)).sum().item()
    fp_cls = ((cls_outputs == 1) & (cls_targets == 0)).sum().item()
    fn_cls = ((cls_outputs == 0) & (cls_targets == 1)).sum().item()
    return tp_cls, tn_cls, fp_cls, fn_cls

def empty_cache(device: torch.device):
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        from torch import mps
        mps.empty_cache()
    else:
        pass

@lru_cache(maxsize=2)
def compute_gaussian(tile_size: Union[Tuple[int, ...], List[int]], sigma_scale: float = 1. / 8,
                     value_scaling_factor: float = 1, dtype=torch.float16, device=torch.device('cuda', 0)) \
        -> torch.Tensor:
    tmp = np.zeros(tile_size)
    center_coords = [i // 2 for i in tile_size]
    sigmas = [i * sigma_scale for i in tile_size]
    tmp[tuple(center_coords)] = 1
    gaussian_importance_map = gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)

    gaussian_importance_map = torch.from_numpy(gaussian_importance_map)

    gaussian_importance_map = gaussian_importance_map / torch.max(gaussian_importance_map) * value_scaling_factor
    gaussian_importance_map = gaussian_importance_map.type(dtype).to(device)

    # gaussian_importance_map cannot be 0, otherwise we may end up with nans!
    gaussian_importance_map[gaussian_importance_map == 0] = torch.min(
        gaussian_importance_map[gaussian_importance_map != 0])

    return gaussian_importance_map


def compute_steps_for_sliding_window(image_size: Tuple[int, ...], tile_size: Tuple[int, ...], tile_step_size: float) -> \
        List[List[int]]:
    assert [i >= j for i, j in zip(image_size, tile_size)], "image size must be as large or larger than patch_size"
    assert 0 < tile_step_size <= 1, 'step_size must be larger than 0 and smaller or equal to 1'

    # our step width is patch_size*step_size at most, but can be narrower. For example if we have image size of
    # 110, patch size of 64 and step_size of 0.5, then we want to make 3 steps starting at coordinate 0, 23, 46
    target_step_sizes_in_voxels = [i * tile_step_size for i in tile_size]

    num_steps = [int(np.ceil((i - k) / j)) + 1 for i, j, k in zip(image_size, target_step_sizes_in_voxels, tile_size)]

    steps = []
    for dim in range(len(tile_size)):
        # the highest step value for this dimension is
        max_step_value = image_size[dim] - tile_size[dim]
        if num_steps[dim] > 1:
            actual_step_size = max_step_value / (num_steps[dim] - 1)
        else:
            actual_step_size = 99999999999  # does not matter because there is only one step at 0

        steps_here = [int(np.round(actual_step_size * i)) for i in range(num_steps[dim])]

        steps.append(steps_here)

    return steps


def _internal_get_sliding_window_slicers(image_size: Tuple[int, ...], patch_size: Tuple[int, ...], tile_step_size: float=0.25):
    slicers = []
    if len(patch_size) < len(image_size):
        steps = compute_steps_for_sliding_window(image_size[1:], patch_size, tile_step_size)
        for d in range(image_size[0]):
            for sx in steps[0]:
                for sy in steps[1]:
                    slicers.append(
                        tuple([slice(None), d, *[slice(si, si + ti) for si, ti in
                                                    zip((sx, sy), patch_size)]]))
    else:
        steps = compute_steps_for_sliding_window(image_size, patch_size, tile_step_size)
        for sx in steps[0]:
            for sy in steps[1]:
                for sz in steps[2]:
                    slicers.append(
                        tuple([slice(None), *[slice(si, si + ti) for si, ti in
                                                zip((sx, sy, sz), patch_size)]]))
    return slicers


def _internal_maybe_mirror_and_predict(x: torch.Tensor, model, mirror_axes = [0, 1, 2]) -> torch.Tensor:
    mirror_axes = mirror_axes
    prediction = model(x)

    if mirror_axes is not None:
        # check for invalid numbers in mirror_axes
        # x should be 5d for 3d images and 4d for 2d. so the max value of mirror_axes cannot exceed len(x.shape) - 3
        assert max(mirror_axes) <= x.ndim - 3, 'mirror_axes does not match the dimension of the input!'

        axes_combinations = [
            c for i in range(len(mirror_axes)) for c in itertools.combinations([m + 2 for m in mirror_axes], i + 1)
        ]
        axes_combinations = axes_combinations[:3]
        
        for axes in axes_combinations:
            prediction += torch.flip(model(torch.flip(x, (*axes,))), (*axes,))
        prediction /= (len(axes_combinations) + 1)
    return prediction

def _internal_predict_sliding_window_return_logits(model,
                                                   data: torch.Tensor,
                                                   slicers,
                                                   patch_size,
                                                   do_on_device: bool = True,
                                                   device: torch.device = torch.device('cpu'),
                                                   use_gaussian: bool = True,
                                                   batch_size: int = 4,
                                                   mirror_axes: List[int] = [0, 1, 2]
                                                   ):
    
    predicted_logits = n_predictions = prediction = gaussian = workon = None
    results_device = device if do_on_device else torch.device('cpu')

    try:
        empty_cache(device)

        # move data to device
        data = data.to(results_device)
        predicted_logits = torch.zeros((1, *data.shape[1:]),
                                        dtype=torch.half,
                                        device=results_device)
        n_predictions = torch.zeros(data.shape[1:], dtype=torch.half, device=results_device)
        if use_gaussian:
            gaussian = compute_gaussian(tuple(patch_size), sigma_scale=1. / 8,
                                        value_scaling_factor=10,
                                        device=results_device)

        # for sl in tqdm(slicers,):
        #     workon = data[sl][None]
        #     workon = workon.to(device, non_blocking=False)

        #     prediction = _internal_maybe_mirror_and_predict(workon, model)[0].to(results_device)
            
        #     predicted_logits[sl] += (prediction * gaussian if use_gaussian else prediction)
        #     n_predictions[sl[1:]] += (gaussian if use_gaussian else 1)

        # 슬라이서들을 배치로 묶기
        batch_slices = []
        for sl in tqdm(slicers,):
            batch_slices.append(sl)
            if len(batch_slices) == batch_size or sl is slicers[-1]:
                # 배치 처리
                workon_batch = torch.stack([data[sl] for sl in batch_slices]).to(device, non_blocking=False)
                prediction_batch = _internal_maybe_mirror_and_predict(workon_batch, model, mirror_axes).to(results_device)

                for i, sl in enumerate(batch_slices):
                    predicted_logits[sl] += (prediction_batch[i] * gaussian if use_gaussian else prediction_batch[i])
                    n_predictions[sl[1:]] += (gaussian if use_gaussian else 1)

                # 배치가 처리되었으므로 초기화
                batch_slices = []


        predicted_logits /= n_predictions
        # check for infs
        if torch.any(torch.isinf(predicted_logits)):
            raise RuntimeError('Encountered inf in predicted array. Aborting... If this problem persists, '
                                'reduce value_scaling_factor in compute_gaussian or increase the dtype of '
                                'predicted_logits to fp32')
    except Exception as e:
        del predicted_logits, n_predictions, prediction, gaussian, workon
        empty_cache(device)
        empty_cache(results_device)
        raise e
    return predicted_logits


@torch.no_grad()
def predict_sliding_window_return_logits(model: torch.nn.Module,
                                         input_image: torch.Tensor, 
                                         patch_size: Tuple[int, ...],
                                         device: torch.device = torch.device('cpu'),
                                         batch_size=4,
                                         step_size=0.5,
                                         mirror_axes: List[int] = [0, 1, 2]
                                         ) -> Union[np.ndarray, torch.Tensor]:
    assert isinstance(input_image, torch.Tensor)
    
    data, slicer_revert_padding = pad_nd_image(input_image, patch_size,
                                                'constant', {'value': 0}, True,
                                                None)

    slicers = _internal_get_sliding_window_slicers(data.shape[1:], patch_size, step_size)
    predicted_logits = _internal_predict_sliding_window_return_logits(model, data, 
                                                                      slicers, patch_size,
                                                                      do_on_device=True,
                                                                      device=device,
                                                                      batch_size=batch_size,
                                                                      mirror_axes=mirror_axes)
    empty_cache(device)
    # revert padding
    predicted_logits = predicted_logits[tuple([slice(None), *slicer_revert_padding[1:]])]

    return predicted_logits