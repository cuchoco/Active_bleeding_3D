import SimpleITK as sitk
import numpy as np
from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg, compute_new_shape

def resample_image(sitk_image):
    image_array = sitk.GetArrayFromImage(sitk_image)
    current_spacing = sitk_image.GetSpacing()
    new_spacing = (0.6738, 0.6738, 5.0)
    image_array = image_array.transpose(1, 2, 0)[None, ...]  

    shape = np.array(image_array.shape)
    new_shape = compute_new_shape(shape[1:], current_spacing, new_spacing)     

    image_array = resample_data_or_seg(image_array, new_shape, False, 2, 3, True, order_z=0).squeeze(0)
    image_array = image_array.transpose(2, 0, 1)
    original_shape = shape[1:]

    return image_array, original_shape

def resample_mask_to_original_shape(mask_array, original_shape):
    mask_array = mask_array.transpose(1, 2, 0)[None, ...] # (1xHxWxD)
    mask_array = resample_data_or_seg(mask_array, original_shape, True, 2, 3, True, order_z=0).squeeze(0)
    mask_array = mask_array.transpose(2, 0, 1) # (DxHxW)
    return mask_array