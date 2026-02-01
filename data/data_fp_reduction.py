import os, random
import pandas as pd
import numpy as np

from torch.utils.data import Dataset, Sampler
from batchgenerators.dataloading.data_loader import DataLoader
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
import SimpleITK as sitk
import torch
from functools import partial
from threadpoolctl import threadpool_limits

from data.transform_nnunet import get_training_transforms, get_validation_transforms

def windowing_3ch(img):

    def windowing(img, window_center, window_width):
        lower_bound = window_center - window_width / 2
        upper_bound = window_center + window_width / 2
        img = np.clip(img, lower_bound, upper_bound)
        img = (img - lower_bound) / (upper_bound - lower_bound)
        ## Normalize
        # img = (img - 0.5) / 0.5
        return img
    
    return np.stack([
        windowing(img, 100, 150),
        windowing(img, 40, 400),
        windowing(img, 300, 1000)],
        axis=0
        )

def get_valid_center_with_jitter(base_center, patch_size, image_shape, jitter_range=0.5):
    """
    bleeding 위치 주변에서 약간의 random offset을 준 center 계산
    """
    center = []
    for i in range(3):
        # jitter 범위 계산 (patch_size의 일정 비율)
        jitter = int(patch_size[i] * jitter_range)
        
        # 최소/최대 허용 범위 계산
        min_valid = patch_size[i] // 2
        max_valid = image_shape[i] - patch_size[i] // 2
        
        # base_center에 random offset 추가
        offset = random.randint(-jitter, jitter)
        pos = base_center[i] + offset
        
        # 범위 체크 및 조정
        if pos < min_valid:
            center.append(min_valid)
        elif pos > max_valid:
            center.append(max_valid)
        else:
            center.append(pos)
            
    return center

def extract_patches(image, mask_gt, mask_stage1,
                    sample_positive=True, 
                    patch_size=(32, 256, 256)):
    
    # Ensure image and mask are the same shape
    assert image.shape == mask_gt.shape, "Image and mask shapes do not match before padding."

    # Calculate how much padding is needed
    need_to_pad = [max(0, patch_size[i] - image.shape[i]) for i in range(3)]
    pad_width = [(0, need_to_pad[i]) for i in range(3)]
    
    # Apply the same padding to both image and mask
    image = np.pad(image, pad_width, mode='constant', constant_values=-1024)
    mask_gt = np.pad(mask_gt, pad_width, mode='constant', constant_values=0)
    mask_stage1 = np.pad(mask_stage1, pad_width, mode='constant', constant_values=0)

    # Extract bleeding locations from the mask
    bleeding_indices_gt = np.argwhere(mask_gt == 1)
    bleeding_indices_stage1 = np.argwhere(mask_stage1 == 1)

    if sample_positive:
        active_patch = 0
    
        # Randomly choose a location with bleeding until a valid patch is found
        while active_patch == 0:
            # Choose a random bleeding center
            # 메인 코드
            base_center = random.choice(bleeding_indices_gt)
            center = get_valid_center_with_jitter(base_center, patch_size, image.shape)

            # Calculate the start and end of the patch
            start = [center[i] - patch_size[i] // 2 for i in range(3)]
            end = [start[i] + patch_size[i] for i in range(3)]

            # Extract the patch from the image and mask
            patch_image = image[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
            patch_mask_gt = mask_gt[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
            patch_mask_stage1 = mask_stage1[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
            
            # Check if the patch contains enough bleeding
            if patch_mask_gt.sum() > 20:
                active_patch = 1

    else:
        base_center = random.choice(bleeding_indices_stage1)
        center = get_valid_center_with_jitter(base_center, patch_size, image.shape)

        # Calculate the start and end of the patch
        start = [center[i] - patch_size[i] // 2 for i in range(3)]
        end = [start[i] + patch_size[i] for i in range(3)]

        # Extract the patch from the image and mask
        patch_image = image[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
        patch_mask_gt = mask_gt[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
        patch_mask_stage1 = mask_stage1[start[0]:end[0], start[1]:end[1], start[2]:end[2]]        

    return patch_image, patch_mask_gt, patch_mask_stage1

class ActiveDataset(Dataset):
    def __init__(
        self, 
        csv_path0: str = '/home/kuchoco97/work/Active-bleeding/01_active_patch_data/data_3d_final_resampled/train_abnormal_stage2.csv',
        csv_path1: str = '/home/kuchoco97/work/Active-bleeding/01_active_patch_data/data_3d_final_resampled/train_normal_stage2.csv',
        fold: int = 0,
        mode: str = 'train',
        deep_supervision: bool = True,
        patch_size: tuple = (32, 256, 256),
        is_cascaded: bool = False
        ):
        
        self.df0 = pd.read_csv(csv_path0, keep_default_na=False)
        self.df1 = pd.read_csv(csv_path1, keep_default_na=False)
        self.df0['active'] = 1
        self.df1['active'] = 0
        
        self.df = pd.concat([self.df0, self.df1], axis=0).reset_index(drop=True)

        if mode == 'train':
            self.df = self.df[self.df['fold'] != fold].reset_index(drop=True)
        else:
            self.df = self.df[self.df['fold'] == fold].reset_index(drop=True)
        
        print(f'Number of {mode} images: {len(self.df)} for fold {fold}')
        self.deep_supervision = deep_supervision
        self.abnormal_indices = self.df[self.df['active'] == 1].index
        self.patch_size = patch_size
        self.is_cascaded = is_cascaded

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx, positive=True):
        if positive:
            img_path = self.df.iloc[idx]['image_path']
            mask_gt_path = self.df.iloc[idx]['mask_path']
            mask_stage1_path = self.df.iloc[idx]['mask_stage1_path']

            img = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
            mask_gt = sitk.GetArrayFromImage(sitk.ReadImage(mask_gt_path))
            mask_stage1 = sitk.GetArrayFromImage(sitk.ReadImage(mask_stage1_path))

            img, mask_gt, mask_stage1 = extract_patches(img, mask_gt, mask_stage1, sample_positive=True, patch_size=self.patch_size)
        else:
            img_path = self.df.iloc[idx]['image_path']
            mask_gt_path = self.df.iloc[idx]['mask_path']
            mask_stage1_path = self.df.iloc[idx]['mask_stage1_path']

            img = sitk.GetArrayFromImage(sitk.ReadImage(img_path))

            if type(mask_gt_path) == str:
                mask_gt = sitk.GetArrayFromImage(sitk.ReadImage(mask_gt_path))
            else:
                mask_gt = np.zeros_like(img)

            mask_stage1 = sitk.GetArrayFromImage(sitk.ReadImage(mask_stage1_path))

            img, mask_gt, mask_stage1 = extract_patches(img, mask_gt, mask_stage1, sample_positive=False, patch_size=self.patch_size)

        img = windowing_3ch(img)
        mask_gt = mask_gt[None, ...]
        mask_stage1 = mask_stage1[None, ...]

        if self.is_cascaded:
            mask_gt = np.vstack([mask_gt, mask_stage1])
            # print(mask_gt.shape)
        

        data_dict = {'data': img, 'seg': mask_gt}
        data_dict['image_path'] = img_path

        if mask_gt.sum() > 20:
            data_dict['is_active'] = torch.FloatTensor([1])
        else:
            data_dict['is_active'] = torch.FloatTensor([0])

        return data_dict
    

class ActiveDataLoader3D(DataLoader):
    def __init__(self, dataset, batch_size, positive_ratio=0.5, transforms=None):
        super().__init__(dataset, batch_size, infinite=True)
        self.dataset = dataset
        self.positive_ratio = positive_ratio
        self.transforms = transforms

    def get_indices(self):
        # abnormal_batch_size = max(1, int(self.batch_size * self.positive_ratio))
        abnormal_batch_size = int(self.batch_size * self.positive_ratio)
        normal_batch_size = self.batch_size - abnormal_batch_size
        
        # get indices for batch
        abnormal_indices = np.random.choice(self.dataset.abnormal_indices, size=abnormal_batch_size, replace=False)
        normal_indices = np.random.choice(self.dataset.df.index, size=normal_batch_size, replace=False)
        abnormal_indices = np.array(abnormal_indices).reshape(-1)
        normal_indices = np.array(normal_indices).reshape(-1)

        return abnormal_indices, normal_indices

    def generate_train_batch(self):
        abnormal_indices, normal_indices = self.get_indices()
        data_all = []
        seg_all = []
        is_active_all = []
        image_path_all = []

        for j, idx in enumerate(abnormal_indices):
            data_dict = self._data.__getitem__(idx, positive=True)
            data_all.append(data_dict['data'])
            seg_all.append(data_dict['seg'])
            is_active_all.append(data_dict['is_active'])
            image_path_all.append(data_dict['image_path'])

        for j, idx in enumerate(normal_indices):
            data_dict = self._data.__getitem__(idx, positive=False)
            data_all.append(data_dict['data'])
            seg_all.append(data_dict['seg'])
            is_active_all.append(data_dict['is_active'])
            image_path_all.append(data_dict['image_path'])

        data_all = np.stack(data_all)
        seg_all = np.stack(seg_all)
        is_active_all = np.stack(is_active_all)
        image_path_all = np.stack(image_path_all)

        # shuffle
        indices = np.arange(len(data_all))
        np.random.shuffle(indices)
        data_all = data_all[indices]
        seg_all = seg_all[indices]
        is_active_all = is_active_all[indices]
        image_path_all = image_path_all[indices]

        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    data_all = torch.from_numpy(data_all).float()
                    seg_all = torch.from_numpy(seg_all).to(torch.int16)
                    is_active_all = torch.from_numpy(is_active_all).float()

                    images = []
                    segs = []

                    for b in range(self.batch_size):
                        tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
                        tmp['image'] = (tmp['image'].clamp(0, 1) - 0.5) / 0.5 # Normalize to [-1, 1]
                        images.append(tmp['image'])
                        segs.append(tmp['segmentation'])
                    
                    data_all = torch.stack(images)
                    if isinstance(segs[0], list):
                        seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                        
                    else:
                        seg_all = torch.stack(segs)
                        
                    del segs, images

            return {'data': data_all, 'target': seg_all, 'is_active': is_active_all, 'image_path': image_path_all}

        return {'data': data_all, 'target': seg_all, 'is_active': is_active_all, 'image_path': image_path_all}


def get_data_loaders(fold=0, batch_size=4, 
                     num_workers=4, deep_supervision=True, 
                     positive_ratio=0.5, patch_size=(32, 256, 256),
                     is_cascaded=False
                     ):

    rotation_for_DA = (-180. / 360 * 2. * np.pi, 180. / 360 * 2. * np.pi)

    mirror_axes = (0, 1, 2)
    deep_supervision_scales = [[1.0, 1.0, 1.0],
                               [1.0, 0.5, 0.5],
                               [1.0, 0.25, 0.25],
                               [1.0, 0.125, 0.125]]

    tr_transforms = get_training_transforms(patch_size, 
                                            rotation_for_DA, 
                                            deep_supervision_scales, 
                                            mirror_axes, 
                                            do_dummy_2d_data_aug=True,
                                            is_cascaded=is_cascaded, foreground_labels=[1])

    val_transforms = get_validation_transforms(deep_supervision_scales, is_cascaded, [1])

    train_ds = ActiveDataset(fold=fold, mode='train', deep_supervision=deep_supervision, patch_size=patch_size, is_cascaded=is_cascaded)
    val_ds = ActiveDataset(fold=fold, mode='val', deep_supervision=deep_supervision, patch_size=patch_size, is_cascaded=is_cascaded)
    
    train_loader = ActiveDataLoader3D(train_ds, batch_size, positive_ratio, transforms=tr_transforms)
    val_loader = ActiveDataLoader3D(val_ds, 2, 0.5, transforms=val_transforms)

    mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=train_loader, transform=None,
                                                num_processes=num_workers,
                                                num_cached=max(6, num_workers // 2), seeds=None,
                                                pin_memory=True, wait_time=0.002)
    
    mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=val_loader,
                                              transform=None, num_processes=max(1, num_workers // 2),
                                              num_cached=max(3, num_workers // 4), seeds=None,
                                              pin_memory=True,
                                              wait_time=0.002)

    return mt_gen_train, mt_gen_val