import warnings
warnings.filterwarnings('ignore')
import argparse
from pathlib import Path
from natsort import natsorted
import numpy as np
import torch
from torch.nn import functional as F
import SimpleITK as sitk
import pandas as pd
from tqdm.auto import tqdm

from model.resunet import get_resunet_model
from utils.inference import predict_sliding_window_return_logits
from data.data import windowing_3ch
from utils.resample import resample_image, resample_mask_to_original_shape


class SegmentationWrapper:
    def __init__(self, model):
        self.model = model
        
    def __call__(self, image):
        seg_logits = self.model(image)['seg_logits']
        return seg_logits

def cal_dice(pred, target):
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-6)
    return dice

def process_nifti(nifti_path, save_root, seg_model, device):

    image = sitk.ReadImage(str(nifti_path))
    image_array, original_shape = resample_image(image)
    image_array = windowing_3ch(image_array)
    image_array = (image_array - 0.5) / 0.5  # [0,1] => [-1,1]
    image_array = torch.FloatTensor(image_array)
    print(f"Image shape Original Shape:{original_shape}, After preprocessing: {image_array.shape}")

    with torch.no_grad():
        logits = predict_sliding_window_return_logits(seg_model, 
                                                      image_array, 
                                                      (32, 256, 256), 
                                                      device, 
                                                      batch_size=2, 
                                                      step_size=0.5,
                                                      mirror_axes=(0, 1, 2))
        prob = F.logsigmoid(logits).exp()
        pred = torch.where(prob > 0.5, 1, 0).squeeze().cpu().numpy()
        pred = resample_mask_to_original_shape(pred, original_shape)

    result = {
        'nifti': str(nifti_path.absolute()),
        'volume': pred.sum() * np.prod(image.GetSpacing()) / 1000  # in ml
    }

    # 파일 저장
    pred_sitk = sitk.GetImageFromArray(pred.astype(np.uint8))
    pred_sitk.CopyInformation(image)
    pred_sitk = sitk.Cast(pred_sitk, sitk.sitkUInt8)
    sitk.WriteImage(pred_sitk, str(save_root / f'{nifti_path.name[:-7]}.nii.gz'))

    return result

def get_args_parser():
    parser = argparse.ArgumentParser(description="Active-Bleeding Inference Script")
    parser.add_argument('--input_dir', type=str, required=True, help='Path to input images')
    parser.add_argument('--save_dir', type=str, required=True, help='Path to save results')
    parser.add_argument('--ckpt', type=str, default='ckpt/final_model.pth', help='Path to model checkpoint')
    parser.add_argument('--device', type=int, default=0, help='Device (cuda or cpu)')
    return parser.parse_args()

def main():
    args = get_args_parser()
    
    # 설정
    input_root = Path(args.input_dir)
    save_root = Path(args.save_dir)
    save_root.mkdir(exist_ok=True, parents=True)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

    # 모델 로드
    print(f"==> Loading model from {args.ckpt}")
    model = get_resunet_model(classification=False, aspp=True, squeeze_excitation=False, deep_supervision=False)
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()
    model = model.to(device)
    seg_model = SegmentationWrapper(model)

    # 데이터 리스트
    niftis = natsorted(input_root.glob('*.nii.gz'))
    print(f"==> Found {len(niftis)} files.")

    results = []
    for nifti in tqdm(niftis):
        res = process_nifti(nifti, save_root, seg_model, device)
        results.append(res)

    # 결과 저장
    df = pd.DataFrame(results)
    df.to_csv(save_root / 'results.csv', index=False)
    print(f"==> Results saved to {save_root / 'results.csv'}")

if __name__ == '__main__':
    main()