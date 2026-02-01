from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.residual import BasicBlockD, BottleneckD
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
import torch
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim
from monai.networks.blocks.aspp import SimpleASPP

from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
from typing import Union, Type, List, Tuple
from einops import reduce
from nnunetv2.utilities.network_initialization import InitWeights_He


class ResUNetMulti(nn.Module):
    def __init__(self,
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
                 num_classes: int,
                 n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
                 conv_bias: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = False,
                 block: Union[Type[BasicBlockD], Type[BottleneckD]] = BasicBlockD,
                 bottleneck_channels: Union[int, List[int], Tuple[int, ...]] = None,
                 stem_channels: int = None,
                 reconstruction: bool = True,
                 classification: bool = True,
                 aspp: bool = False,
                 squeeze_excitation: bool = True
                 ):
        """
        nonlin_first: if True you get conv -> nonlin -> norm. Else it's conv -> norm -> nonlin
        """
        super().__init__()

        self.encoder = ResidualEncoder(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
                                       n_blocks_per_stage, conv_bias, norm_op, norm_op_kwargs, dropout_op,
                                       dropout_op_kwargs, nonlin, nonlin_kwargs, block, bottleneck_channels,
                                       return_skips=True, disable_default_stem=False, stem_channels=stem_channels,
                                       squeeze_excitation=squeeze_excitation)

        self.decoder = UNetDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision, nonlin_first=False)
        
        self.reconstruction = reconstruction
        self.classification = classification

        
        if classification:
            self.cls_head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
                nn.Linear(features_per_stage[-1], num_classes)
            )

        if aspp:
            self.aspp = SimpleASPP(3, in_channels=320, conv_out_channels=80, norm_type='INSTANCE')

    def forward(self, x):

        return_dict = {
            'logits': None,
            'seg_logits': None,
            'recon_logits': None
        }
        
        skips = self.encoder(x)

        if hasattr(self, 'aspp'):
            skips[-1] = self.aspp(skips[-1])

        return_dict['seg_logits'] = self.decoder(skips)

        if self.classification:
            return_dict['logits'] = self.cls_head(skips[-1])

        if self.reconstruction:
            return_dict['recon_logits'] = self.recon_decoder(skips)

        return return_dict

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), "just give the image size without color/feature channels or " \
                                                            "batch channel. Do not give input_size=(b, c, x, y(, z)). " \
                                                            "Give input_size=(x, y(, z))!"
        return self.encoder.compute_conv_feature_map_size(input_size) + self.decoder.compute_conv_feature_map_size(input_size)
    
def get_resunet_model(num_input_channels: int = 3,
                      deep_supervision: bool = True,
                      num_classes: int = 1,
                      reconstruction: bool = False,
                      classification: bool = True,
                      aspp: bool = False,
                      squeeze_excitation: bool = True):

    network_kwargs = {
        'input_channels': num_input_channels,
        'n_stages': 5,
        'features_per_stage': (32, 64, 128, 256, 320),
        'conv_op': nn.Conv3d,
        'kernel_sizes': ((1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)), 
        'strides':      ((1, 1, 1), (1, 2, 2), (1, 2, 2), (1, 2, 2), (2, 2, 2)), 
        'n_blocks_per_stage': (1, 3, 4, 6, 3), 
        'num_classes': num_classes,
        'n_conv_per_stage_decoder': (1, 1, 1, 1),
        'conv_bias': True,
        'norm_op': nn.InstanceNorm3d,
        'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
        'dropout_op': None, 'dropout_op_kwargs': None,
        'nonlin': nn.LeakyReLU, 'nonlin_kwargs': {'inplace': True},
        'deep_supervision': deep_supervision,
        'reconstruction': reconstruction, 
        'classification': classification,
        'aspp': aspp,
        'squeeze_excitation': squeeze_excitation
        }

    # network class name!!
    model = ResUNetMulti(**network_kwargs)
    model.apply(InitWeights_He(1e-2))
    return model


class ResEncoder(nn.Module):
    def __init__(self,
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
                 num_classes: int,
                 conv_bias: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 block: Union[Type[BasicBlockD], Type[BottleneckD]] = BasicBlockD,
                 bottleneck_channels: Union[int, List[int], Tuple[int, ...]] = None,
                 stem_channels: int = None,
                 aspp: bool = True,
                 squeeze_excitation: bool = False
                 ):
        """
        nonlin_first: if True you get conv -> nonlin -> norm. Else it's conv -> norm -> nonlin
        """
        super().__init__()

        self.encoder = ResidualEncoder(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
                                       n_blocks_per_stage, conv_bias, norm_op, norm_op_kwargs, dropout_op,
                                       dropout_op_kwargs, nonlin, nonlin_kwargs, block, bottleneck_channels,
                                       return_skips=True, disable_default_stem=False, stem_channels=stem_channels,
                                       squeeze_excitation=squeeze_excitation)

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(features_per_stage[-1], num_classes)
        )

        if aspp:
            self.aspp = SimpleASPP(3, in_channels=320, conv_out_channels=80, norm_type='INSTANCE')

    def forward(self, x):

        return_dict = {
            'logits': None,
            'seg_logits': None,
            'recon_logits': None
        }
        
        skips = self.encoder(x)

        if hasattr(self, 'aspp'):
            skips[-1] = self.aspp(skips[-1])

        return_dict['logits'] = self.cls_head(skips[-1])
        return return_dict

    
def get_resunet_cls_model(num_input_channels: int = 4,
                          num_classes: int = 1,
                          aspp: bool = False,
                          squeeze_excitation: bool = False):

    network_kwargs = {
        'input_channels': num_input_channels,
        'n_stages': 5,
        'features_per_stage': (32, 64, 128, 256, 320),
        'conv_op': nn.Conv3d,
        'kernel_sizes': ((1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)), 
        'strides':      ((1, 1, 1), (1, 2, 2), (1, 2, 2), (1, 2, 2), (2, 2, 2)), 
        'n_blocks_per_stage': (1, 3, 4, 6, 3), 
        'num_classes': num_classes,
        'conv_bias': True,
        'norm_op': nn.InstanceNorm3d,
        'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
        'dropout_op': None, 'dropout_op_kwargs': None,
        'nonlin': nn.LeakyReLU, 'nonlin_kwargs': {'inplace': True},
        'aspp': aspp,
        'squeeze_excitation': squeeze_excitation
        }

    # network class name!!
    model = ResEncoder(**network_kwargs)
    model.apply(InitWeights_He(1e-2))
    return model

