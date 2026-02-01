from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim, get_matching_instancenorm, convert_dim_to_conv_op
from monai.networks.blocks.aspp import SimpleASPP

from torch import nn
import torch
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
from typing import Union, Type, List, Tuple
from einops import reduce
from nnunetv2.utilities.network_initialization import InitWeights_He

class ReconDecoder(UNetDecoder):
    def __init__(self,
                 encoder: PlainConvEncoder,
                 num_classes: int,
                 n_conv_per_stage: Union[int, Tuple[int, ...], List[int]],
                 deep_supervision: bool = False,
                 nonlin_first: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[nn.Dropout]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 conv_bias: bool = None
                 ):
        super().__init__(encoder, 
                         num_classes, 
                         n_conv_per_stage, 
                         deep_supervision, 
                         nonlin_first, 
                         norm_op, 
                         norm_op_kwargs, 
                         dropout_op, 
                         dropout_op_kwargs, 
                         nonlin, 
                         nonlin_kwargs, 
                         conv_bias)
        
        self.deep_supervision = deep_supervision
        self.encoder = encoder
        self.num_classes = num_classes
        n_stages_encoder = len(encoder.output_channels)
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * (n_stages_encoder - 1)
        assert len(n_conv_per_stage) == n_stages_encoder - 1, "n_conv_per_stage must have as many entries as we have " \
                                                          "resolution stages - 1 (n_stages in encoder - 1), " \
                                                          "here: %d" % n_stages_encoder

        transpconv_op = get_matching_convtransp(conv_op=encoder.conv_op)
        conv_bias = encoder.conv_bias if conv_bias is None else conv_bias
        norm_op = encoder.norm_op if norm_op is None else norm_op
        norm_op_kwargs = encoder.norm_op_kwargs if norm_op_kwargs is None else norm_op_kwargs
        dropout_op = encoder.dropout_op if dropout_op is None else dropout_op
        dropout_op_kwargs = encoder.dropout_op_kwargs if dropout_op_kwargs is None else dropout_op_kwargs
        nonlin = encoder.nonlin if nonlin is None else nonlin
        nonlin_kwargs = encoder.nonlin_kwargs if nonlin_kwargs is None else nonlin_kwargs

        stages = []
        transpconvs = []
        seg_layers = []
        for s in range(1, n_stages_encoder):
            input_features_below = encoder.output_channels[-s]
            input_features_skip = encoder.output_channels[-(s + 1)]
            stride_for_transpconv = encoder.strides[-s]
            transpconvs.append(transpconv_op(
                input_features_below, input_features_skip, stride_for_transpconv, stride_for_transpconv,
                bias=conv_bias
            ))
            stages.append(StackedConvBlocks(
                n_conv_per_stage[s-1], encoder.conv_op, input_features_skip, input_features_skip,
                encoder.kernel_sizes[-(s + 1)], 1,
                conv_bias,
                norm_op,
                norm_op_kwargs,
                dropout_op,
                dropout_op_kwargs,
                nonlin,
                nonlin_kwargs,
                nonlin_first
            ))

            seg_layers.append(encoder.conv_op(input_features_skip, num_classes, 1, 1, 0, bias=True))

        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips):
        """
        :param skips: input feature maps from the encoder
        :return:
        """
        lres_input = skips[-1]
        seg_outputs = []
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres_input)
            x = self.stages[s](x)
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[s](x))
            elif s == (len(self.stages) - 1):
                seg_outputs.append(self.seg_layers[-1](x))
            lres_input = x

        seg_outputs = seg_outputs[::-1]

        if not self.deep_supervision:
            r = seg_outputs[0]
        else:
            r = seg_outputs
        return r

class PlainConvUNetMulti(nn.Module):
    def __init__(self,
                 input_channels: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[_ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
                 num_classes: int,
                 n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
                 conv_bias: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = True,
                 nonlin_first: bool = False,
                 dim: int = 3,
                 reconstruction: bool = True,
                 classification: bool = True,
                 aspp: bool = False
                 ):
        """
        nonlin_first: if True you get conv -> nonlin -> norm. Else it's conv -> norm -> nonlin
        """
        super().__init__()
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_conv_per_stage) == n_stages, "n_conv_per_stage must have as many entries as we have " \
                                                  f"resolution stages. here: {n_stages}. " \
                                                  f"n_conv_per_stage: {n_conv_per_stage}"
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), "n_conv_per_stage_decoder must have one less entries " \
                                                                f"as we have resolution stages. here: {n_stages} " \
                                                                f"stages, so it should have {n_stages - 1} entries. " \
                                                                f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"

        self.encoder = PlainConvEncoder(input_channels, n_stages, features_per_stage, conv_op, kernel_sizes, strides,
                                        n_conv_per_stage, conv_bias, norm_op, norm_op_kwargs, dropout_op,
                                        dropout_op_kwargs, nonlin, nonlin_kwargs, return_skips=True,
                                        nonlin_first=nonlin_first)
        self.decoder = UNetDecoder(self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision,
                                   nonlin_first=nonlin_first)
        
        self.reconstruction = reconstruction
        self.classification = classification

        if reconstruction:
            self.recon_decoder = ReconDecoder(
                                    self.encoder, 
                                    input_channels, 
                                    n_conv_per_stage_decoder, 
                                    nonlin_first=nonlin_first,
                                    deep_supervision=False
                                    )
        
        if classification:
            if dim == 3:
                self.cls_head = nn.Sequential(
                    nn.AdaptiveAvgPool3d(1),
                    nn.Flatten(),
                    nn.Linear(features_per_stage[-1], num_classes)
                )
            elif dim == 2:
                self.cls_head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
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
    


def get_nnunet_model(num_input_channels: int = 3,
                     deep_supervision: bool = True,
                     num_classes: int = 1,
                     reconstruction: bool = False,
                     classification: bool = True,
                     aspp: bool = False):

    network_kwargs = {
        'UNet_base_num_features': 32, 
        'n_conv_per_stage_encoder': [2, 2, 2, 2, 2], 
        'n_conv_per_stage_decoder': [2, 2, 2, 2], 
        'num_pool_per_axis': [1, 4, 4], 
        'conv_kernel_sizes':    ((1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)), 
        'pool_op_kernel_sizes': ((1, 1, 1), (1, 2, 2), (1, 2, 2), (1, 2, 2), (2, 2, 2)), 
        'unet_max_num_features': 320, 
        'resampling_fn_data': 'resample_data_or_seg_to_shape', 
        'resampling_fn_seg': 'resample_data_or_seg_to_shape', 
        'resampling_fn_data_kwargs': {'is_seg': False, 'order': 3, 'order_z': 0, 'force_separate_z': None}, 
        'resampling_fn_seg_kwargs': {'is_seg': True, 'order': 1, 'order_z': 0, 'force_separate_z': None}, 
        'resampling_fn_probabilities': 'resample_data_or_seg_to_shape', 
        'resampling_fn_probabilities_kwargs': {'is_seg': False, 'order': 1, 'order_z': 0, 'force_separate_z': None}, 
        'reconstruction': reconstruction, 
        }

    num_stages = len(network_kwargs['conv_kernel_sizes'])
    dim = len(network_kwargs['conv_kernel_sizes'][0])
    conv_op = convert_dim_to_conv_op(dim)

    kwargs = {
            'conv_bias': True,
            'norm_op': get_matching_instancenorm(conv_op),
            'norm_op_kwargs': {'eps': 1e-5, 'affine': True},
            'dropout_op': None, 'dropout_op_kwargs': None,
            'nonlin': nn.LeakyReLU, 'nonlin_kwargs': {'inplace': True},
            'reconstruction': network_kwargs['reconstruction']
        }
    
    conv_or_blocks_per_stage = {
        'n_conv_per_stage': network_kwargs['n_conv_per_stage_encoder'],
        'n_conv_per_stage_decoder': network_kwargs['n_conv_per_stage_decoder']
    }

    # network class name!!
    model = PlainConvUNetMulti(
        input_channels=num_input_channels,
        n_stages=num_stages,
        features_per_stage=[min(network_kwargs['UNet_base_num_features'] * 2 ** i,
                                network_kwargs['unet_max_num_features']) for i in range(num_stages)],
        conv_op=conv_op,
        kernel_sizes=network_kwargs['conv_kernel_sizes'],
        strides=network_kwargs['pool_op_kernel_sizes'],
        num_classes=num_classes,
        deep_supervision=deep_supervision,
        classification=classification,
        aspp=aspp,
        **conv_or_blocks_per_stage,
        **kwargs
    )

    model.apply(InitWeights_He(1e-2))
    return model
        