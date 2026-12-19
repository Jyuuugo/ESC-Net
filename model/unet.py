import torch
import torch.nn as nn

from .DSMB import DSMB
from .model_util import skip_concat, skip_sum
from .submodules import (
    ConvLayer, UpsampleConvLayer, TransposedConvLayer,
    RecurrentConvLayer, ResidualBlock, SparseTransformer,
)


class BaseUNet(nn.Module):
    def __init__(self, base_num_channels, num_encoders, num_residual_blocks,
                 num_output_channels, skip_type, norm, use_upsample_conv,
                 num_bins, recurrent_block_type=None, kernel_size=5,
                 channel_multiplier=2, use_sparsefilter_decoder=False):
        super(BaseUNet, self).__init__()
        self.base_num_channels = base_num_channels
        self.num_encoders = num_encoders
        self.num_residual_blocks = num_residual_blocks
        self.num_output_channels = num_output_channels
        self.kernel_size = kernel_size
        self.skip_type = skip_type
        self.norm = norm
        self.num_bins = num_bins
        self.recurrent_block_type = recurrent_block_type
        self.use_sparsefilter_decoder = use_sparsefilter_decoder

        self.encoder_input_sizes = [int(self.base_num_channels * pow(channel_multiplier, i)) for i in range(self.num_encoders)]
        self.encoder_output_sizes = [int(self.base_num_channels * pow(channel_multiplier, i + 1)) for i in range(self.num_encoders)]
        self.max_num_channels = self.encoder_output_sizes[-1]
        self.skip_ftn = {"sum": skip_sum, "concat": skip_concat}[skip_type]
        print('Using skip: {}'.format(self.skip_ftn))
        if use_upsample_conv:
            print('Using UpsampleConvLayer (slow, but no checkerboard artefacts)')
            self.UpsampleLayer = UpsampleConvLayer
        else:
            print('Using TransposedConvLayer (fast, with checkerboard artefacts)')
            self.UpsampleLayer = TransposedConvLayer
        assert(self.num_output_channels > 0)
        print(f'Kernel size {self.kernel_size}')
        print(f'Skip type {self.skip_type}')
        print(f'norm {self.norm}')

    def build_resblocks(self):
        self.resblocks = nn.ModuleList()
        for i in range(self.num_residual_blocks):
            self.resblocks.append(ResidualBlock(self.max_num_channels, self.max_num_channels, norm=self.norm))

    def build_decoders(self):
        decoder_input_sizes = reversed(self.encoder_output_sizes)
        decoder_output_sizes = reversed(self.encoder_input_sizes)
        decoders = nn.ModuleList()
        for idx, (input_size, output_size) in enumerate(zip(decoder_input_sizes, decoder_output_sizes)):

            if idx == 0 and self.use_sparsefilter_decoder:
                decoders.append(SparseTransformer(
                    2 * input_size if self.skip_type == 'concat' else input_size,
                    output_size))
            else:
                decoders.append(self.UpsampleLayer(
                    2 * input_size if self.skip_type == 'concat' else input_size,
                    output_size, kernel_size=self.kernel_size,
                    padding=self.kernel_size // 2, norm=self.norm))
        return decoders

    def build_prediction_layer(self, num_output_channels, norm=None):
        return ConvLayer(self.base_num_channels,
                         num_output_channels, 1, activation=None, norm=norm)


class UNetRecurrent(BaseUNet):
    def __init__(self, unet_kwargs):
        final_activation = unet_kwargs.pop('final_activation', 'none')
        self.final_activation = getattr(torch, final_activation, None)
        print(f'Using {self.final_activation} final activation')

        # Extract attention parameters (optional)
        attention_layers = unet_kwargs.pop('attention_layers', None)
        num_attention_heads = unet_kwargs.pop('num_attention_heads', None)
        if num_attention_heads is None:
            num_attention_heads = 4
        self.num_attention_heads = num_attention_heads
        self._configured_attention_layers = attention_layers

        unet_kwargs['num_output_channels'] = 1
        super().__init__(**unet_kwargs)

        if self._configured_attention_layers is None:
            attention_layers = list(range(self.num_encoders + 1))
        else:
            attention_layers = self._configured_attention_layers

        self.attention_layers = set(int(idx) for idx in attention_layers)
        self.use_attention = len(self.attention_layers) > 0
        if self.use_attention:
            enabled_layers = sorted(self.attention_layers)
            print(f'Using DSMB with {self.num_attention_heads} heads on layers {enabled_layers}')
        else:
            print('DSMB disabled')

        self.head = ConvLayer(self.num_bins, self.base_num_channels,
                              kernel_size=self.kernel_size, stride=1,
                              padding=self.kernel_size // 2)  # N x C x H x W -> N x 32 x H x W

        self.encoders = nn.ModuleList()
        for input_size, output_size in zip(self.encoder_input_sizes, self.encoder_output_sizes):
            self.encoders.append(RecurrentConvLayer(
                input_size, output_size, kernel_size=self.kernel_size, stride=2,
                padding=self.kernel_size // 2,
                recurrent_block_type=self.recurrent_block_type, norm=self.norm))

        self.build_resblocks()
        self.decoders = self.build_decoders()
        self.states = [None] * self.num_encoders

        self.skip_attentions = nn.ModuleList()

        decoder_input_sizes = list(reversed(self.encoder_output_sizes))
        for i, dim in enumerate(decoder_input_sizes):
            if self.skip_type == 'concat':
                attn_dim = 2 * dim
            else:  # 'sum'
                attn_dim = dim

            layer_index = self.num_encoders - i
            if layer_index in self.attention_layers:
                module = DSMB(attn_dim, self.num_attention_heads)
                print(f'Skip attention layer {layer_index} enabled: dim={attn_dim}, heads={self.num_attention_heads}')
            else:
                module = nn.Identity()
                print(f'Skip attention layer {layer_index} disabled')
            self.skip_attentions.append(module)

        if self.skip_type == 'concat':
            head_attn_dim = 2 * self.base_num_channels
            self.head_skip_projection = nn.Conv2d(head_attn_dim, self.base_num_channels, 1)
        else:
            head_attn_dim = self.base_num_channels
            self.head_skip_projection = None

        if 0 in self.attention_layers:
            self.head_skip_attention = DSMB(head_attn_dim, self.num_attention_heads)
            print(f'Head skip attention enabled: dim={head_attn_dim}, heads={self.num_attention_heads}')
        else:
            self.head_skip_attention = nn.Identity()
            print('Head skip attention disabled')

        # Build prediction layer
        self.pred = self.build_prediction_layer(self.num_output_channels, self.norm)

    def forward(self, x, prev_recs=None):
        """
        :param x: N x num_input_channels x H x W
        :param prev_recs: N x 1 x H x W (previous reconstructions)
        :return: N x num_output_channels x H x W
        """

        # head
        x = self.head(x)
        head = x

        # encoder
        blocks = []
        for i, encoder in enumerate(self.encoders):
            x, state = encoder(x, self.states[i])
            blocks.append(x)
            self.states[i] = state

        # residual blocks
        for resblock in self.resblocks:
            x = resblock(x)

        # decoder with optional attention-enhanced skip connections
        for i, decoder in enumerate(self.decoders):
            skip_from_encoder = blocks[self.num_encoders - i - 1]

            # Apply skip connection
            skip_connected = self.skip_ftn(x, skip_from_encoder)

            # Apply attention (Identity if disabled for this layer)
            skip_connected = self.skip_attentions[i](skip_connected)

            # Pass through decoder
            if isinstance(decoder, SparseTransformer):
                x = decoder(skip_connected, prev_recs)
            else:
                x = decoder(skip_connected)

        # tail with optional attention-enhanced skip connection
        head_skip_connected = self.skip_ftn(x, head)

        head_skip_connected = self.head_skip_attention(head_skip_connected)
        # Project back to base_num_channels if using concat
        if self.head_skip_projection is not None:
            head_skip_connected = self.head_skip_projection(head_skip_connected)

        img = self.pred(head_skip_connected)

        if self.final_activation is not None:
            img = self.final_activation(img)

        return {'image': img}
