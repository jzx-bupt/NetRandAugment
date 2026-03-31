from Laserbeak.src.mixers import *
from functools import partial
from collections.abc import Iterable

from Laserbeak.src.transdfnet import TransformerBlock, ConvBlock


class LaserbeakCLR(nn.Module):
    def __init__(self, out_dim, input_channels,
                 channel_up_factor=32,
                 filter_grow_factor=2,
                 stage_count=4,
                 input_size=5000,
                 depth_wise=False,
                 kernel_size=8,
                 pool_stride_size=4,
                 pool_size=8,
                 mlp_hidden_dim=512,
                 mlp_dropout_p=(0.7, 0.5),
                 conv_expand_factor=1,
                 block_dropout_p=0.1,
                 conv_dropout_p=0.,
                 mhsa_kwargs={},
                 trans_depths=0,
                 trans_drop_path=0.,
                 conv_skip=False,
                 use_gelu=False,
                 stem_downproj=1.,
                 register_tokens=0,
                 flatten_feats=True,
                 **kwargs):
        super(LaserbeakCLR, self).__init__()

        # # # #
        # Convolutional Block related parameters
        # # # #

        self.input_channels = input_channels
        self.kernel_size = kernel_size  # kernel width
        self.pool_stride_size = pool_stride_size  # pooling stride, determines downsampling factor
        self.pool_size = pool_size  # pooling width
        self.flatten_feats = flatten_feats

        self.block_dropout_p = block_dropout_p  # dropout between stages
        self.conv_dropout_p = conv_dropout_p  # dropout between conv. layers in block

        self.filter_grow_factor = filter_grow_factor  # filter growth between stages
        self.conv_expand_factor = conv_expand_factor  # filter expansion inside conv. block
        self.conv_skip = conv_skip  # enable skip connections
        self.depth_wise = depth_wise  # enable conv. groups in stem block
        self.use_gelu = use_gelu  # replace default DF activations w/ GELU

        # filter count for first stage
        self.stage_count = stage_count
        self.init_filters = int(input_channels * channel_up_factor)  # dim. size of stem block output

        # calculate filter counts for later stages
        self.proj_dim = int(stem_downproj * self.init_filters)  # dim. size to project to after stem
        self.filter_nums = [int(self.proj_dim * (self.filter_grow_factor ** i))
                            for i in range(self.stage_count)]

        # # # #
        # Classification MLP related parameters
        # # # #

        self.input_size = input_size
        self.out_dim = out_dim

        self.mlp_hidden_dim = mlp_hidden_dim if isinstance(mlp_hidden_dim, Iterable) else [mlp_hidden_dim] * 2
        self.mlp_dropout_p = mlp_dropout_p if isinstance(mlp_dropout_p, Iterable) else [mlp_dropout_p] * len(
            self.mlp_hidden_dim)

        self.stage_sizes = self.__stage_size(self.input_size)
        self.fmap_size = self.stage_sizes[-1]

        # # # #
        # Transformer Block related parameters
        # # # #

        # mixing op for transformer blocks
        mhsa_mixer = partial(MHSAttention, )
        mhsa_kwargs = mhsa_kwargs if isinstance(mhsa_kwargs, (list, tuple)) else [mhsa_kwargs] * (stage_count - 1)
        self.mixers = [
            partial(mhsa_mixer, **mhsa_kwargs[i])
            for i in range(stage_count - 1)
        ]
        # number of transformer blocks per stage
        self.trans_depths = trans_depths if isinstance(trans_depths, (list, tuple)) else [trans_depths] * (
                    stage_count - 1)

        # "global" tokens exclusively used by transformer blocks
        self.register_tokens = register_tokens

        # construct the model using the selected params
        self.__build_model()

    def __build_model(self):
        """Construct the model layers
        """
        # pooling layer used to reduction sequence length in each stage
        self.max_pool = nn.MaxPool1d(self.pool_size,
                                     stride=self.pool_stride_size,
                                     padding=self.pool_size // 2)
        # dropout applied to the output of each stage
        self.stage_dropout = nn.Dropout(p=self.block_dropout_p)

        # initialization of sink tokens (if enabled)
        if self.register_tokens > 0:
            toks = nn.init.xavier_uniform_(torch.empty(self.filter_nums[0], self.register_tokens))
            self.sinks = nn.Parameter(toks)

        # blocks for each stage of the classifier
        # begin with initial conv. block
        stem_conv = ConvBlock(self.input_channels, self.init_filters,
                              nn.GELU() if self.use_gelu else nn.ELU(),
                              depth_wise=self.depth_wise,
                              expand_factor=self.conv_expand_factor,
                              drop_p=self.conv_dropout_p,
                              kernel_size=self.kernel_size,
                              res_skip=False,
                              max_pool=self.max_pool,
                              )
        if self.proj_dim != self.init_filters:
            stem_proj = nn.Conv1d(self.init_filters, self.proj_dim, kernel_size=1)
            stem = nn.Sequential(stem_conv, stem_proj)
        else:
            stem = stem_conv

        # model structure is organized as a list of stage blocks
        self.blocks = nn.ModuleList([stem])

        # build stages
        if self.stage_count > 1:
            for i in range(1, self.stage_count):
                cur_dim = self.filter_nums[i - 1]
                next_dim = self.filter_nums[i]

                # the core convolutional block for the stage current
                conv_block = ConvBlock(cur_dim, next_dim,
                                       nn.GELU() if self.use_gelu else nn.ReLU(),
                                       depth_wise=False,
                                       expand_factor=self.conv_expand_factor,
                                       drop_p=self.conv_dropout_p,
                                       kernel_size=self.kernel_size,
                                       res_skip=self.conv_skip,
                                       max_pool=self.max_pool,
                                       skip_toks=self.register_tokens,
                                       )
                block_list = [conv_block]

                # add transformer layers if they are enabled for the stage
                depth = self.trans_depths[i - 1]
                if depth > 0:
                    stage_mixer = self.mixers[i - 1]
                    stage_block = partial(TransformerBlock, dim=cur_dim,
                                          token_mixer=stage_mixer,
                                          skip_toks=self.register_tokens,
                                          )
                    block_list = [stage_block() for _ in range(depth)] + block_list

                # add stage block to model
                block = nn.ModuleList(block_list)
                self.blocks.append(block)

        # calculate total feature size after flattening
        self.fc_in_features = (self.register_tokens + self.fmap_size) * self.filter_nums[-1] if self.flatten_feats else \
        self.filter_nums[-1] * 2

        # build classification layers
        self.fc = nn.Linear(self.fc_in_features, self.out_dim)


    def __stage_size(self, input_size):
        """Calculate the sequence size after stages within the model (as a function of input_size)
        """
        fmap_size = [input_size]
        for i in range(len(self.filter_nums)):
            fmap_size.append(
                int((fmap_size[-1] - self.pool_size + 2 * (self.pool_size // 2)) / self.pool_stride_size) + 1)
        return fmap_size[1:]

    def features(self, x, pad_mask=None):
        """forward x through the primary 'feature extraction' layers consisting
            of multiple stages of convolutional and transformer blocks.
        """
        # apply stem block
        x = self.blocks[0](x)
        # assert not torch.any(x.isnan())
        # assert not torch.any(x.isinf())

        x = self.stage_dropout(x)

        # if sink tokens are enabled, append now
        if self.register_tokens > 0:
            x = torch.cat((self.sinks.unsqueeze(0).expand(x.shape[0], -1, -1), x), dim=2)

        # apply remaining stages
        for i, block in enumerate(self.blocks[1:]):
            # apply stage transformer blocks
            for j in range(len(block) - 1):
                x = block[j](x, pad_mask)
            # apply stage conv. block
            x = block[-1](x)
            x = self.stage_dropout(x)

        # if self.register_tokens > 0:
        #    x = x[:,:,self.register_tokens:]

        return x

    def forward(self, x,
                sample_sizes=None,
                return_feats=False,
                *args, **kwargs):
        """forward input features through the model
        Does the following:
        - fix input to correct dimension and size
        - run input through feature layers
        - run feature output through classification layers
        """

        # add channel dim if necessary
        if len(x.shape) < 3:
            x = x.unsqueeze(1)

        # clip sample length to maximum supported size and pad with zeros if necessary
        size_dif = x.shape[-1] - self.input_size
        if x.shape[-1] > self.input_size:
            x = x[..., :self.input_size]
        elif size_dif < 0:
            x = F.pad(x, (0, abs(size_dif)))

        # padding can be ignored during self-attention if configured with pad_masks
        # note: padding-aware self-attention does not seem to be improve performance, but reduces computation efficiency
        pad_masks = None
        if sample_sizes is not None:
            pad_masks = torch.stack([torch.cat((torch.zeros(min(s, self.input_size)),
                                                torch.ones(max(self.input_size - s, 0)))) for s in sample_sizes])
            pad_masks = pad_masks.to(x.get_device())
            pad_masks = pad_masks.unsqueeze(1)

        # feed through conv. blocks and flatten
        x = self.features(x, pad_masks)

        # feed flattened feature maps to mlp
        if self.flatten_feats:
            x = x.flatten(start_dim=1)  # dim = 1, don't flatten batch
        else:
            # x = torch.mean(x, 2).flatten(start_dim=1)
            # x = torch.max(x, 2).values.flatten(start_dim=1)
            x = torch.cat((torch.max(x, 2).values.flatten(start_dim=1),
                           torch.mean(x, 2).flatten(start_dim=1)), dim=1)
        g = self.fc(x)

        return g


class LaserbeakSimCLR(nn.Module):
    def __init__(self, laserbeak, projection_dim=128):
        super(LaserbeakSimCLR, self).__init__()
        self.backbone = laserbeak
        d_in = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.BatchNorm1d(d_in),
            nn.ReLU(inplace=True),
            nn.Linear(d_in, projection_dim)
        )

    def forward(self, x):
        return self.backbone(x)


if __name__ == '__main__':
    import json
    from load_utils import transform_file_location
    CONFIG_JSON = r'/NRA/Laserbeak/configs/laserbeak.json'
    with open(transform_file_location(CONFIG_JSON), 'r') as fi:
        model_config = json.load(fi)
    lb = LaserbeakCLR(out_dim=512, input_channels=6, **model_config)
    model = LaserbeakSimCLR(lb, projection_dim=128)
    print(model)
