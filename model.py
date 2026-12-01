import torch
from torch import nn
import torch.nn.functional as F

from modules.simvp_modules import (ConvSC, ConvNeXtSubBlock, ConvMixerSubBlock, GASubBlock, gInception_ST,
                             HorNetSubBlock, MLPMixerSubBlock, MogaSubBlock, PoolFormerSubBlock,
                             SwinSubBlock, UniformerSubBlock, VANSubBlock, ViTSubBlock, TAUSubBlock)
from modules.inr import LIIF
from modules.latent_ode import LatentNeuralODE


class WINDY_Model(nn.Module):
    def __init__(self, in_shape, out_C=None, hid_S=16, hid_T=256, N_S=4, N_T=4, model_type='gSTA',
                 mlp_ratio=8., drop=0.0, drop_path=0.0, spatio_kernel_enc=3,
                 spatio_kernel_dec=3, act_inplace=True, **kwargs):
        super(WINDY_Model, self).__init__()
        self.args = kwargs
        T, C, H, W = in_shape  # T is pre_seq_length
        self.init_T = T
        
        # Determine output channels (default to input C if not specified)
        out_C = out_C if out_C is not None else C
        
        # If time encoding is enabled, add 4 channels to input (tod_sin, tod_cos, toy_sin, toy_cos)
        use_inr_dec = bool(kwargs.get('use_inr_decoder', False))
        use_time_encoding = bool(kwargs.get('use_time_encoding', False))
        self.use_time_encoding = use_time_encoding  # Store for forward method
        if use_time_encoding:
            C = C + 4  # Add 4 channels for time features
        # allow overriding core depths/widths via kwargs (from argparse)
        hid_S = int(kwargs.get('hid_S', hid_S))
        hid_T = int(kwargs.get('hid_T', hid_T))
        N_S = int(kwargs.get('N_S', N_S))
        N_T = int(kwargs.get('N_T', N_T))
        mlp_ratio = float(kwargs.get('mlp_ratio', mlp_ratio))
        spatio_kernel_enc = int(kwargs.get('spatio_kernel_enc', spatio_kernel_enc))
        spatio_kernel_dec = int(kwargs.get('spatio_kernel_dec', spatio_kernel_dec))
        # respect act_inplace given by caller
        act_inplace = bool(kwargs.get('act_inplace', act_inplace))
        H, W = int(H / 2**(N_S/2)), int(W / 2**(N_S/2))  # downsample 1 / 2**(N_S/2)
        # reduce encoder output channels to a small bottleneck (e.g., 4)
        self.enc_out_dim = int(kwargs.get('enc_out_dim', 4))
        self.enc = Encoder(C, hid_S, N_S, spatio_kernel_enc, act_inplace=act_inplace, C_out_last=self.enc_out_dim)
        if use_inr_dec:
            # Replace conv decoder with INR (LIIF) upsampler to original resolution
            self.dec = None
            self.inr_dec = LIIF(
                in_dim=self.enc_out_dim,
                out_dim=out_C,
                hidden_list=kwargs['inr_hidden'],
                posenc_num_freqs=int(kwargs['posenc_num_freqs']),
                posenc_include_input=bool(kwargs['posenc_include_input']),
                coord_encoding=str(kwargs['coord_encoding']),
                encode_rel_coords=bool(kwargs['encode_rel_coords']),
                hash_num_levels=int(kwargs['hash_num_levels']),
                hash_features_per_level=int(kwargs['hash_features_per_level']),
                hash_log2_hashmap_size=int(kwargs['hash_log2_hashmap_size']),
                hash_base_resolution=int(kwargs['hash_base_resolution']),
                hash_per_level_scale=float(kwargs['hash_per_level_scale']),
                use_time_encoding=bool(kwargs.get('use_time_encoding', False)),
                constant_mlp_out_dim=int(kwargs.get('constant_mlp_out_dim', 32)),
                inr_coord_noise=bool(kwargs.get('inr_coord_noise', True)),
                coord_noise_scale=float(kwargs.get('inr_coord_noise_scale', 0.3))
            )
        else:
            self.dec = Decoder(self.enc_out_dim, out_C, N_S, spatio_kernel_dec, act_inplace=act_inplace, C_hid_skip=hid_S)
            self.inr_dec = None

        model_type = 'gsta' if model_type is None else model_type.lower()
        if model_type == 'incepu':
            self.hid = MidIncepNet(T*self.enc_out_dim, hid_T, N_T)
        else:
            self.hid = MidMetaNet(T*self.enc_out_dim, hid_T, N_T,
                input_resolution=(H, W), model_type=model_type,
                mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)

        # Optional latent Neural ODE dynamics to roll future steps
        self.use_neuralode = bool(kwargs.get('use_neuralode', False))
        ode_dt = float(kwargs.get('ode_dt', 1.0))
        self.ode_dt = ode_dt
        if self.use_neuralode:
            # Use time_interval as step_size for ODE integration
            print(f"Initializing LatentNeuralODE with step_size (ode_dt): {ode_dt}")
            self.latent_ode = LatentNeuralODE(in_channels=self.enc_out_dim,
                                              hidden_channels=int(kwargs.get('ode_hidden', 64)),
                                              num_layers=int(kwargs.get('ode_layers', 2)),
                                              method=str(kwargs.get('ode_method', 'rk4')),
                                              step_size=ode_dt)

        # VAE components (optional)
        self.vae = bool(kwargs.get('vae', False))
        if self.vae:
            # Map reduced latent feature maps (enc_out_dim) to mean and log-variance
            self.mu_head = nn.Conv2d(self.enc_out_dim, self.enc_out_dim, kernel_size=1)
            self.logvar_head = nn.Conv2d(self.enc_out_dim, self.enc_out_dim, kernel_size=1)
        
        # Load constant data for INR decoder
        # Note: constant_data is NOT registered as buffer to allow flexible resolution changes
        self.constant_data = None
        self.constant_path = None
        use_const = bool(kwargs.get('use_constant_data', True))
        if use_inr_dec and use_const:
            from dataloader import load_constant_data
            const_path = str(kwargs.get('constant_data_path', '/hub_data2/seunghun/constant_0.25.grib'))
            self.constant_path = const_path  # Store path for later reloading
            self.constant_data = load_constant_data(const_path)
            if self.constant_data is not None:
                print(f"Constant data loaded for INR decoder: {self.constant_data.shape}")
                
                # Initialize constant_mlp immediately to avoid state_dict loading issues
                n_const = self.constant_data.shape[0]
                constant_mlp_out_dim = int(kwargs.get('constant_mlp_out_dim', 32))
                print(f"Initializing constant encoder MLP: {n_const} -> 64 -> 64 -> {constant_mlp_out_dim}")
                from modules.inr import MLP
                self.inr_dec.constant_mlp = MLP(n_const, constant_mlp_out_dim, [64, 64])
                self.inr_dec.constant_dim = n_const
            else:
                print("Warning: Constant data could not be loaded, INR decoder will work without it")

    def forward(self, x_raw, output_size=None, aft_seq_length=None, 
                input_time_of_day=None, input_time_of_year=None, 
                output_time_of_day=None, output_time_of_year=None):
        B, T, C, H, W = x_raw.shape
        
        # Add time information to input as additional channels if time encoding is enabled
        if getattr(self, 'use_time_encoding', False) or (getattr(self, 'inr_dec', None) is not None and getattr(self.inr_dec, 'use_time_encoding', False)):
            if input_time_of_day is not None and input_time_of_year is not None:
                # Encode time information: (B, T) -> (B, T, 4)
                from modules.inr import encode_time
                
                # Encode time features for each timestep
                time_features = encode_time(input_time_of_day, input_time_of_year)  # (B, T, 4)
                
                # Broadcast to spatial dimensions: (B, T, 4, H, W)
                time_features = time_features.view(B, T, 4, 1, 1).expand(B, T, 4, H, W)
                
                # Concatenate with input: (B, T, C+4, H, W)
                x_raw = torch.cat([x_raw, time_features], dim=2)
                C = C + 4  # Update channel count
        
        # Important: self.dec or self.inr_dec are already initialized with out_C
        # but we need to know the output channel count for reshape
        # 0. Dynamic Constant Data Interpolation (Inference-ready)
        if self.constant_data is not None:
            B_in, T_in, C_in, H_in, W_in = x_raw.shape
            H_c, W_c = self.constant_data.shape[-2:]
            if (H_in, W_in) != (H_c, W_c):
                from dataloader import load_constant_data
                # Reload/Re-interpolate to match current input resolution
                # This handles high-res inference correctly
                new_const = load_constant_data(self.constant_path, target_resolution=(H_in, W_in))
                if new_const is not None:
                    self.constant_data = new_const.to(x_raw.device)
                
        if self.inr_dec is not None:
            out_C = self.inr_dec.imnet.net[-1].out_features
        else:
            out_C = self.dec.readout.out_channels
        
        x = x_raw.view(B*T, C, H, W)

        if aft_seq_length is None:
            aft_seq_length = self.args['aft_seq_length']

        idx_out = self.args['idx_out']
        if idx_out is None:
            idx_out = [(i + 1) * self.ode_dt for i in range(int(aft_seq_length))]
        if self.args['ae']:
            idx_out = [0] + idx_out
        
        # Use provided output size or default to input size
        if output_size is not None:
            H_out, W_out = output_size
        else:
            H_out, W_out = H, W
            
        # Use provided aft_seq_length or default from args

        embed, skip = self.enc(x)
        _, C_, H_, W_ = embed.shape
        # use encoder's reduced channels as z
        C_small = embed.shape[1]
        z = embed.view(B, T, C_small, H_, W_)
        # Align runtime T with construction-time T to avoid channel mismatches
        if T != self.init_T:
            if T < self.init_T:
                # pad by repeating the last frame
                pad_n = self.init_T - T
                pad_tail = z[:, -1:].repeat(1, pad_n, 1, 1, 1)
                z = torch.cat([z, pad_tail], dim=1)
            else:
                # truncate extra frames
                z = z[:, :self.init_T]
            T = self.init_T
        hid = self.hid(z)
        hid = hid.reshape(B*T, C_small, H_, W_)

        kl = None
        if getattr(self, 'vae', False) and (self.args.get('return_kl', False) or self.args.get('vae', False)):
            # Compute mean and log-variance, then reparameterize
            # Heads are constructed in __init__ and move with model.to(device)
            mu = self.mu_head(hid)
            logvar = self.logvar_head(hid)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            hid_sampled = mu + eps * std
            # KL divergence per sample, averaged over batch*time
            kl_map = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            # sum over channel and spatial dims, mean over batch*time
            kl = kl_map.view(B*T, -1).sum(dim=1).mean()
            dec_in = hid_sampled    
        else:
            dec_in = hid
 
        if self.use_neuralode:
            # Predict next pred_steps frames given the last latent as initial condition
            z_btchw = dec_in.view(B, T, C_small, H_, W_)
            z0 = z_btchw[:, -1]
            z_future = self.latent_ode(z0, idx_out=idx_out)  # (B, pred_steps, C_small, H_, W_)
            T_out = len(idx_out)
            dec_seq = z_future.reshape(B*T_out, C_small, H_, W_)
        else:
            dec_seq = dec_in
            T_out = T

        if self.inr_dec is None:
            Y = self.dec(dec_seq, skip)
            Y = Y.reshape(B, T_out, -1, H_out, W_out)
        else:
            Hp, Wp = H_, W_
            # Auto-adjust chunk size based on output size to prevent memory issues
            total_pixels = H_out * W_out
            # For extremely large outputs, process in spatial patches
            chunk_size = self.args.get('inr_chunk', None)
            if total_pixels > 4000000:  # > 4M pixels (e.g., 2048x2048)
                print(f"Very large output detected, processing in spatial patches...")
                
                print(f"Output size: {H_out}x{W_out} ({total_pixels} pixels), using chunk size: {chunk_size}")
                
                # Prepare time info for large output processing
                if self.inr_dec.use_time_encoding:
                    if output_time_of_day is not None:
                        if output_time_of_day.dim() == 1:
                            time_of_day_expanded = output_time_of_day.unsqueeze(1).expand(B, T_out).reshape(B*T_out)
                        else:
                            time_of_day_expanded = output_time_of_day.reshape(B*T_out)
                    else:
                        time_of_day_expanded = None
                    
                    if output_time_of_year is not None:
                        if output_time_of_year.dim() == 1:
                            time_of_year_expanded = output_time_of_year.unsqueeze(1).expand(B, T_out).reshape(B*T_out)
                        else:
                            time_of_year_expanded = output_time_of_year.reshape(B*T_out)
                    else:
                        time_of_year_expanded = None
                else:
                    time_of_day_expanded = None
                    time_of_year_expanded = None
                
                # org_res is the original lat resolution (H dimension)
                org_res = H
                
                out = self._process_large_output(dec_seq, H_out, W_out, chunk_size, B, T_out,
                                                 time_of_day_expanded, time_of_year_expanded, org_res=org_res)
            else:
                # Prepare time info for INR decoder if using time encoding
                # Expand time info for each timestep in T_out
                if self.inr_dec.use_time_encoding:
                    if output_time_of_day is not None:
                        # output_time_of_day: (B, T_out) or (B,) -> expand to (B*T_out,)
                        if output_time_of_day.dim() == 1:
                            time_of_day_expanded = output_time_of_day.unsqueeze(1).expand(B, T_out).reshape(B*T_out)
                        else:
                            time_of_day_expanded = output_time_of_day.reshape(B*T_out)
                    else:
                        time_of_day_expanded = None
                    
                    if output_time_of_year is not None:
                        # output_time_of_year: (B, T_out) or (B,) -> expand to (B*T_out,)
                        if output_time_of_year.dim() == 1:
                            time_of_year_expanded = output_time_of_year.unsqueeze(1).expand(B, T_out).reshape(B*T_out)
                        else:
                            time_of_year_expanded = output_time_of_year.reshape(B*T_out)
                    else:
                        time_of_year_expanded = None
                else:
                    time_of_day_expanded = None
                    time_of_year_expanded = None
                
                # Move constant_data to device if needed
                const_data = None
                if self.constant_data is not None:
                    const_data = self.constant_data.to(dec_seq.device)
                
                # org_res is the original lat resolution (H dimension)
                # Input resolution: H x W where W = H*2 typically
                org_res = H
                
                out = self.inr_dec(
                    dec_seq,
                    output_size=(H_out, W_out),
                    bsize=chunk_size,
                    train_mask=float(self.args['train_mask']),
                    time_of_day=time_of_day_expanded,
                    time_of_year=time_of_year_expanded,
                    constant_data=const_data,
                    org_res=org_res
                )
            if isinstance(out, dict):
                # out: {'pred': (N,C,H,W), 'mask': (N,1,H,W)} with N=B*T_out
                out['B'] = B
                out['T_out'] = T_out
                if kl is None:
                    return out
                else:
                    return out, kl
            Y = out.view(B, T_out, -1, H_out, W_out)
        if kl is None:
            return Y
        else:
            return Y, kl

    def _process_large_output(self, dec_seq, H_out, W_out, chunk_size, B, T_out, 
                             time_of_day=None, time_of_year=None, org_res=None):
        """Process very large outputs by dividing into spatial patches."""
        N, C = dec_seq.shape[0], dec_seq.shape[1]
        
        # Divide into overlapping patches to avoid boundary artifacts
        patch_size = 512  # Process 512x512 patches
        overlap = 64      # 64 pixel overlap
        
        patches_h = (H_out + patch_size - 1) // patch_size
        patches_w = (W_out + patch_size - 1) // patch_size
        
        print(f"Processing {patches_h}x{patches_w} patches of size {patch_size}x{patch_size}")
        
        # Initialize output tensor
        output = torch.zeros(B * T_out, C, H_out, W_out, device=dec_seq.device, dtype=dec_seq.dtype)
        weight = torch.zeros(H_out, W_out, device=dec_seq.device, dtype=dec_seq.dtype)
        
        for i in range(patches_h):
            for j in range(patches_w):
                # Calculate patch boundaries
                h_start = i * (patch_size - overlap)
                w_start = j * (patch_size - overlap)
                h_end = min(h_start + patch_size, H_out)
                w_end = min(w_start + patch_size, W_out)
                
                # Adjust for last patches
                h_start = max(0, h_end - patch_size)
                w_start = max(0, w_end - patch_size)
                
                patch_h = h_end - h_start
                patch_w = w_end - w_start
                
                # Process this patch
                # Move constant_data to device if needed
                const_data = None
                if self.constant_data is not None:
                    const_data = self.constant_data.to(dec_seq.device)
                
                patch_out = self.inr_dec(
                    dec_seq,
                    output_size=(patch_h, patch_w),
                    bsize=chunk_size,
                    train_mask=float(self.args['train_mask']),
                    time_of_day=time_of_day,
                    time_of_year=time_of_year,
                    constant_data=const_data,
                    org_res=org_res
                )
                
                if isinstance(patch_out, dict):
                    patch_pred = patch_out['pred']
                else:
                    patch_pred = patch_out
                
                # Place patch in output
                output[:, :, h_start:h_end, w_start:w_end] += patch_pred
                weight[h_start:h_end, w_start:w_end] += 1.0
        
        # Normalize by weight to handle overlapping regions
        output = output / weight.unsqueeze(0).unsqueeze(0)
        
        return output


def sampling_generator(N, reverse=False):
    samplings = [False, True] * (N // 2)
    if reverse: return list(reversed(samplings[:N]))
    else: return samplings[:N]


class Encoder(nn.Module):
    """3D Encoder for SimVP"""

    def __init__(self, C_in, C_hid, N_S, spatio_kernel, act_inplace=True, C_out_last=None):
        samplings = sampling_generator(N_S)
        super(Encoder, self).__init__()
        layers = [ConvSC(C_in, C_hid, spatio_kernel, downsampling=samplings[0],
                         act_inplace=act_inplace)]
        for s in samplings[1:-1]:
            layers.append(ConvSC(C_hid, C_hid, spatio_kernel, downsampling=s,
                                 act_inplace=act_inplace))
        last_out = C_hid if (C_out_last is None) else C_out_last
        layers.append(ConvSC(C_hid, last_out, spatio_kernel, downsampling=samplings[-1],
                             act_inplace=act_inplace))
        self.enc = nn.Sequential(*layers)

    def forward(self, x):  # B*4, 3, 128, 128
        enc1 = self.enc[0](x)
        latent = enc1
        for i in range(1, len(self.enc)):
            latent = self.enc[i](latent)
        return latent, enc1


class Decoder(nn.Module):
    """3D Decoder for SimVP"""

    def __init__(self, C_hid_small, C_out, N_S, spatio_kernel, act_inplace=True, C_hid_skip=None):
        samplings = sampling_generator(N_S, reverse=True)
        super(Decoder, self).__init__()
        self.proj_skip = None
        if C_hid_skip is not None and C_hid_skip != C_hid_small:
            self.proj_skip = nn.Conv2d(C_hid_skip, C_hid_small, kernel_size=1, stride=1, padding=0)
        self.dec = nn.Sequential(
            *[ConvSC(C_hid_small, C_hid_small, spatio_kernel, upsampling=s,
                     act_inplace=act_inplace) for s in samplings[:-1]],
              ConvSC(C_hid_small, C_hid_small, spatio_kernel, upsampling=samplings[-1],
                     act_inplace=act_inplace)
        )
        self.readout = nn.Conv2d(C_hid_small, C_out, 1)

    def forward(self, hid, enc1=None):
        for i in range(0, len(self.dec)-1):
            hid = self.dec[i](hid)
        if enc1 is not None and self.proj_skip is not None:
            enc1 = self.proj_skip(enc1)
        Y = self.dec[-1](hid + enc1) if enc1 is not None else self.dec[-1](hid)
        Y = self.readout(Y)
        return Y


class MidIncepNet(nn.Module):
    """The hidden Translator of IncepNet for SimVPv1"""

    def __init__(self, channel_in, channel_hid, N2, incep_ker=[3,5,7,11], groups=8, **kwargs):
        super(MidIncepNet, self).__init__()
        assert N2 >= 2 and len(incep_ker) > 1
        self.N2 = N2
        enc_layers = [gInception_ST(
            channel_in, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups)]
        for i in range(1,N2-1):
            enc_layers.append(
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        enc_layers.append(
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        dec_layers = [
                gInception_ST(channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups)]
        for i in range(1,N2-1):
            dec_layers.append(
                gInception_ST(2*channel_hid, channel_hid//2, channel_hid,
                              incep_ker=incep_ker, groups=groups))
        dec_layers.append(
                gInception_ST(2*channel_hid, channel_hid//2, channel_in,
                              incep_ker=incep_ker, groups=groups))

        self.enc = nn.Sequential(*enc_layers)
        self.dec = nn.Sequential(*dec_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)

        # encoder
        skips = []
        z = x
        for i in range(self.N2):
            z = self.enc[i](z)
            if i < self.N2-1:
                skips.append(z)
        # decoder
        z = self.dec[0](z)
        for i in range(1,self.N2):
            z = self.dec[i](torch.cat([z, skips[-i]], dim=1) )

        y = z.reshape(B, T, C, H, W)
        return y


class MetaBlock(nn.Module):
    """The hidden Translator of MetaFormer for SimVP"""

    def __init__(self, in_channels, out_channels, input_resolution=None, model_type=None,
                 mlp_ratio=8., drop=0.0, drop_path=0.0, layer_i=0):
        super(MetaBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        model_type = model_type.lower() if model_type is not None else 'gsta'

        if model_type == 'gsta':
            self.block = GASubBlock(
                in_channels, kernel_size=21, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        elif model_type == 'convmixer':
            self.block = ConvMixerSubBlock(in_channels, kernel_size=11, activation=nn.GELU)
        elif model_type == 'convnext':
            self.block = ConvNeXtSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'hornet':
            self.block = HorNetSubBlock(in_channels, mlp_ratio=mlp_ratio, drop_path=drop_path)
        elif model_type in ['mlp', 'mlpmixer']:
            self.block = MLPMixerSubBlock(
                in_channels, input_resolution, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type in ['moga', 'moganet']:
            self.block = MogaSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop_rate=drop, drop_path_rate=drop_path)
        elif model_type == 'poolformer':
            self.block = PoolFormerSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'swin':
            self.block = SwinSubBlock(
                in_channels, input_resolution, layer_i=layer_i, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path)
        elif model_type == 'uniformer':
            block_type = 'MHSA' if in_channels == out_channels and layer_i > 0 else 'Conv'
            self.block = UniformerSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop,
                drop_path=drop_path, block_type=block_type)
        elif model_type == 'van':
            self.block = VANSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        elif model_type == 'vit':
            self.block = ViTSubBlock(
                in_channels, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        elif model_type == 'tau':
            self.block = TAUSubBlock(
                in_channels, kernel_size=21, mlp_ratio=mlp_ratio,
                drop=drop, drop_path=drop_path, act_layer=nn.GELU)
        else:
            assert False and "Invalid model_type in SimVP"

        if in_channels != out_channels:
            self.reduction = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        z = self.block(x)
        return z if self.in_channels == self.out_channels else self.reduction(z)


class MidMetaNet(nn.Module):
    """The hidden Translator of MetaFormer for SimVP"""

    def __init__(self, channel_in, channel_hid, N2,
                 input_resolution=None, model_type=None,
                 mlp_ratio=4., drop=0.0, drop_path=0.1):
        super(MidMetaNet, self).__init__()
        assert N2 >= 2 and mlp_ratio > 1
        self.N2 = N2
        dpr = [  # stochastic depth decay rule
            x.item() for x in torch.linspace(1e-2, drop_path, self.N2)]

        # downsample
        enc_layers = [MetaBlock(
            channel_in, channel_hid, input_resolution, model_type,
            mlp_ratio, drop, drop_path=dpr[0], layer_i=0)]
        # middle layers
        for i in range(1, N2-1):
            enc_layers.append(MetaBlock(
                channel_hid, channel_hid, input_resolution, model_type,
                mlp_ratio, drop, drop_path=dpr[i], layer_i=i))
        # upsample
        enc_layers.append(MetaBlock(
            channel_hid, channel_in, input_resolution, model_type,
            mlp_ratio, drop, drop_path=drop_path, layer_i=N2-1))
        self.enc = nn.Sequential(*enc_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)

        z = x
        for i in range(self.N2):
            z = self.enc[i](z)

        y = z.reshape(B, T, C, H, W)
        return y
