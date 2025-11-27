import argparse
import os
import os.path as osp
from typing import Optional

import numpy as np
import torch

from exp import BaseExperiment


def parse_args():
    parser = argparse.ArgumentParser(description='Dump predictions from checkpoint')
    parser.add_argument('--ex_name', '-ex', required=True, type=str, help='Experiment name under work_dirs')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint (defaults to best.ckpt under work_dirs/ex_name)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run on (cuda/cpu)')
    parser.add_argument('--index', '-i', type=int, default=0, help='Batch index to dump')
    parser.add_argument('--data_root', type=str, default=None, help='Override data_root for dataset (e.g., single .nc file)')
    # parser.add_argument('--high_res', action='store_true', default=False, help='Use high resolution inference with INR decoder')
    parser.add_argument('--output_size', nargs=2, type=int, default=None, help='Output resolution for high-res inference [H, W]')
    parser.add_argument('--aft_seq_length', type=int, default=None, help='Number of future frames to predict')
    parser.add_argument('--train_mask', type=float, default=1.0, help='Fraction of coordinates to use (1.0 = full resolution)')
    parser.add_argument('--time_interval', type=float, default=None, help='Time interval in hours (default: 6)')
    parser.add_argument('--batch_size', type=int, default=1, help='Training batch size')
    parser.add_argument('--val_batch_size', type=int, default=1, help='Validation batch size')
    parser.add_argument('--gpus', nargs='+', default=[0], type=int)
    parser.add_argument('--use_time_encoding', action='store_true', default=None, help='Use time encoding (auto-detect from checkpoint if not specified)')
    return parser.parse_args()


@torch.no_grad()
def main():
    cli_args = parse_args()

    # Load checkpoint to get saved hyperparameters
    if cli_args.ckpt_path is None:
        # Try best.ckpt first, then last.ckpt
        best_ckpt = osp.join('work_dirs', cli_args.ex_name, 'checkpoints', 'best.ckpt')
        last_ckpt = osp.join('work_dirs', cli_args.ex_name, 'checkpoints', 'last.ckpt')
        if osp.exists(best_ckpt):
            ckpt_path = best_ckpt
        elif osp.exists(last_ckpt):
            ckpt_path = last_ckpt
        else:
            ckpt_path = cli_args.ex_name
    else:
        ckpt_path = cli_args.ckpt_path
    
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    
    # Load saved hyperparameters from checkpoint
    if 'hyper_parameters' in checkpoint:
        saved_hparams = checkpoint['hyper_parameters']
        print(f"Loaded hyperparameters from checkpoint: {list(saved_hparams.keys())}")
        
        # Create args object from saved hyperparameters
        class Args:
            def __init__(self, hparams):
                for key, value in hparams.items():
                    setattr(self, key, value)
        
        args = Args(saved_hparams)
        
        # Set missing required fields with defaults

        if not hasattr(args, 'time_interval') or args.time_interval is None:
            args.time_interval = cli_args.time_interval if cli_args.time_interval is not None else args.time_interval
        # if not hasattr(args, 'coord_encoding') or args.coord_encoding is None:
        #     args.coord_encoding = 'hashgrid'  # Default coordinate encoding
        # if not hasattr(args, 'encode_rel_coords') or args.encode_rel_coords is None:
        #     args.encode_rel_coords = True  # Default relative coordinates
        # if not hasattr(args, 'hash_num_levels') or args.hash_num_levels is None:
        #     args.hash_num_levels = 16  # Default hash grid levels
        # if not hasattr(args, 'hash_features_per_level') or args.hash_features_per_level is None:
        #     args.hash_features_per_level = 2  # Default features per level
        # if not hasattr(args, 'hash_log2_hashmap_size') or args.hash_log2_hashmap_size is None:
        #     args.hash_log2_hashmap_size = 19  # Default hashmap size
        # if not hasattr(args, 'hash_base_resolution') or args.hash_base_resolution is None:
        #     args.hash_base_resolution = 16  # Default base resolution
        # if not hasattr(args, 'hash_per_level_scale') or args.hash_per_level_scale is None:
        #     args.hash_per_level_scale = 1.447  # Default per-level scale
        if not hasattr(args, 'inr_chunk') or args.inr_chunk is None:
            args.inr_chunk = 10000  # Default chunk size
        if not hasattr(args, 'train_mask') or args.train_mask is None:
            args.train_mask = 1.0  # Default full resolution
        # if not hasattr(args, 'pred_beta') or args.pred_beta is None:
        #     args.pred_beta = 1.0  # Default prediction loss weight
        
        # Handle use_time_encoding
        if not hasattr(args, 'use_time_encoding'):
            args.use_time_encoding = False  # Default to False if not in checkpoint
            print("Warning: use_time_encoding not found in checkpoint, defaulting to False")
        
        # Override with CLI arguments if provided
        for attr in vars(cli_args):
            if getattr(cli_args, attr) is not None:
                setattr(args, attr, getattr(cli_args, attr))

        args.prefetch_all = False 
            
        # Set CLI-specific attributes
        # args.high_res = cli_args.high_res
        args.output_size = cli_args.output_size
        args.aft_seq_length = cli_args.aft_seq_length if cli_args.aft_seq_length is not None else args.aft_seq_length
        args.train_mask = cli_args.train_mask
        args.time_interval = cli_args.time_interval if cli_args.time_interval is not None else args.time_interval
        args.constant_data_path = "/hub_data2/seunghun/constant_0.25.grib"
        
        print(f"Using time_interval: {args.time_interval}")
        print(f"Using use_time_encoding: {args.use_time_encoding}")
            
    else:
        print("Error: No hyperparameters found in checkpoint!")
        return

    # Force time ranges to match single-year NetCDF if needed
    args.train_time = ['2015', '2015']
    args.val_time = ['2016', '2015']
    args.test_time = ['2017', '2017']
    if "0p25" in args.data_root:
        args.train_time = ['2017-01-01T00', '2017-01-10T06']
        args.val_time = ['2017-01-01T00', '2017-01-10T06']
        args.test_time = ['2017-01-01T00', '2017-01-10T06']
    
    # Set test mode
    args.test = True

    exp = BaseExperiment(args)

    # Device
    device = torch.device(args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
    exp.method.to(device)

    # Load model state (use the same checkpoint path as before)
    # try:
    state = torch.load(ckpt_path, map_location=device)
    # Remove constant_buffer from state_dict if present (allows resolution changes)
    if 'model.constant_buffer' in state['state_dict']:
        print("Removing constant_buffer from checkpoint (will be reloaded at current resolution)")
        del state['state_dict']['model.constant_buffer']
    exp.method.load_state_dict(state['state_dict'], strict=False)
    print("Model loaded successfully")
    # except Exception as e:
    #     print(f"Warning: Could not load checkpoint due to architecture mismatch: {e}")
    #     print("Using randomly initialized model for testing")

    # One batch from test loader
    with torch.no_grad():
        for loader, split in [(exp.data.test_loader, 'test'), (exp.data.train_loader, 'train')]:
            print(f"mean,std {loader.dataset.norm_stats['t2m']}")
            batch = next(iter(loader))
            bx = batch[0]  # First element is input data
            by = batch[1]  # Second element is target data
            
            # Extract time information if available (for time encoding)
            time_info = None
            if len(batch) > 2:
                time_info = batch[2]  # Time information tuple
                print(f"Time info available: {len(time_info)} elements")
            
            bx = bx.to(device, non_blocking=True)

            # Forward with optional output size and aft_seq_length
            print(f"Inference: output_size={args.output_size}, aft_seq_length={args.aft_seq_length}")
            
            # Pass time information to model if available and time encoding is enabled
            if time_info is not None and args.use_time_encoding:
                input_time_of_day, input_time_of_year, output_time_of_day, output_time_of_year = time_info
                input_time_of_day = input_time_of_day.to(device)
                input_time_of_year = input_time_of_year.to(device)
                output_time_of_day = output_time_of_day.to(device)
                output_time_of_year = output_time_of_year.to(device)
                
                print(f"Using time encoding: input_time_of_day shape: {input_time_of_day.shape}")
                out = exp.method.model(
                    bx, 
                    output_size=args.output_size, 
                    aft_seq_length=args.aft_seq_length,
                    input_time_of_day=input_time_of_day,
                    input_time_of_year=input_time_of_year,
                    output_time_of_day=output_time_of_day,
                    output_time_of_year=output_time_of_year
                )
            else:
                print(f"Time encoding disabled or time info not available")
                out = exp.method.model(bx, output_size=args.output_size, aft_seq_length=args.aft_seq_length)
            
            preds = out[0] if isinstance(out, tuple) else out

            # Save
            save_dir = osp.join(osp.dirname(osp.dirname(ckpt_path)), 'saved')
            os.makedirs(save_dir, exist_ok=True)
            
            # Save inputs
            np.save(osp.join(save_dir, split+'_inputs.npy'), bx.detach().cpu().numpy())
            
            # Save ground-truth future frames for prediction visualization
            np.save(osp.join(save_dir, split+'_trues.npy'), by.detach().cpu().numpy())
            
            # Save predictions
            
            if isinstance(preds, dict):
                # Handle masked output
                pred_array = preds['pred'].detach().cpu().numpy()
                np.save(osp.join(save_dir, split+'_preds'+('_highres' if args.output_size is not None else '')+'.npy'), pred_array)
                if 'mask' in preds:
                    np.save(osp.join(save_dir, split+'_mask.npy'), preds['mask'].detach().cpu().numpy())
            else:
                np.save(osp.join(save_dir, split+'_preds'+('_highres' if preds.shape[-2:] != bx.shape[-2:] else '')+'.npy'), preds.detach().cpu().numpy())
            
            print(f'Saved to {save_dir}: {split}_inputs.npy, {split}_trues.npy, {split}_preds{"_highres" if preds.shape[-2:] != bx.shape[-2:] else ""}.npy')
            print(f'Input shape: {bx.shape}, Ground-truth shape: {by.shape}, Prediction shape: {preds.shape if not isinstance(preds, dict) else preds["pred"].shape}')
        

if __name__ == '__main__':
    main()


