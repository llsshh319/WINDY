import numpy as np
import torch
import os.path as osp
from parser import create_parser
from exp import BaseExperiment
from utils.utils import get_dist_info
from dataloader import get_dataset
import xarray as xr


def calculate_wrmse(pred, true, cos_lats=None):
    """
    Calculate Weighted Root Mean Squared Error (WRMSE).
    
    Args:
        pred: (N, T, C, H, W) prediction (denormalized)
        true: (N, T, C, H, W) ground truth (denormalized)
        cos_lats: (H,) cosine of latitudes for weighting, if None uses uniform weights
    
    Returns:
        wrmse: (T,) WRMSE for each rollout timestep
    """
    pred = np.array(pred)
    true = np.array(true)
    
    # pred, true: (N, T, C, H, W)
    N, T, C, H, W = pred.shape
    
    # Prepare weights
    if cos_lats is None:
        # Uniform weights
        weights = np.ones((H, 1), dtype=np.float32)
    else:
        weights = np.array(cos_lats, dtype=np.float32)
        if weights.ndim == 1:
            weights = weights[:, None]  # (H, 1)
        weights = weights / weights.mean()  # Normalize
    
    # Calculate WRMSE for each rollout timestep
    wrmse_list = []
    for t in range(T):
        pred_t = pred[:, t]  # (N, C, H, W)
        true_t = true[:, t]  # (N, C, H, W)
        
        # Squared error: (N, C, H, W)
        se = (pred_t - true_t) ** 2
        
        # Weighted mean: multiply by weights, mean over spatial dims, then over batch
        # (N, C, H, W) * (1, 1, H, 1) -> (N, C, H, W)
        weighted_se = se * weights[None, None, :, :]  # (N, C, H, W)
        weighted_se = np.mean(weighted_se, axis=(2, 3))  # (N, C)
        
        # Mean over batch, sum over channels, take square root
        wrmse_t = np.sqrt(np.mean(weighted_se, axis=0).sum())  # scalar
        wrmse_list.append(wrmse_t)
    
    return np.array(wrmse_list)


def get_cos_lats(data_root, data_split='1_40625'):
    """Get cosine of latitudes from dataset."""
    try:
        # Try to load from a sample file
        variable_lst = ["u_component_of_wind", "v_component_of_wind", "temperature", 
                       "specific_humidity", "geopotential", "2m_temperature", 
                       "10m_u_component_of_wind", "10m_v_component_of_wind"]
        from glob import glob
        file_list = []
        for variable in variable_lst:
            file_list.extend(glob(f"{data_root}/{variable}/*"))
        
        if len(file_list) > 0:
            # Try netcdf4 first, then cfgrib
            try:
                ds = xr.open_dataset(file_list[0], engine="netcdf4")
            except:
                try:
                    ds = xr.open_dataset(file_list[0], engine="cfgrib")
                except:
                    ds = xr.open_dataset(file_list[0])
            
            if 'latitude' in ds.coords:
                lats = ds['latitude'].values
            elif 'lat' in ds.coords:
                lats = ds['lat'].values
            else:
                print("Warning: Could not find latitude coordinate, using uniform weights")
                return None
            
            # Convert to radians and compute cosine
            cos_lats = np.cos(np.deg2rad(lats))
            print(f"Loaded latitude weights: shape {cos_lats.shape}")
            return cos_lats
    except Exception as e:
        print(f"Warning: Could not load latitude data: {e}, using uniform weights")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    args = create_parser().parse_args()
    
    # Set test time to 2018
    args.test_time = ['2018', '2018']
    args.test = True
    
    print('>'*35 + ' Testing on 2018 data ' + '<'*35)
    
    # Create experiment
    exp = BaseExperiment(args)
    rank, _ = get_dist_info()
    
    # Get device
    device = torch.device(args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
    exp.method.to(device)
    
    # Load checkpoint
    if args.ckpt_path:
        ckpt_path = args.ckpt_path
    else:
        ckpt_path = osp.join(exp.save_dir, 'checkpoints', 'best.ckpt')
    
    if osp.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device)
        # Remove constant_buffer if present
        if 'model.constant_buffer' in state['state_dict']:
            del state['state_dict']['model.constant_buffer']
        exp.method.load_state_dict(state['state_dict'], strict=False)
        print("Model loaded successfully")
    else:
        print(f"Warning: Checkpoint not found at {ckpt_path}, using current model state")
    
    # Get cosine latitudes for weighting
    cos_lats = get_cos_lats(args.data_root, args.dataname.split('_')[-1] if '_' in args.dataname else '1_40625')
    
    # Run inference and collect results
    exp.method.eval()
    exp.method.test_outputs = []
    
    print("\nRunning inference on test set...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(exp.data.test_loader):
            if len(batch) == 3:
                batch_x, batch_y, time_info = batch
                input_tod, input_toy, output_tod, output_toy = time_info
            else:
                batch_x, batch_y = batch
                input_tod, input_toy, output_tod, output_toy = None, None, None, None
            
            # Move to device
            batch_x = batch_x.to(device)
            if input_tod is not None:
                input_tod = input_tod.to(device)
                input_toy = input_toy.to(device)
                output_tod = output_tod.to(device)
                output_toy = output_toy.to(device)
            
            pred = exp.method.model(
                batch_x,
                input_time_of_day=input_tod,
                input_time_of_year=input_toy,
                output_time_of_day=output_tod,
                output_time_of_year=output_toy
            )
            
            # Denormalize if needed
            test_mean = exp.data.test_mean if hasattr(exp.data, 'test_mean') else None
            test_std = exp.data.test_std if hasattr(exp.data, 'test_std') else None
            if test_mean is None or test_std is None:
                # Try from method hparams
                test_mean = getattr(exp.method.hparams, 'test_mean', None)
                test_std = getattr(exp.method.hparams, 'test_std', None)
            
            if test_mean is not None and test_std is not None:
                # Convert to numpy if needed
                if isinstance(test_mean, torch.Tensor):
                    test_mean = test_mean.cpu().numpy()
                if isinstance(test_std, torch.Tensor):
                    test_std = test_std.cpu().numpy()
                
                # Denormalize: pred and batch_y are normalized, need to denormalize
                pred = pred * test_std + test_mean
                batch_y = batch_y * test_std + test_mean
            
            outputs = {
                'inputs': batch_x.cpu().numpy(),
                'preds': pred.detach().cpu().numpy(),
                'trues': batch_y.cpu().numpy()
            }
            exp.method.test_outputs.append(outputs)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {batch_idx + 1} batches...")
    
    # Concatenate all results
    print("\nCalculating WRMSE for each rollout step...")
    all_preds = np.concatenate([batch['preds'] for batch in exp.method.test_outputs], axis=0)
    all_trues = np.concatenate([batch['trues'] for batch in exp.method.test_outputs], axis=0)
    
    # Calculate WRMSE for each rollout timestep
    # all_preds: (N, T, C, H, W)
    N, T, C, H, W = all_preds.shape
    
    print(f"\nResults for {N} samples, {T} rollout steps:")
    print("=" * 70)
    print(f"{'Rollout Step':<15} {'WRMSE':<20} {'Cumulative Mean':<20}")
    print("=" * 70)
    
    rollout_wrmse = calculate_wrmse(all_preds, all_trues, cos_lats)
    
    for t in range(T):
        cumulative_mean = np.mean(rollout_wrmse[:t+1])
        print(f"{t+1:<15} {rollout_wrmse[t]:<20.6f} {cumulative_mean:<20.6f}")
    
    print("=" * 70)
    print(f"\nOverall mean WRMSE across all rollouts: {np.mean(rollout_wrmse):.6f}")
    print(f"Final rollout step WRMSE: {rollout_wrmse[-1]:.6f}")
    print(f"First rollout step WRMSE: {rollout_wrmse[0]:.6f}")

