import h5py
import os
import numpy as np
from glob import glob
from tqdm import tqdm

src_root = '/hub_data3/seunghun'
dst_file = '/hub_data1/seunghun/packed_era5_1000ev.h5'
num_steps = 1000

level_vars = ["u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "geopotential"]
single_vars = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
all_vars = level_vars + single_vars

# Short names mapping
long_to_short = {
    "u_component_of_wind": "u", "v_component_of_wind": "v", "temperature": "t",
    "specific_humidity": "q", "geopotential": "z", "2m_temperature": "t2m",
    "10m_u_component_of_wind": "u10", "10m_v_component_of_wind": "v10"
}

# We need to know which 13 levels. In dataloader.py it was hardcoded or passed.
# levels = ['50', '100', '150', '200', '250', '300', '400', '500', '600', '700', '850', '925', '1000']
# But let's just take first 13 if they exist or check one file.
sample_path = glob(os.path.join(src_root, level_vars[0], "*2015*"))[0]
with h5py.File(sample_path, 'r') as f:
    L_all = f['level'].shape[0]
    H, W = f['u'].shape[-2:]
    # If file has more than 13 levels, we take first 13 to match OpenSTL
    l_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] # Standard ERA5-13

total_channels = len(level_vars) * 13 + len(single_vars)
print(f"Creating packed file {dst_file} with shape ({num_steps}, {total_channels}, {H}, {W})...")

with h5py.File(dst_file, 'w') as f_dst:
    # Create main dataset
    # We use float32 to save transformation time during loading
    ds = f_dst.create_dataset('data', (num_steps, total_channels, H, W), dtype='float32', chunks=(1, total_channels, H, W))
    
    # Store variable order and metadata
    f_dst.attrs['level_vars'] = level_vars
    f_dst.attrs['single_vars'] = single_vars
    
    c_ptr = 0
    
    # Load and pack level variables
    for var in all_vars:
        is_level = var in level_vars
        f_src_path = glob(os.path.join(src_root, var, "*2015*"))[0]
        s_name = long_to_short[var]
        
        print(f"Packing {var}...")
        with h5py.File(f_src_path, 'r') as f_src:
            data_raw = f_src[s_name][:num_steps].astype(np.float32)
            
            # Apply fixed linear transform (from file attrs) to store normalized-ready data
            scale = f_src[s_name].attrs.get('scale_factor', 1.0)
            offset = f_src[s_name].attrs.get('add_offset', 0.0)
            if isinstance(scale, np.ndarray): scale = scale[0]
            if isinstance(offset, np.ndarray): offset = offset[0]
            
            data_normalized = data_raw * scale + offset
            
            if is_level:
                # Take the 13 levels
                if data_normalized.ndim == 4:
                    data_slice = data_normalized[:, l_indices]
                else: # (T, H, W) -> (T, 1, H, W)
                    data_slice = data_normalized[:, np.newaxis]
                
                L = data_slice.shape[1]
                ds[:, c_ptr:c_ptr+L] = data_slice
                c_ptr += L
            else:
                if data_normalized.ndim == 4:
                    data_slice = data_normalized[:, 0] # Take first level/surface
                else:
                    data_slice = data_normalized
                    
                ds[:, c_ptr] = data_slice
                c_ptr += 1

print("Packing complete.")
