# import warnings
# warnings.filterwarnings("ignore")

import random
import numpy as np
import os.path as osp
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import tqdm
import h5py
import netCDF4

from utils.utils import create_loader

import xarray as xr
from glob import glob

d2r = np.pi / 180

# Global constant data cache
_constant_data = None

def load_constant_data(constant_path="/hub_data2/seunghun/constant_0.25.grib", force_reload=False, target_resolution=None):
    """Load ALL constant variables from grib file and normalize them.
    Returns a torch tensor of shape (n_vars, H, W) with normalized constant fields.
    
    These constants are used exclusively in the INR decoder.
    The main dataloader no longer loads constants.
    
    Args:
        constant_path: Path to the constant variables grib file
        force_reload: If True, reload even if already cached
        target_resolution: If specified (H, W), resize constants to this resolution using interpolation.
                          This is useful when dumping at higher resolution than training.
    """
    global _constant_data
    # Cache key includes target resolution
    cache_key = (constant_path, target_resolution)
    if _constant_data is not None and not force_reload:
        return _constant_data
    
    try:
        ds = xr.open_dataset(constant_path, engine="cfgrib")
        
        # Check if latitude needs to be flipped (descending order)
        if 'latitude' in ds.coords:
            lat_vals = ds['latitude'].values
            if len(lat_vals) > 1 and lat_vals[0] > lat_vals[1]:
                # Latitude is descending (90 -> -90), need to flip
                # print("Flipping latitude dimension (was descending)")
                ds = ds.isel(latitude=slice(None, None, -1))
        elif 'lat' in ds.coords:
            lat_vals = ds['lat'].values
            if len(lat_vals) > 1 and lat_vals[0] > lat_vals[1]:
                print("Flipping lat dimension (was descending)")
                ds = ds.isel(lat=slice(None, None, -1))
        
        # Load ALL constant variables
        constant_vars = []
        var_names = []
        
        for var_name in ds.data_vars:
            var_data = ds[var_name].values
            if var_data.ndim == 3:  # (time, lat, lon)
                constant_vars.append(var_data[0])  # Take first time step
                var_names.append(var_name)
            elif var_data.ndim == 2:  # (lat, lon)
                constant_vars.append(var_data)
                var_names.append(var_name)
        
        if not constant_vars:
            print("Warning: No constant variables found in file")
            return None
        
        # Stack to (n_vars, H, W)
        constant_array = np.stack(constant_vars, axis=0)
        mean = np.array([6.7437744e-01, 3.7082451e+03, 3.3500338e-01])
        std = np.array([1.1743933e+00, 8.3167451e+03, 4.5905945e-01])
        normalized_array = (constant_array - mean[:,None,None])/std[:,None,None]
        # # Normalize each variable independently
        # normalized_vars = []
        # print("Normalizing constant variables:")
        # for i, (var, name) in enumerate(zip(constant_array, var_names)):
        #     mean = var.mean()
        #     std = var.std()
        #     if std > 1e-6:  # Avoid division by zero
        #         normalized = (var - mean) / std
        #     else:
        #         normalized = var - mean
        #     normalized_vars.append(normalized)
        #     print(f"  {name}: mean={mean:.4f}, std={std:.4f}, range=[{var.min():.4f}, {var.max():.4f}]")
        
        constant_tensor = torch.tensor(normalized_array, dtype=torch.float32)
        
        # Resize to target resolution if specified
        if target_resolution is not None:
            H_target, W_target = target_resolution
            H_orig, W_orig = constant_tensor.shape[1], constant_tensor.shape[2]
            if (H_target, W_target) != (H_orig, W_orig):
                print(f"Resizing constant data from {H_orig}x{W_orig} to {H_target}x{W_target}")
                # Add batch dimension for interpolate: (n_vars, H, W) -> (1, n_vars, H, W)
                constant_tensor = constant_tensor.unsqueeze(0)
                constant_tensor = F.interpolate(
                    constant_tensor, 
                    size=(H_target, W_target), 
                    mode='bilinear', 
                    align_corners=False
                )
                # Remove batch dimension: (1, n_vars, H, W) -> (n_vars, H, W)
                constant_tensor = constant_tensor.squeeze(0)
        
        _constant_data = constant_tensor
        print(f"Loaded and normalized {len(constant_vars)} constant variables for INR decoder: {var_names}")
        print(f"Constant data shape: {constant_tensor.shape}")
        return constant_tensor
    except Exception as e:
        print(f"Warning: Failed to load constant data from {constant_path}: {e}")
        import traceback
        traceback.print_exc()
        return None


def latlon2xyz(lat, lon):
    if type(lat) == torch.Tensor:
        x = -torch.cos(lat)*torch.cos(lon)
        y = -torch.cos(lat)*torch.sin(lon)
        z = torch.sin(lat)

    if type(lat) == np.ndarray:
        x = -np.cos(lat)*np.cos(lon)
        y = -np.cos(lat)*np.sin(lon)
        z = np.sin(lat)
    return x, y, z


def xyz2latlon(x, y, z):
    if type(x) == torch.Tensor:
        lat = torch.arcsin(z)
        lon = torch.atan2(-y, -x)

    if type(x) == np.ndarray:
        lat = np.arcsin(z)
        lon = np.arctan2(-y, -x)
    return lat, lon


data_map = {
    'z': 'geopotential',
    't': 'temperature',
    'tp': 'total_precipitation',
    't2m': '2m_temperature',
    'r': 'relative_humidity',
    's': 'specific_humidity',
    'q': 'specific_humidity',
    'u10': '10m_u_component_of_wind',
    'u': 'u_component_of_wind',
    'v10': '10m_v_component_of_wind',
    'v': 'v_component_of_wind',
    'tcc': 'total_cloud_cover',
    'msl': 'mean_sea_level_pressure',
    # "lsm": "constants",
    # "o": "constants",
    # "l": "constants",
}

mv_data_map = {
    **dict.fromkeys(['mv', 'mv4'], ['r', 't', 'u', 'v']),
    'mv5': ['z', 'r', 't', 'u', 'v'],
    'uv10': ['u10', 'v10'],
    'mv12': ['lsm', 'o', 't2m', 'u10', 'v10', 'l', 'z', 'u', 'v', 't', 'r', 's']
}

data_keys_map = {
    'o': 'orography',
    'l': 'lat2d',
    's': 'q',
    'msl': 'msl'
}


class WeatherBenchDataset(Dataset):
    """Wheather Bench Dataset <http://arxiv.org/abs/2002.00469>`_

    Args:
        data_root (str): Path to the dataset.
        data_name (str|list): Name(s) of the weather modality in Wheather Bench.
        training_time (list): The arrange of years for training.
        idx_in (list): The list of input indices.
        idx_out (list): The list of output indices to predict.
        step (int): Sampling step in the time dimension.
        levels (int|list|"all"): Level(s) to use.
        data_split (str): The resolution (degree) of Wheather Bench splits.
        use_augment (bool): Whether to use augmentations (defaults to False).
        prefetch_all (bool): Whether to preload all data into memory for faster access (defaults to False).
    """

    def __init__(self, data_root, data_name, training_time,
                 idx_in, idx_out, time_interval=1, levels=['50'], data_split='5_625',
                 mean=None, std=None,
                 transform_data=None, transform_labels=None, use_augment=False,
                 prefetch_all=False):
        super().__init__()
        self.data_root = data_root
        self.data_split = data_split
        self.data_name = data_name
        self.training_time = training_time
        self.idx_in = np.array(idx_in)
        self.idx_out = np.array(idx_out)
        self.time_interval = time_interval
        self.data = None
        self.mean = mean
        self.std = std
        self.transform_data = transform_data
        self.transform_labels = transform_labels
        self.use_augment = use_augment
        self.prefetch_all = prefetch_all
        
        self.data = []
        import pickle
        import os.path as osp
        # Prioritize norm_stats in data_root, then script dir, then CWD
        norm_path = osp.join(self.data_root, 'norm_stats.pkl')
        if not osp.exists(norm_path):
            norm_path = osp.join(osp.dirname(osp.abspath(__file__)), 'norm_stats.pkl')
        if not osp.exists(norm_path):
            norm_path = 'norm_stats.pkl'
            
        try:
            with open(norm_path, 'rb') as f:
                self.norm_stats = pickle.load(f)
        except Exception as e:
            print(f"Warning: Failed to load norm_stats from {norm_path}: {e}")
            # Fallback to empty dict or handle error
            self.norm_stats = {}

        if self.mean is None or (isinstance(self.mean, list) and not self.mean):
            # Try to get mean of target (first var in data_name or t2m)
            target_short = self.data_name[0] if isinstance(self.data_name, list) else self.data_name
            if target_short in self.norm_stats:
                self.mean = self.norm_stats[target_short][0]
            elif 't2m' in self.norm_stats:
                self.mean = self.norm_stats['t2m'][0]
            else:
                self.mean = 0.0
                
        if self.std is None or (isinstance(self.std, list) and not self.std):
            target_short = self.data_name[0] if isinstance(self.data_name, list) else self.data_name
            if target_short in self.norm_stats:
                self.std = self.norm_stats[target_short][1]
            elif 't2m' in self.norm_stats:
                self.std = self.norm_stats['t2m'][1]
            else:
                self.std = 1.0
        self._nc_file_cache = {}  # Cache for h5py.File objects
        self._nc_var_cache = {}   # Cache for h5py.Dataset objects
        self.long_to_short = {
            "u_component_of_wind": "u",
            "v_component_of_wind": "v",
            "temperature": "t",
            "specific_humidity": "q",
            "geopotential": "z",
            "2m_temperature": "t2m",
            "10m_u_component_of_wind": "u10",
            "10m_v_component_of_wind": "v10",
            "mean_sea_level_pressure": "msl",
            "msl": "msl"
        }

        self._load_data_xarray(levels=levels)

        # Robust valid index computation so that i+offsets stay within [0, T-1]
        if self.total_time_len > 0:
            min_offset = int(min(np.min(self.idx_in), np.min(self.idx_out)))
            max_offset = int(max(np.max(self.idx_in), np.max(self.idx_out)))
            start = 0 if min_offset >= 0 else -min_offset
            end = self.total_time_len - (max_offset if max_offset > 0 else 0)
            end = max(start, end)
            self.valid_idx = np.arange(start, end)
        else:
            self.valid_idx = np.array([], dtype=np.int64)
        
        # Pre-calculate time features
        if self.valid_idx.shape[0] > 0:
            import pandas as pd
            time_pd = pd.to_datetime(self.time_values)
            self.hour_features = time_pd.hour.values.astype(np.float32)
            self.day_features = (time_pd.dayofyear.values - 1).astype(np.float32)

            self.raw_transforms = {}
            for var in self.level_vars + self.single_vars:
                short = self.long_to_short[var] if var in self.long_to_short else var
                if short not in self.norm_stats:
                    print(f"Warning: Normalization stats for {short} not found. using (0, 1)")
                    mean, std = 0.0, 1.0
                else:
                    mean, std = self.norm_stats[short]
                
                sample_file = self.var_files[var][self.years[0]]
                if sample_file.endswith('.grib'):
                    # MSL is usually the only GRIB here, and it's already in norm_stats or calculated
                    # Just sets a dummy transform as we handle MSL separately in _get_vars_sequences
                    self.raw_transforms[var] = {'scale': 1.0, 'offset': 0.0}
                    continue

                with h5py.File(sample_file, 'r') as f:
                    v = f[short if short in f else var]
                    sf = v.attrs.get('scale_factor', 1.0)
                    ao = v.attrs.get('add_offset', 0.0)
                    if isinstance(sf, np.ndarray): sf = sf[0]
                    if isinstance(ao, np.ndarray): ao = ao[0]
                
                self.raw_transforms[var] = {'scale': sf / std, 'offset': (ao - mean) / std}

            self.norm_level_scale = np.array([self.raw_transforms[v]['scale'] for v in self.level_vars], dtype=np.float32)[:, None, None, None, None]
            self.norm_level_offset = np.array([self.raw_transforms[v]['offset'] for v in self.level_vars], dtype=np.float32)[:, None, None, None, None]
            self.norm_single_scale = np.array([self.raw_transforms[v]['scale'] for v in self.single_vars], dtype=np.float32)[:, None, None, None]
            self.norm_single_offset = np.array([self.raw_transforms[v]['offset'] for v in self.single_vars], dtype=np.float32)[:, None, None, None]
        else:
            self.hour_features = self.day_features = np.array([])
            self.raw_transforms = {}
            self.norm_level_scale = self.norm_level_offset = self.norm_single_scale = self.norm_single_offset = np.array([])

        # Prefetch all data if requested
        if self.prefetch_all:
            self._prefetch_data()

        # Deterministic Rank Logging
        from utils.utils import get_dist_info
        rank, world_size = get_dist_info()
        print(f"Dataset Init Complete (Rank {rank}/{world_size}): {len(self.valid_idx)} samples")

        # Crucial: Wipe handles immediately to avoid corruption during process forks
        self.clear_cache()

    def clear_cache(self):
        """Wipe the h5py handle cache.""" 
        for ds in self._nc_file_cache.values():
            try:
                ds.close()
            except:
                pass
        self._nc_file_cache = {}
        self._nc_var_cache = {}

    def _load_data_xarray(self, levels):
        """Loading full data with manual indexing (Zero-Wait)."""
        # Dynamic variable categorization based on self.data_name
        requested_vars = self.data_name if isinstance(self.data_name, list) else [self.data_name]
        
        # We need to map short names to full GRIB/HDF5 names
        short_to_long = {v: k for k, v in self.long_to_short.items()}
        # Add some manual common ones just in case
        short_to_long.update({'q': 'specific_humidity', 't': 'temperature', 'u': 'u_component_of_wind', 'v': 'v_component_of_wind', 'z': 'geopotential'})
        
        full_var_names = []
        for v in requested_vars:
            if v in short_to_long: full_var_names.append(short_to_long[v])
            elif v in self.long_to_short: full_var_names.append(v)
            else: full_var_names.append(v)

        # Re-check which ones are level-based vs single-level
        # We can simulate this or check file metadata, but for speed let's use a known list
        level_candidates = ["u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "geopotential", "u", "v", "t", "q", "z"]
        self.level_vars = [v for v in full_var_names if v in level_candidates]
        self.single_vars = [v for v in full_var_names if v not in level_candidates]
        
        variable_lst = full_var_names
        
        # 1. Map all files by variable and year
        self.var_files = {var: {} for var in variable_lst}
        all_vars_years = []
        
        import re
        for variable in variable_lst:
            if variable == 'mean_sea_level_pressure' or variable == 'msl':
                # MSL is a special case: single large GRIB file
                msl_path = "/hub_data3/seunghun/mean_sea_level_pressure.grib"
                if osp.exists(msl_path):
                    # We store it for all years requested
                    for year in range(1979, 2020): # Covers expected range
                        self.var_files[variable][year] = msl_path
                    all_vars_years.append(set(range(1979, 2019))) 
                else:
                    print(f"Warning: MSL GRIB file not found at {msl_path}")
                continue

            var_years = set()
            # First try data_root/variable
            files = sorted(glob(f"{self.data_root}/{variable}/*"))
            if not files:
                # Then try data_root/data_split/variable
                files = sorted(glob(f"{self.data_root}/{self.data_split}/{variable}/*"))
                
            for f in files:
                year_match = re.search(r'(\d{4})', osp.basename(f))
                if year_match:
                    year = int(year_match.group(1))
                    self.var_files[variable][year] = f
                    var_years.add(year)
            if var_years:
                all_vars_years.append(var_years)
            else:
                print(f"Warning: No files found for variable {variable} in {self.data_root}")

        # Use the intersection of years found for ALL variables
        if all_vars_years:
            years_found = set.intersection(*all_vars_years)
        else:
            years_found = set()

        # Sort years and filter based on training_time
        years_found = sorted(list(years_found))
        if isinstance(self.training_time, (list, tuple)) and len(self.training_time) == 2:
            y_start, y_end = int(self.training_time[0]), int(self.training_time[1])
            # Respect user order: if start > end, result is empty
            years_found = [y for y in years_found if y_start <= y <= y_end]
        
        self.years = years_found
        if not years_found:
            self.total_time_len = 0
            self.time_values = np.array([])
            self.year_boundaries = {}
            self.idx_to_year_local = {}
            import pickle
            norm_path = osp.join(osp.dirname(osp.abspath(__file__)), 'norm_stats.pkl')
            if not osp.exists(norm_path): norm_path = 'norm_stats.pkl'
            self.norm_stats = pickle.load(open(norm_path, 'rb'))
            self.data = type('DummyData', (), {'time': np.array([])})()
            return

        # 2. Pre-calculate boundaries and level indices
        # Optimization: Use lightweight netCDF4/xarray checks
        from utils.utils import get_dist_info
        rank, _ = get_dist_info()
        
        # Robust Level Sampling: Pick a variable likely to have levels
        sample_var = "temperature" if "temperature" in variable_lst else self.level_vars[0] if self.level_vars else variable_lst[0]
        sample_file = self.var_files[sample_var][years_found[0]]
        
        with h5py.File(sample_file, 'r') as f:
            if levels == 'all':
                self.level_indices = slice(None)
            elif 'level' in f:
                # h5py reads coordinates as datasets
                file_levels = f['level'][:].tolist()
                # Some files might have levels as bytes/strings or floats
                file_levels = [str(int(l)) if isinstance(l, (int, float, np.integer, np.floating)) else l.decode() if isinstance(l, bytes) else str(l) for l in file_levels]
                self.level_indices = [file_levels.index(str(l)) for l in levels if str(l) in file_levels]
                if not self.level_indices:
                    self.level_indices = slice(None)
            else:
                self.level_indices = slice(None)

        self.year_boundaries = {}
        all_time_values = []
        current_offset = 0
        
        print(f"Initializing manual index (Rank {rank})...")
        for year in years_found:
            # Skip msl for boundary calculation if it's the only variable, 
            # but usually it's mixed. Use the first non-msl variable found.
            primary_var = None
            for v in variable_lst:
                if v not in ['mean_sea_level_pressure', 'msl']:
                    primary_var = v
                    break
            if primary_var is None: primary_var = variable_lst[0]

            f_path = self.var_files[primary_var][year]
            if f_path.endswith('.grib'):
                # Handle GRIB boundary (MSL only case)
                ds_tmp = xr.open_dataset(f_path, engine='cfgrib')
                y_len = len(ds_tmp.time)
                all_time_values.append(ds_tmp.time.values)
                ds_tmp.close()
            else:
                with h5py.File(f_path, 'r') as f:
                    y_len = f['time'].shape[0]
                    t_raw = f['time'][:]
                    # Convert raw HDF5 time (usually int64/float64) to datetime64[ns]
                    import pandas as pd
                    t_pd = pd.to_datetime(t_raw)
                    all_time_values.append(t_pd.values.astype('datetime64[ns]'))
            self.year_boundaries[year] = (current_offset, current_offset + y_len)
            current_offset += y_len

        # 2.5 Special MSL Handling: Load requested slice into memory
        if 'mean_sea_level_pressure' in variable_lst or 'msl' in variable_lst:
            msl_var = 'mean_sea_level_pressure' if 'mean_sea_level_pressure' in variable_lst else 'msl'
            print(f"Restoring specialized MSL loading for years {years_found}...")
            msl_path = "/hub_data3/seunghun/mean_sea_level_pressure.grib"
            ds_msl = xr.open_dataset(msl_path, engine='cfgrib')
            
            # Find time indices in GRIB that match self.time_values
            # time_values is now populated
            self.total_time_len = current_offset
            self.time_values = np.concatenate(all_time_values) if all_time_values else np.array([])
            
            # Slice MSL to the requested time range
            msl_slice = ds_msl['msl'].sel(time=self.time_values, method='nearest').values
            self.msl_mem_data = msl_slice.astype(np.float32)
            
            # Update mean/std if missing
            msl_short = 'msl'
            if msl_short not in self.norm_stats:
                m, s = self.msl_mem_data.mean(), self.msl_mem_data.std()
                print(f"Calculated MSL stats: mean={m}, std={s}")
                self.norm_stats[msl_short] = (float(m), float(s))
            
            ds_msl.close()
            print(f"MSL memory buffer initialized: {self.msl_mem_data.shape}")

        self.total_time_len = current_offset
        self.time_values = np.concatenate(all_time_values) if all_time_values else np.array([])
        
        # O(1) Lookup: idx -> (year, local_idx)
        self.idx_to_year_local = {}
        for year, (start, end) in self.year_boundaries.items():
            for i in range(start, end):
                self.idx_to_year_local[i] = (year, i - start)
        
        # Final variable sanity check
        from utils.utils import get_dist_info
        rank, _ = get_dist_info()
        if rank == 0:
            print(f"Dataset mapped: {len(self.level_vars)} level vars, {len(self.single_vars)} single vars.")
            print(f"Total time steps: {self.total_time_len}")

        class DummyData:
            def __init__(self, time_len):
                self.time = np.arange(time_len)
        self.data = DummyData(self.total_time_len)

    def _get_vars_sequences(self, var_names, global_indices):
        """Ultra-fast multi-variable fetcher (Extreme-HT).
        Uses pre-allocated buffers and direct Variable handle caching.
        """
        if isinstance(global_indices, torch.Tensor):
            global_indices = global_indices.numpy()
            
        # 1. Fast Contiguity Check (Significant for Prefetching)
        is_cont = len(global_indices) > 1 and (global_indices[-1] - global_indices[0] == len(global_indices) - 1)
        
        # 2. Optimized Metadata & Grouping
        indices_by_year = {}
        if is_cont:
            # Fast Path: Use year boundaries to find overlaps
            g_start, g_end = global_indices[0], global_indices[-1]
            for year, (y_start, y_end) in self.year_boundaries.items():
                # overlap between [g_start, g_end] and [y_start, y_end-1]
                ov_s = max(g_start, y_start)
                ov_e = min(g_end, y_end - 1)
                if ov_s <= ov_e:
                    # (buf_start, local_start, count)
                    indices_by_year[year] = (ov_s - g_start, ov_s - y_start, ov_e - ov_s + 1)
        else:
            # Slow Path: Fallback to per-index grouping for random access
            for i, idx in enumerate(global_indices):
                year, local_idx = self.idx_to_year_local[idx]
                if year not in indices_by_year: indices_by_year[year] = []
                indices_by_year[year].append((local_idx, i))

        # 3. Determine output shape and pre-allocate
        # Robustly pick a non-GRIB sample variable for geometry/metadata
        sample_var = None
        for vn in var_names:
            if vn not in ['mean_sea_level_pressure', 'msl']:
                sample_var = vn
                break
        
        if sample_var is not None:
            sample_year = next(iter(indices_by_year.keys()))
            s_path = self.var_files[sample_var][sample_year]
            vk = (sample_var, s_path)
            
            if vk not in self._nc_var_cache:
                if s_path not in self._nc_file_cache:
                    self._nc_file_cache[s_path] = h5py.File(s_path, 'r')
                vh = self._nc_file_cache[s_path][self.long_to_short[sample_var]]
                self._nc_var_cache[vk] = vh
            
            v_meta = self._nc_var_cache[vk]
            is_level = sample_var in self.level_vars
            H, W = v_meta.shape[-2:]
            L = len(self.level_indices) if not isinstance(self.level_indices, slice) else v_meta.shape[1]
            out_shape = (len(global_indices), L, H, W) if is_level else (len(global_indices), H, W)
        else:
            # Only MSL or GRIB variables requested
            vn_msl = var_names[0]
            if hasattr(self, 'msl_mem_data'):
                H, W = self.msl_mem_data.shape[-2:]
                out_shape = (len(global_indices), H, W)
            else:
                # Should not happen as MSL is loaded in __init__
                raise ValueError(f"No non-GRIB variables found and MSL buffer missing for {var_names}")

        # Defensive check
        if np.prod(out_shape, dtype=np.int64) > 100 * 10**9:
            raise ValueError(f"Abnormal data shape detected: {out_shape}. This usually indicates file handle corruption in DDP.")

        # 4. Fetching with Vectorized Block Reads
        final_results = {vn: np.empty(out_shape, dtype=np.float32) for vn in var_names}
        
        for vn in var_names:
            if (vn == 'mean_sea_level_pressure' or vn == 'msl') and hasattr(self, 'msl_mem_data'):
                # Fast Path for MSL (Memory)
                m, s = self.norm_stats['msl']
                msl_data = self.msl_mem_data[global_indices]
                final_results[vn] = (msl_data - m) / s
                continue

            tf = self.raw_transforms[vn]
            v_is_level = vn in self.level_vars
            
            for year, info in indices_by_year.items():
                f_path = self.var_files[vn][year]
                if (vn, f_path) not in self._nc_var_cache:
                    if f_path not in self._nc_file_cache:
                        self._nc_file_cache[f_path] = h5py.File(f_path, 'r')
                    self._nc_var_cache[(vn, f_path)] = self._nc_file_cache[f_path][self.long_to_short[vn]]
                vh = self._nc_var_cache[(vn, f_path)]

                if is_cont:
                    buf_start, local_start, count = info
                    # Large Chunk I/O: 10,000 steps (~15GB) is safe for this 500GB system.
                    # This maximizes sequential disk bandwidth.
                    IO_CHUNK = 10000 
                    for s in range(0, count, IO_CHUNK):
                        n = min(IO_CHUNK, count - s)
                        raw = vh[local_start+s : local_start+s+n] # Contiguous Read
                        
                        # In-place transform
                        df = raw.astype(np.float32)
                        if tf['scale'] != 1.0: df *= tf['scale']
                        if tf['offset'] != 0.0: df += tf['offset']
                        
                        # Fast shape adaptation & placement
                        if v_is_level:
                            df = df[:, np.newaxis] if df.ndim == 3 else df[:, self.level_indices]
                            final_results[vn][buf_start+s : buf_start+s+n] = df
                        else:
                            final_results[vn][buf_start+s : buf_start+s+n] = (df[:,0] if df.ndim == 4 else df)
                else:
                    # Random access fallback
                    l_ids, b_poses = zip(*info)
                    IO_CHUNK = 1000 if not v_is_level else 100
                    for i_s in range(0, len(l_ids), IO_CHUNK):
                        i_e = min(i_s + IO_CHUNK, len(l_ids))
                        c_ids, c_bps = l_ids[i_s:i_e], b_poses[i_s:i_e]
                        raw = vh[list(c_ids)]
                        df = raw.astype(np.float32)
                        if tf['scale'] != 1.0: df *= tf['scale']
                        if tf['offset'] != 0.0: df += tf['offset']
                        if v_is_level:
                            df = df[:, np.newaxis] if df.ndim == 3 else df[:, self.level_indices]
                        else:
                            df = df[:, 0] if df.ndim == 4 else df
                        for j, bp in enumerate(c_bps): final_results[vn][bp] = df[j]

        return final_results

    def _get_var_sequence(self, var_name, global_indices):
        """Deprecated: Use _get_vars_sequences for better throughput."""
        res_dict = self._get_vars_sequences([var_name], global_indices)
        return res_dict[var_name]
            
    def _prefetch_data(self):
        """Preload all data into memory for faster access (h5py optimized)."""
        if self.total_time_len == 0: return

        import tqdm
        print(f"Prefetching all data into memory ({self.total_time_len} time steps)...")
        self.prefetched_data = {}
        
        all_time_steps = np.arange(self.total_time_len)
        all_fetch_vars = list(set(self.level_vars + self.single_vars + ["2m_temperature"]))

        pbar = tqdm.tqdm(all_fetch_vars, desc="Prefetching vars")
        for var_name in pbar:
            pbar.set_description(f"Prefetching {var_name}")
            # Load the entire time series into a single NumPy array
            res = self._get_vars_sequences([var_name], all_time_steps)
            self.prefetched_data[var_name] = res[var_name]
            
        print("Data prefetching completed!")

    # def _augment_seq(self, seqs, crop_scale=0.96):
    #     """Augmentations as a video sequence"""
    #     _, _, h, w = seqs.shape  # original shape, e.g., [4, 1, 128, 256]
    #     seqs = F.interpolate(seqs, scale_factor=1 / crop_scale, mode='bilinear')
    #     _, _, ih, iw = seqs.shape
    #     # Random Crop
    #     x = np.random.randint(0, ih - h + 1)
    #     y = np.random.randint(0, iw - w + 1)
    #     seqs = seqs[:, :, x:x+h, y:y+w]
    #     # Random Flip
    #     if random.randint(0, 1):
    #         seqs = torch.flip(seqs, dims=(3, ))  # horizontal flip
    #     return seqs

    def __len__(self):
        return self.valid_idx.shape[0]

    def __getitem__(self, index):
        real_idx = self.valid_idx[index]
        index = real_idx
        
        # 1. Fetching (Prefetch support)
        input_time_indices = index + self.idx_in
        output_time_indices = index + self.idx_out
        all_input_vars = self.level_vars + self.single_vars

        if self.prefetch_all and hasattr(self, 'prefetched_data') and self.prefetched_data:
            input_data_dict = {v: self.prefetched_data[v][input_time_indices] for v in all_input_vars}
            output_data_dict = {"2m_temperature": self.prefetched_data["2m_temperature"][output_time_indices]}
        else:
            # One-Pass Fetching from disk
            input_data_dict = self._get_vars_sequences(all_input_vars, input_time_indices)
            output_data_dict = self._get_vars_sequences(["2m_temperature"], output_time_indices)

        # 2. Dynamic Pre-allocation (No-copy)
        T_in = input_data_dict[all_input_vars[0]].shape[0]
        H, W = input_data_dict[all_input_vars[0]].shape[-2:]
        
        # Calculate true channel count from actually fetched data
        total_C = 0
        for v in all_input_vars:
            d = input_data_dict[v]
            total_C += d.shape[1] if d.ndim == 4 else 1
            
        input_np = np.empty((T_in, total_C, H, W), dtype=np.float32)
        
        # Fast filling (Directly fill pre-allocated buffer)
        c_ptr = 0
        for v in self.level_vars:
            v_data = input_data_dict[v]
            L = v_data.shape[1] if v_data.ndim == 4 else 1
            input_np[:, c_ptr:c_ptr+L] = v_data.reshape(T_in, L, H, W)
            c_ptr += L
        
        for v in self.single_vars:
            v_data = input_data_dict[v]
            # Use L to handle potential singleton level dims in "single" variables
            L = v_data.shape[1] if v_data.ndim == 4 else 1
            input_np[:, c_ptr:c_ptr+L] = v_data.reshape(T_in, L, H, W)
            c_ptr += L
            
        data = torch.from_numpy(input_np)
        labels = torch.from_numpy(output_data_dict["2m_temperature"]).unsqueeze(1) # (T_out, 1, H, W)

        # 3. Features
        input_time_of_day = torch.from_numpy(self.hour_features[input_time_indices])
        input_time_of_year = torch.from_numpy(self.day_features[input_time_indices])
        output_time_of_day = torch.from_numpy(self.hour_features[output_time_indices])
        output_time_of_year = torch.from_numpy(self.day_features[output_time_indices])

        return data, labels, (input_time_of_day, input_time_of_year, output_time_of_day, output_time_of_year)


def load_data(batch_size,
              val_batch_size,
              data_root,
              num_workers=4,
              data_split='1_40625',
              data_name='t2m',
              train_time=None,
              val_time=None,
              test_time=None,
              idx_in=None,
              idx_out=None,
              time_interval=1,
              levels=None,
              distributed=False, use_augment=False, use_prefetcher=False, drop_last=False,
              prefetch_all=False,
              **kwargs):

    assert data_split in ['5_625', '2_8125', '1_40625', '0_25']
    # default to provided data_root; if a file is given, keep as-is; else try known dirs
    weather_dataroot = data_root
    if isinstance(data_root, str) and (data_root.endswith('.nc') or data_root.endswith('.zarr')):
        weather_dataroot = data_root
    else:
        for suffix in [f'weather_{data_split}deg', f'weather', f'{data_split}deg']:
            candidate = osp.join(data_root, suffix)
            if osp.exists(candidate):
                weather_dataroot = candidate

    # derive indices if not provided
    pre = kwargs.get('pre_seq_length', None)
    aft = kwargs.get('aft_seq_length', None)
    if idx_in is None and pre is not None:
        idx_in = [(-pre + 1 + i) * time_interval for i in range(int(pre))]
    if idx_out is None and aft is not None:
        idx_out = [(i + 1) * time_interval for i in range(int(aft))]
    if kwargs.get('ae', False):
        idx_out = [0] + idx_out

    train_set = WeatherBenchDataset(data_root=weather_dataroot,
                                    data_name=data_name, data_split=data_split,
                                    training_time=train_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,
                                    time_interval=time_interval, levels=levels, use_augment=use_augment,
                                    prefetch_all=prefetch_all)
    vali_set = WeatherBenchDataset(weather_dataroot,
                                    data_name=data_name, data_split=data_split,
                                    training_time=val_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,
                                    time_interval=time_interval, levels=levels, use_augment=False,
                                    mean=train_set.mean,
                                    std=train_set.std,
                                    prefetch_all=prefetch_all) # User now wants Val prefetch too
    test_set = WeatherBenchDataset(weather_dataroot,
                                    data_name, data_split=data_split,
                                    training_time=test_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,
                                    time_interval=time_interval, levels=levels, use_augment=False,
                                    mean=train_set.mean,
                                    std=train_set.std,
                                    prefetch_all=False) # Keep Test disk-based (likely empty range anyway)

    dataloader_train = create_loader(train_set,
                                     batch_size=batch_size,
                                     shuffle=True, is_training=True,
                                     pin_memory=True, drop_last=drop_last,
                                     num_workers=num_workers,
                                     prefetch_factor=3,
                                     distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_vali = create_loader(vali_set,
                                    batch_size=val_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers,
                                    distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_test = create_loader(test_set,
                                    batch_size=val_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers,
                                    distributed=distributed, use_prefetcher=use_prefetcher)

    return dataloader_train, dataloader_vali, dataloader_test




def get_dataset(dataname, batch_size, val_batch_size, num_workers, data_root, dist=False, **kwargs):
    data_split_pool = ['5_625', '2_8125', '1_40625', '0_25']
    data_split = '5_625'
    for k in data_split_pool:
        if dataname.find(k) != -1:
            data_split = k
            # Convert 0p25 to 0_25 for internal processing
            if data_split == '0p25':
                data_split = '0_25'
    _kwargs = dict(kwargs)
    if 'data_split' in _kwargs:
        _kwargs.pop('data_split')
    if 'data_name' in _kwargs:
        _kwargs['data_name'] = _kwargs['data_name']
    if 'train_time' in _kwargs:
        _kwargs['train_time'] = _kwargs['train_time']
    if 'val_time' in _kwargs:
        _kwargs['val_time'] = _kwargs['val_time']
    if 'test_time' in _kwargs:
        _kwargs['test_time'] = _kwargs['test_time']
    if 'levels' in _kwargs:
        _kwargs['levels'] = _kwargs['levels']
    return load_data(batch_size, val_batch_size, data_root, num_workers,
                        distributed=dist, data_split=data_split, **_kwargs)





# if __name__ == '__main__':