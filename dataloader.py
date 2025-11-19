# import warnings
# warnings.filterwarnings("ignore")

import random
import numpy as np
import os.path as osp
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import tqdm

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
                print("Flipping latitude dimension (was descending)")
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
        
        self.time = None
        self.time_size = self.training_time

        self.data, self.mean, self.std = [], [], []
        self.prefetched_data = None

        if levels != 'all':
            levels = levels if isinstance(levels, list) else [levels]
            levels = [int(level) for level in levels]
        if isinstance(data_name, str) and data_name in mv_data_map:
            data_names = mv_data_map[data_name]
        else:
            data_names = data_name if isinstance(data_name, list) else [data_name]

        self._load_data_xarray(levels=levels)

        # Robust valid index computation so that i+offsets stay within [0, T-1]
        min_offset = int(min(np.min(self.idx_in), np.min(self.idx_out)))
        max_offset = int(max(np.max(self.idx_in), np.max(self.idx_out)))
        start = 0 if min_offset >= 0 else -min_offset
        end = len(self.data.time) - (max_offset if max_offset > 0 else 0)
        end = max(start, end)
        self.valid_idx = np.arange(start, end)
        
        # Prefetch all data if requested
        if self.prefetch_all:
            self._prefetch_data()
        pass

    def _load_data_xarray(self, levels):
        """Loading full data with xarray (.nc directory, single .nc, or single .zarr)."""
        # variable_lst = ["u_component_of_wind", "2m_temperature", "constants"]
        variable_lst = ["u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "geopotential", "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]# "constants"
        file_list = []
        for variable in variable_lst:
            file_list.extend(glob(f"{self.data_root}/{variable}/*"))
        dataset = xr.open_mfdataset(
            file_list,
            combine="by_coords",
            chunks={"time": 24},
            # chunks={"time": 12, "lat": 128, "lon": 256},
            # data_vars="minimal", coords="minimal",
            # compat="override", join="override",
            # combine_attrs="drop"
        )
        # dataset = dataset.drop_vars(["lat2d", "lon2d"])

        if isinstance(self.training_time, (list, tuple)) and len(self.training_time) == 2:
            dataset = dataset.sel(time=slice(*self.training_time))
            print(f"slice time: {self.training_time}, len: {len(dataset.time)}")
            
        # lat = dataset["latitude"] if "latitude" in dataset.coords else dataset["lat"]
        # # 위도가 내림차순(90→-90)이면 한 방에 뒤집기
        # if np.all(np.diff(lat.values) < 0):
        #     dataset = dataset.isel({lat.name: slice(None, None, -1)})

        # if 'level' != "all":
        #     dataset = dataset.sel(level=np.array(levels))

        # print("start persist")
        # # dataset = dataset.chunk({"time": 12, "lat": 128, "lon": 256})
        # dataset = dataset.persist() 
        # print("end persist")


        
        # # Select correct variable key depending on storage
        # if data_name in data_keys_map:
        #     var_key = data_keys_map[data_name]
        # else:
        #     if isinstance(self.data_root, str) and self.data_root.endswith('.zarr'):
        #         var_key = data_map.get(data_name, data_name)
        #     else:
        #         var_key = data_name
        # arr = dataset.get(var_key)
        # if arr is None:
        #     # Fallback: try mapped name or common aliases
        #     fallback_keys = []
        #     if data_name in data_map:
        #         fallback_keys.append(data_map[data_name])
        #     # add a few common possibilities
        #     if data_name == 't2m':
        #         fallback_keys += ['t2m', '2m_temperature']
        #     for k in fallback_keys:
        #         tmp = dataset.get(k)
        #         if tmp is not None:
        #             arr = tmp
        #             break
        # assert arr is not None, f"Variable '{var_key}' not found in dataset. Available: {list(dataset.data_vars.keys())}"
        # data = arr.values

        self.level_vars = [name for name, var in dataset.data_vars.items() if "level" in var.dims]
        self.single_vars = [name for name, var in dataset.data_vars.items() if "level" not in var.dims]


        import pickle
        self.norm_stats = pickle.load(open('norm_stats.pkl', 'rb'))
        self.norm_level = np.array([(self.norm_stats[name][0], self.norm_stats[name][1]) for name in self.level_vars]).T
        self.norm_single = np.array([(self.norm_stats[name][0], self.norm_stats[name][1]) for name in self.single_vars]).T
        self.data = dataset
        
    def _prefetch_data(self):
        """Preload all data into memory for faster access."""
        print("Prefetching all data into memory...")
        
        # # Get all valid time indices
        # all_indices = []
        # for i in range(len(self.valid_idx)):
        #     base_idx = self.valid_idx[i]
        #     # Collect all indices needed for this sample
        #     sample_indices = []
        #     sample_indices.extend(base_idx + self.idx_in)
        #     sample_indices.extend(base_idx + self.idx_out)
        #     all_indices.extend(sample_indices)
        
        # Get all time indices (entire dataset)
        total_time_len = len(self.data.time)
        all_indices = list(range(total_time_len))
        
        print(f"Prefetching {total_time_len} time steps...")
        
        # Preload level variables
        level_data = {}
        for var_name in self.level_vars:
            print(f"Prefetching {var_name}...")
            level_data[var_name] = torch.tensor(
                self.data[var_name].to_numpy()
            )
        
        # Preload single variables  
        single_data = {}
        for var_name in self.single_vars:
            print(f"Prefetching {var_name}...")
            single_data[var_name] = torch.tensor(
                self.data[var_name].to_numpy()
            )
        
        # Store prefetched data with simple index mapping
        self.prefetched_data = {
            'level_data': level_data,
            'single_data': single_data,
            'time_indices': all_indices,
            # 'index_map': {idx: idx for idx in all_indices}  # Direct mapping since we have all indices
        }
        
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
        index = self.valid_idx[index]
        
        if self.prefetch_all and self.prefetched_data is not None:
            
            # Get data for input indices
            time_idx = index + self.idx_in
            # prefetch_idx = self.prefetched_data[time_idx]
            prefetch_idx = time_idx
            
            
            # Level variables
            level_data_sample = []
            for var_name in self.level_vars:
                level_data_sample.append((self.prefetched_data['level_data'][var_name][prefetch_idx] - self.norm_stats[var_name][0]) / self.norm_stats[var_name][1])
            
            # Single variables
            single_data_sample = []
            for var_name in self.single_vars:
                append_data = self.prefetched_data['single_data'][var_name]
                if append_data.ndim == 2:
                    append_data = append_data[None, :, :].repeat(len(prefetch_idx), 1, 1)
                else:
                    append_data = append_data[prefetch_idx, :]
                single_data_sample.append((append_data - self.norm_stats[var_name][0]) / self.norm_stats[var_name][1])
            
            data_level = torch.stack(level_data_sample)
            data_single = torch.stack(single_data_sample)


            # Get labels for output indices
            time_idx = index + self.idx_out
            # prefetch_idx = self.prefetched_data[time_idx]
            prefetch_idx = time_idx

            # Level variables
            level_data_sample = []
            for var_name in self.level_vars:
                level_data_sample.append((self.prefetched_data['level_data'][var_name][prefetch_idx] - self.norm_stats[var_name][0]) / self.norm_stats[var_name][1])
            
            # Single variables
            single_data_sample = []
            for var_name in self.single_vars:
                append_data = self.prefetched_data['single_data'][var_name]
                if append_data.ndim == 2:
                    append_data = append_data[None, :, :].repeat(len(prefetch_idx), 1, 1)
                else:
                    append_data = append_data[prefetch_idx, :]
                single_data_sample.append((append_data - self.norm_stats[var_name][0]) / self.norm_stats[var_name][1])
            
            labels_level = torch.stack(level_data_sample)
            labels_single = torch.stack(single_data_sample)
            
        else:
            # Original lazy loading
            ## level data shaep = feat, time, level, lat, lon
            ## single data shaep = feat, time, lat, lon
            data_level = torch.tensor((self.data[self.level_vars].isel(time=index+self.idx_in).to_array().to_numpy() - self.norm_level[0][:,None,None,None,None]) / self.norm_level[1][:,None,None,None,None])
            data_single = torch.tensor((self.data[self.single_vars].isel(time=index+self.idx_in).to_array().to_numpy() - self.norm_single[0][:,None,None,None]) / self.norm_single[1][:,None,None,None])
            labels_level = torch.tensor((self.data[self.level_vars].isel(time=index+self.idx_out).to_array().to_numpy() - self.norm_level[0][:,None,None,None,None]) / self.norm_level[1][:,None,None,None,None])
            labels_single = torch.tensor((self.data[self.single_vars].isel(time=index+self.idx_out).to_array().to_numpy() - self.norm_single[0][:,None,None,None]) / self.norm_single[1][:,None,None,None])
        
        F, T, L, H, W = data_level.shape
        # print(data_level.shape, data_single.shape, labels_level.shape, labels_single.shape)

        data = torch.cat([data_level.permute(1, 0, 2, 3, 4).reshape(-1, F*L, H, W), data_single.permute(1, 0, 2, 3)], dim=1).float()
        labels = torch.cat([labels_level.permute(1, 0, 2, 3, 4).reshape(-1, F*L, H, W), labels_single.permute(1, 0, 2, 3)], dim=1).float()
        labels = labels[:,[65]]
        
        # Extract time information from both input and output timestamps
        import pandas as pd
        
        # Input time information
        input_time_indices = index + self.idx_in
        input_times = self.data.time.values[input_time_indices]
        input_times_pd = pd.to_datetime(input_times)
        input_time_of_day = torch.tensor([t.hour for t in input_times_pd], dtype=torch.float32)
        input_time_of_year = torch.tensor([t.dayofyear - 1 for t in input_times_pd], dtype=torch.float32)
        
        # Output time information
        output_time_indices = index + self.idx_out
        output_times = self.data.time.values[output_time_indices]
        output_times_pd = pd.to_datetime(output_times)
        output_time_of_day = torch.tensor([t.hour for t in output_times_pd], dtype=torch.float32)
        output_time_of_year = torch.tensor([t.dayofyear - 1 for t in output_times_pd], dtype=torch.float32)
        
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
                                    prefetch_all=prefetch_all)
    test_set = WeatherBenchDataset(weather_dataroot,
                                    data_name, data_split=data_split,
                                    training_time=test_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,
                                    time_interval=time_interval, levels=levels, use_augment=False,
                                    mean=train_set.mean,
                                    std=train_set.std,
                                    prefetch_all=prefetch_all)

    dataloader_train = create_loader(train_set,
                                     batch_size=batch_size,
                                     shuffle=True, is_training=True,
                                     pin_memory=True, drop_last=drop_last,
                                     num_workers=num_workers,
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