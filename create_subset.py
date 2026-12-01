import h5py
import os
from glob import glob
import numpy as np

src_root = '/hub_data3/seunghun'
dst_root = '/hub_data1/seunghun/small_data'
num_steps = 1000

variables = [
    "u_component_of_wind", "v_component_of_wind", "temperature", 
    "specific_humidity", "geopotential", "2m_temperature", 
    "10m_u_component_of_wind", "10m_v_component_of_wind"
]

for var in variables:
    src_dir = os.path.join(src_root, var)
    dst_dir = os.path.join(dst_root, var)
    os.makedirs(dst_dir, exist_ok=True)
    
    src_file = glob(os.path.join(src_dir, "*2015*"))
    if not src_file: continue
    
    src_file = src_file[0]
    dst_file = os.path.join(dst_dir, os.path.basename(src_file))
    
    print(f"Slicing {var} -> {dst_file}")
    
    with h5py.File(src_file, 'r') as f_src:
        with h5py.File(dst_file, 'w') as f_dst:
            for attr_name, attr_val in f_src.attrs.items():
                f_dst.attrs[attr_name] = attr_val
            
            for key in f_src.keys():
                if key in ['t', 'u', 'v', 'q', 'z', 't2m', 'u10', 'v10', 'time']:
                    data = f_src[key][:num_steps]
                    f_dst.create_dataset(key, data=data)
                else:
                    f_src.copy(key, f_dst)
                
                for attr_name, attr_val in f_src[key].attrs.items():
                    f_dst[key].attrs[attr_name] = attr_val
print("Done.")
