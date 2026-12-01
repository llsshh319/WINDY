import h5py
import numpy as np
import time

path = '/hub_data3/seunghun/temperature/temperature_2015_1.40625deg.nc'
try:
    start = time.time()
    with h5py.File(path, 'r') as f:
        print("Keys:", list(f.keys()))
        # NetCDF4 variables are groups in HDF5? No, usually datasets.
        # But they might be under groups.
        def print_names(name):
            print(name)
        # f.visit(print_names)
        
        # In NetCDF4/HDF5, variables are often datasets at root
        if 'temperature' in f:
            v = f['temperature']
            print("Shape:", v.shape)
            data = v[0, 0, :10, :10]
            print("Data sample:", data.flatten()[:5])
    print(f"h5py read took {time.time() - start:.4f}s")
except Exception as e:
    print("h5py failed:", e)
