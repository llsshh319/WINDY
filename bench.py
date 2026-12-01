import h5py
import netCDF4
import time
import numpy as np

path = '/hub_data3/seunghun/temperature/temperature_2015_1.40625deg.nc'

# netCDF4 Benchmark
start = time.time()
ds = netCDF4.Dataset(path, 'r')
v = ds.variables['t']
v.set_auto_maskandscale(False)
for i in range(10):
    _ = v[i, 0, :, :]
ds.close()
print(f"netCDF4 (10 reads): {time.time() - start:.4f}s")

# h5py Benchmark
start = time.time()
with h5py.File(path, 'r') as f:
    v = f['t']
    for i in range(10):
        _ = v[i, 0, :, :]
print(f"h5py (10 reads): {time.time() - start:.4f}s")
