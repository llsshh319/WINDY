import sys
import os.path as osp
import numpy as np
import time
import torch

sys.path.append('/hub_data1/seunghun/OpenSTL')
from dataloader import WeatherBenchDataset

def benchmark(data_root, name, num_samples=100):
    dataset = WeatherBenchDataset(
        data_root=data_root,
        data_name='weather_t2m_1_40625',
        training_time=['2015', '2015'],
        idx_in=[-3, -2, -1, 0],
        idx_out=[1, 2, 3, 4, 5, 6],
        levels=['50', '100', '150', '200', '250', '300', '400', '500', '600', '700', '850', '925', '1000']
    )
    print(f"[{name}] length: {len(dataset)}")
    _ = dataset[0] # Warmup
    
    # 1. Random Access
    latencies = []
    for _ in range(num_samples):
        idx = np.random.randint(len(dataset))
        start = time.time()
        _ = dataset[idx]
        latencies.append(time.time() - start)
    print(f"[{name}] Random Latency: {np.mean(latencies):.4f}s")

    # 2. Sequential Access
    latencies = []
    for i in range(min(num_samples, len(dataset))):
        start = time.time()
        _ = dataset[i]
        latencies.append(time.time() - start)
    print(f"[{name}] Sequential Latency: {np.mean(latencies):.4f}s")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        benchmark(sys.argv[1], sys.argv[2])
