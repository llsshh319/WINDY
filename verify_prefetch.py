import sys
import numpy as np
import torch
import time

# Add path to OpenSTL
sys.path.append('/hub_data1/seunghun/OpenSTL')
from dataloader import WeatherBenchDataset

def verify_prefetch():
    data_root = '/hub_data3/seunghun'
    
    print("Case 1: Normal Year (2015)")
    dataset_normal = WeatherBenchDataset(
        data_root=data_root,
        data_name='weather_t2m_1_40625',
        training_time=['2015', '2015'],
        idx_in=[-3, -2, -1, 0],
        idx_out=[1, 2, 3, 4, 5, 6],
        levels=['50'],
        prefetch_all=True
    )
    print(f"Normal Dataset length: {len(dataset_normal)}")

    print("\nCase 2: Empty Year Range (2017, 2016)")
    # Should NOT prefetch and should have 0 length
    dataset_empty = WeatherBenchDataset(
        data_root=data_root,
        data_name='weather_t2m_1_40625',
        training_time=['2017', '2016'],
        idx_in=[-3, -2, -1, 0],
        idx_out=[1, 2, 3, 4, 5, 6],
        levels=['50'],
        prefetch_all=True
    )
    print(f"Empty Dataset length: {len(dataset_empty)}")
    
    # Use the normal dataset for subsequent checks
    dataset = dataset_normal 
    
    # Check if we can get a sample without error
    print("Attempting to get a sample...")
    x, y, extra = dataset[0]
    print(f"Success! Input shape: {x.shape}, Label shape: {y.shape}")
    
    # Benchmarking pre-loaded speed
    print("Benchmarking 100 random accesses...")
    latencies = []
    for _ in range(100):
        idx = np.random.randint(len(dataset))
        start = time.time()
        _ = dataset[idx]
        latencies.append(time.time() - start)
    
    print(f"Avg Latency (Prefetched): {np.mean(latencies):.6f}s")

if __name__ == "__main__":
    verify_prefetch()
