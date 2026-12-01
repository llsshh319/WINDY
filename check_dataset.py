import sys
import os.path as osp
sys.path.append('/hub_data1/seunghun/OpenSTL')
from dataloader import WeatherBenchDataset
import numpy as np

def check():
    data_root = '/hub_data3/seunghun'
    dataset = WeatherBenchDataset(
        data_root=data_root,
        data_name='weather_t2m_1_40625',
        training_time=['2015', '2015'],
        idx_in=[-3, -2, -1, 0],
        idx_out=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    )
    print(f"Dataset length: {len(dataset)}")
    print(f"Total time len: {dataset.total_time_len}")
    print(f"Years: {dataset.years}")
    
    # Test __getitem__
    import time
    start = time.time()
    x, y, extra = dataset[0]
    print(f"Getitem took {time.time() - start:.4f}s")
    print(f"X shape: {x.shape}, Y shape: {y.shape}")

if __name__ == "__main__":
    check()
