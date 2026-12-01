import h5py
import numpy as np
import torch
import time
import sys
from torch.utils.data import Dataset, DataLoader

class PackedWeatherDataset(Dataset):
    def __init__(self, packed_path, idx_in=[-3, -2, -1, 0], idx_out=[1, 2, 3, 4, 5, 6]):
        self.f = h5py.File(packed_path, 'r', libver='latest', swmr=True)
        self.data = self.f['data']
        self.idx_in = np.array(idx_in)
        self.idx_out = np.array(idx_out)
        
        offsets = np.concatenate([self.idx_in, self.idx_out])
        self.valid_idx = np.arange(int(-np.min(offsets)), int(self.data.shape[0] - np.max(offsets)))

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, index):
        idx = self.valid_idx[index]
        # Input + Output are contiguous in this test case
        # ids: [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6] -> offset by idx
        s = idx + self.idx_in[0]
        e = idx + self.idx_out[-1] + 1
        
        # ONE SINGLE DISK READ for the entire sample
        raw = self.data[s:e] # (10, 68, 128, 256)
        
        # Map back to tensors (fast slicing from numpy)
        input_tensor = torch.from_numpy(raw[:len(self.idx_in)])
        label_tensor = torch.from_numpy(raw[len(self.idx_in):, [65]]) # 65 is t2m index in packing
        
        return input_tensor, label_tensor

def benchmark_packed(packed_path, batch_size=8, num_batches=50):
    dataset = PackedWeatherDataset(packed_path)
    
    for nw in [0, 4, 8, 12]:
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=nw, pin_memory=True)
        print(f"\n--- num_workers: {nw} ---")
        
        # Warmup
        it = iter(loader)
        _ = next(it)
        
        start_time = time.time()
        for i, batch in enumerate(it):
            if i >= num_batches: break
            _ = batch
        
        elapsed = time.time() - start_time
        avg_batch = elapsed / num_batches
        print(f"Avg Batch Latency: {avg_batch:.4f}s")
        print(f"Throughput: { (num_batches*batch_size)/elapsed :.2f} samples/sec")

if __name__ == "__main__":
    benchmark_packed('/hub_data1/seunghun/packed_era5_1000ev.h5', batch_size=8)
