
import torch
from dataloader import load_data
import numpy as np

def check_normalization():
    # Mocking args similar to the user's setup
    batch_size = 8
    data_root = '/hub_data1/seunghun/weather' # Standard root
    data_name = ['t2m', 't', 'z', 'q', 'u', 'v', 'u10', 'v10', 'msl']
    train_time = ['2015', '2015']
    val_time = ['2016', '2016']
    test_time = ['2017', '2016'] # Empty trick
    pre_seq_length = 4
    aft_seq_length = 12
    
    print("Loading data...")
    train_loader, val_loader, _ = load_data(
        batch_size=batch_size,
        val_batch_size=batch_size,
        data_root=data_root,
        data_name=data_name,
        train_time=train_time,
        val_time=val_time,
        test_time=test_time,
        pre_seq_length=pre_seq_length,
        aft_seq_length=aft_seq_length,
        levels=['50', '250', '500', '600', '700', '850', '925'] # Sample levels
    )

    def print_stats(loader, name):
        batch = next(iter(loader))
        x, y, features = batch
        print(f"\n--- {name} Statistics ---")
        print(f"X shape: {x.shape}, Mean: {x.mean():.4f}, Std: {x.std():.4f}, Min: {x.min():.4f}, Max: {x.max():.4f}")
        print(f"Y shape: {y.shape}, Mean: {y.mean():.4f}, Std: {y.std():.4f}, Min: {y.min():.4f}, Max: {y.max():.4f}")
        # Check channel individual normalization
        for i in range(min(5, x.shape[2])):
            c_mean = x[:, :, i].mean().item()
            c_std = x[:, :, i].std().item()
            print(f"Channel {i} Mean: {c_mean:.4f}, Std: {c_std:.4f}")

    print_stats(train_loader, "Train")
    print_stats(val_loader, "Validation")

if __name__ == "__main__":
    check_normalization()
