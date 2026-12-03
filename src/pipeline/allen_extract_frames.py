"""
Extract natural_movie_one frames from NWB file
===============================================
The ophys API route failed, but the NWB files contain
stimulus templates. This script digs into the NWB structure
to find and extract the movie frames.
"""

import numpy as np
import h5py
from pathlib import Path



def main():
    CACHE_DIR = Path("./allen_neuropixels_cache")
    OUTPUT_DIR = Path("./allen_extracted_data")

    # Find an NWB file
    nwb_files = list(CACHE_DIR.glob("**/*.nwb"))
    print(f"Found {len(nwb_files)} NWB files")

    nwb_path = nwb_files[0]
    print(f"Using: {nwb_path}")

    # ============================================================
    # STEP 1: Explore stimulus/templates structure
    # ============================================================
    print("\n" + "=" * 60)
    print("Exploring stimulus/templates/ structure")
    print("=" * 60)

    def print_h5_tree(group, prefix="", max_depth=5):
        """Print HDF5 group tree with shapes"""
        if len(prefix) // 2 > max_depth:
            return
        for key in group.keys():
            item = group[key]
            if isinstance(item, h5py.Group):
                print(f"{prefix}{key}/")
                print_h5_tree(item, prefix + "  ", max_depth)
            elif isinstance(item, h5py.Dataset):
                print(f"{prefix}{key}: shape={item.shape}, dtype={item.dtype}")
            else:
                print(f"{prefix}{key}: {type(item)}")

    with h5py.File(nwb_path, 'r') as f:
        # First, show full stimulus structure
        print("\nstimulus/ tree:")
        print_h5_tree(f['stimulus'])
    
        # Look specifically at templates
        print("\n" + "-" * 40)
        print("Looking for natural movie in templates...")
    
        templates = f['stimulus/templates']
        for key in templates.keys():
            print(f"\nTemplate: '{key}'")
            item = templates[key]
            if isinstance(item, h5py.Group):
                print_h5_tree(item, "  ")
            elif isinstance(item, h5py.Dataset):
                print(f"  shape={item.shape}, dtype={item.dtype}")
                print(f"  value range: [{item[()].min()}, {item[()].max()}]")

    # ============================================================
    # STEP 2: Extract natural movie frames
    # ============================================================
    print("\n" + "=" * 60)
    print("Extracting movie frames")
    print("=" * 60)

    with h5py.File(nwb_path, 'r') as f:
        templates = f['stimulus/templates']
    
        # Try common key names for the natural movie
        possible_keys = [
            'natural_movie_one',
            'natural_movie_one_image_stack',
            'natural_movie_1',
        ]
    
        movie_data = None
        movie_key = None
    
        # First try exact matches
        for key in possible_keys:
            if key in templates:
                movie_key = key
                break
    
        # If not found, search for anything with 'movie' or 'natural' in name
        if movie_key is None:
            for key in templates.keys():
                if 'movie' in key.lower() or 'natural' in key.lower():
                    print(f"Found candidate: '{key}'")
                    movie_key = key
                    break
    
        # If still not found, just list everything and try the most likely
        if movie_key is None:
            all_keys = list(templates.keys())
            print(f"No obvious movie key found. All template keys: {all_keys}")
            print("Checking shapes of all templates...")
            for key in all_keys:
                item = templates[key]
                if isinstance(item, h5py.Dataset):
                    print(f"  '{key}': shape={item.shape}")
                    # 900 frames would be natural_movie_one
                    if item.shape[0] == 900:
                        movie_key = key
                        print(f"  -> This looks like natural_movie_one (900 frames)!")
                elif isinstance(item, h5py.Group):
                    # Check if there's a 'data' dataset inside
                    if 'data' in item:
                        data_item = item['data']
                        print(f"  '{key}/data': shape={data_item.shape}")
                        if data_item.shape[0] == 900:
                            movie_key = key + '/data'
                            print(f"  -> This looks like natural_movie_one (900 frames)!")
    
        if movie_key is not None:
            print(f"\nExtracting from key: '{movie_key}'")
        
            # Handle both dataset and group/data cases
            if '/' in movie_key:
                movie_data = f[f'stimulus/templates/{movie_key}'][()]
            else:
                item = templates[movie_key]
                if isinstance(item, h5py.Dataset):
                    movie_data = item[()]
                elif isinstance(item, h5py.Group) and 'data' in item:
                    movie_data = item['data'][()]
                else:
                    print(f"Unexpected structure for '{movie_key}'")
                    print_h5_tree(item, "  ")
        else:
            print("ERROR: Could not find natural movie frames in NWB file")
            print("You may need to download them separately from Allen Brain Atlas")

    if movie_data is not None:
        print(f"\nMovie frames extracted!")
        print(f"  Shape: {movie_data.shape}")
        print(f"  dtype: {movie_data.dtype}")
        print(f"  Value range: [{movie_data.min()}, {movie_data.max()}]")
    
        # Normalize to [0, 1] if needed
        if movie_data.max() > 1.0:
            print(f"\n  Values > 1 detected, normalizing to [0, 1]...")
            movie_data_norm = movie_data.astype(np.float32) / 255.0
            print(f"  Normalized range: [{movie_data_norm.min():.3f}, {movie_data_norm.max():.3f}]")
        else:
            movie_data_norm = movie_data.astype(np.float32)
    
        # Save both raw and normalized
        np.save(OUTPUT_DIR / "natural_movie_one_frames_raw.npy", movie_data)
        np.save(OUTPUT_DIR / "natural_movie_one_frames.npy", movie_data_norm)
        print(f"\n  Saved raw frames to: natural_movie_one_frames_raw.npy")
        print(f"  Saved normalized frames to: natural_movie_one_frames.npy")
    
        # Visualize sample frames
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        
            fig, axes = plt.subplots(2, 5, figsize=(20, 8))
            sample_indices = [0, 90, 180, 270, 360, 450, 540, 630, 720, 810]
            for ax, idx in zip(axes.flat, sample_indices):
                frame = movie_data_norm[idx]
                if frame.ndim == 2:
                    ax.imshow(frame, cmap='gray', vmin=0, vmax=1)
                elif frame.ndim == 3 and frame.shape[-1] == 3:
                    ax.imshow(frame)
                elif frame.ndim == 3 and frame.shape[0] == 3:
                    ax.imshow(np.transpose(frame, (1, 2, 0)))
                else:
                    ax.imshow(frame.squeeze(), cmap='gray', vmin=0, vmax=1)
                ax.set_title(f"Frame {idx}\n({idx/30:.1f}s)")
                ax.axis('off')
            plt.suptitle(f"natural_movie_one sample frames\nShape: {movie_data.shape}, "
                         f"Original range: [{movie_data.min()}, {movie_data.max()}]")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "sample_movie_frames.png", dpi=150)
            plt.close()
            print(f"  Saved visualization to: sample_movie_frames.png")
        except Exception as e:
            print(f"  Could not save visualization: {e}")
    
        # Print summary for next steps
        print(f"\n{'=' * 60}")
        print("SUMMARY")
        print(f"{'=' * 60}")
        print(f"Movie frames: {movie_data_norm.shape}")
        print(f"Model expects: (T, 1, 60, 80) with values in [0, 1]")
        if movie_data_norm.ndim == 3:
            h, w = movie_data_norm.shape[1], movie_data_norm.shape[2]
        elif movie_data_norm.ndim == 4:
            h, w = movie_data_norm.shape[1], movie_data_norm.shape[2]
        print(f"Allen frame size: {h} x {w}")
        print(f"Resize needed: {h}x{w} -> 60x80")
    else:
        print("\nFailed to extract movie frames. Manual intervention needed.")



if __name__ == "__main__":
    main()
