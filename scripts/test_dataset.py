"""Smoke test for the PyTorch dataset module."""

from torch.utils.data import DataLoader

from src.training.dataset import SkinDataset, collate_skins


def main() -> None:
    ds = SkinDataset(root=".", target_size=64, require_outer=False)
    print(f"dataset size: {len(ds)}")

    s0 = ds[0]
    print(f"sample[0].pixel_values: shape={tuple(s0.pixel_values.shape)} "
          f"dtype={s0.pixel_values.dtype} "
          f"min={s0.pixel_values.min():.3f} max={s0.pixel_values.max():.3f}")
    print(f"sample[0].caption: {s0.caption[:80]}...")
    print(f"sample[0].model_type: {s0.model_type}")

    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate_skins, num_workers=0)
    batch = next(iter(loader))
    print(f"batch.pixel_values: shape={tuple(batch['pixel_values'].shape)}")
    print(f"batch.captions: {len(batch['captions'])} captions")

    # Filter test: only skins with outer layer
    ds_outer = SkinDataset(root=".", require_outer=True)
    print(f"with require_outer=True: {len(ds_outer)} ({100*len(ds_outer)/len(ds):.1f}%)")

    # Slim model count
    ds_slim = SkinDataset(root=".", model_filter="slim")
    print(f"slim model count: {len(ds_slim)} ({100*len(ds_slim)/len(ds):.1f}%)")


if __name__ == "__main__":
    main()
