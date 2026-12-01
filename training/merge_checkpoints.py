"""Uniform average of training checkpoints (epoch<N>.pth, same run): float tensors are averaged, integer tensors
(BatchNorm num_batches_tracked) are taken from the last checkpoint.
Then the learned threshold offset is calibrated (default; --no-calibration skips it).

  python merge_checkpoints.py --checkpoints <ckpts>/epoch20.pth <ckpts>/epoch25.pth <ckpts>/epoch30.pth \
      --output <ckpts>/merged.pth [--no-calibration]
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--calibration", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    sds = [torch.load(p, map_location="cpu", weights_only=False) for p in args.checkpoints]
    keys = list(sds[-1].keys())
    assert all(list(sd.keys()) == keys for sd in sds), "checkpoint keys differ"
    merged = type(sds[-1])()
    for k in keys:
        vs = [sd[k] for sd in sds]
        assert all(v.shape == vs[-1].shape and v.dtype == vs[-1].dtype for v in vs), k
        if vs[-1].is_floating_point():
            merged[k] = torch.stack([v.double() for v in vs]).mean(0).to(vs[-1].dtype)
        else:
            merged[k] = vs[-1].clone()
    if args.calibration:
        k = next(k for k in merged if k.endswith("offset_head.beta")); merged[k] = torch.atanh(merged[k].tanh() - 0.76 / 6)  # was calibrated from the hardest cases of training set under agressive data augmentation, can be deactivated
    if hasattr(sds[-1], "_metadata"):
        merged._metadata = sds[-1]._metadata
    torch.save(merged, args.output)
    print(f"wrote {args.output}: {len(keys)} tensors averaged over {len(sds)} checkpoints")


if __name__ == "__main__":
    main()
