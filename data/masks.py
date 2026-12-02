import math
import math

import numpy as np
import torch
import torch.utils.data


class MaskCollator:
  def __init__(self, patch_size, min_block_size, min_keep_ratio, max_keep_ratio):
    self.patch_size = patch_size
    self.min_block_size = min_block_size
    self.min_keep_ratio = min_keep_ratio
    self.max_keep_ratio = max_keep_ratio

  def __call__(self, batch):
    batch = torch.utils.data.default_collate(batch)
    batch_size, num_channels, channel_size = batch.size()
    assert channel_size % self.patch_size == 0
    num_patches = channel_size // self.patch_size
    keep_ratio = np.random.uniform(self.min_keep_ratio, self.max_keep_ratio)
    num_keep = math.ceil(keep_ratio * num_patches)
    mask_encoder, mask_predictor = [], []
    for _ in range(batch_size):
      mask = self.sample_mask(num_keep, num_patches)
      mask_encoder.append(mask.nonzero().squeeze())  # patches to keep
      mask_predictor.append((1 - mask).nonzero().squeeze())  # patches to mask
    mask_encoder = torch.utils.data.default_collate(mask_encoder)
    mask_predictor = torch.utils.data.default_collate(mask_predictor)
    return batch, mask_encoder, mask_predictor

  def sample_mask(self, num_keep, num_patches):  # number of patches to keep (i.e., to not mask)
    # intervals that represent unmasked patches in the mask
    patch_intervals = [(0, num_patches)]
    num_mask = num_patches - num_keep
    total_mask_size = 0  # total number of all masked patches
    while total_mask_size < num_mask:
      interval_sizes = np.diff(patch_intervals).flatten()
      # select a random interval for masking
      index = np.random.choice(len(patch_intervals), p=interval_sizes / interval_sizes.sum())
      start, end = patch_intervals.pop(index)
      interval_size = end - start
      # select a number of consecutive patches to mask, i.e., create a block
      max_block_size = num_mask - total_mask_size
      if max_block_size >= self.min_block_size:
        block_size = np.random.randint(self.min_block_size, max_block_size + 1)
      else:
        block_size = max_block_size
      if interval_size <= block_size:
        # mask entire interval because it is so small, i.e., attach this block to another block
        total_mask_size += interval_size
      else:
        if max_block_size >= self.min_block_size:
          split = np.random.randint(start, end - block_size + 1)  # randomly position this block
        else:
          # this remaining block is too small to be on its own, so attach it to another block
          attach_choices = []
          if start > 0:
            attach_choices.append(start)
          if end < num_patches:
            attach_choices.append(end - block_size)
          split = np.random.choice(attach_choices)
        # split the interval and make place for this new block
        patch_intervals.append((start, split))
        patch_intervals.append((split + block_size, end))
        total_mask_size += block_size
    total_remaining_patches = np.diff(patch_intervals).sum()
    assert total_mask_size + total_remaining_patches == num_patches
    # create the binary mask from blocks and remaining patch intervals
    mask = torch.zeros(num_patches)
    for start, end in patch_intervals:
      mask[start:end] = 1.
    return mask


def local_mask(valid: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Fixed R-relative local-block policy; no generic or whole-beat objective."""
    result = np.zeros((len(valid),40),bool)
    eligible = np.flatnonzero(valid)
    if not len(eligible):
        return result
    target = max(1,int(round(rng.uniform(.4,.55)*len(eligible)*40)))
    current,attempts = 0,0
    center = int(round(125/350*40-.5))
    windows = [(center-18,center-5,5,10),(center-4,center+5,3,7),(center+5,center+24,5,10)]
    while current<target and attempts<max(10,len(eligible)*20):
        attempts += 1
        beat = int(rng.choice(eligible))
        rng.random_sample()  # Fixed local-only event; preserves the native sampler draw.
        rng.randint(3,11)  # Native event-size draw precedes its R-relative block.
        block = np.zeros(40,bool)
        if rng.random_sample()<.8:
            left,right,low,high = windows[int(rng.randint(len(windows)))]
            size = int(rng.randint(low,high+1))
            starts = list(range(left,max(left+1,right-size+1)))
            rng.shuffle(starts)
            for start in starts:
                candidate = np.zeros(40,bool)
                candidate[max(0,start):min(40,start+size)] = True
                if candidate.any() and not (candidate&result[beat]).any():
                    block = candidate
                    break
        if not block.any():
            size = int(rng.randint(3,11))
            starts = [s for s in range(41-size) if not result[beat,s:s+size].any()]
            if starts:
                start = int(rng.choice(starts)); block[start:start+size] = True
        if block.any():
            result[beat] |= block
            current += int(block.sum())
    return result


def global_masks(step: int, seed: int, batch: int, rank: int, world: int):
    """One keep count for the effective batch, and native block sampling per ECG."""
    previous = np.random.get_state()
    np.random.seed(int(np.random.SeedSequence([seed,step,917]).generate_state(1)[0]))
    try:
        sampler = MaskCollator(25,10,.15,.25)
        keep = math.ceil(np.random.uniform(.15,.25)*200)
        enc,pred = [],[]
        for slot in range((rank+1)*batch):
            mask = sampler.sample_mask(keep,200)
            if slot>=rank*batch:
                enc.append(mask.nonzero().squeeze(-1))
                pred.append((1-mask).nonzero().squeeze(-1))
        return torch.stack(enc),torch.stack(pred)
    finally:
        np.random.set_state(previous)

