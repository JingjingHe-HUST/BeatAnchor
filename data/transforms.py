import numpy as np
from scipy import signal


def interpolate_NaNs_(x):  # x: (channel_size, num_channels)
  # this transformation is in-place
  nan_mask = np.isnan(x)
  for index, contains_nans in enumerate(nan_mask.any(axis=0)):
    if contains_nans:
      mask = nan_mask[:, index]
      x[mask, index] = np.interp(
        np.flatnonzero(mask),
        np.flatnonzero(~mask),
        x[~mask, index])
  return x


def normalize_(x, mean_std=None, eps=0):  # x: (channel_size, num_channels)
  # this transformation is in-place
  if mean_std is None:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
  else:
    mean, std = mean_std
  x -= mean
  x /= std + eps
  return x


def highpass_filter(x, fs):  # x: (channel_size, num_channels)
  dtype = x.dtype
  [b, a] = signal.butter(4, 0.5, btype='highpass', fs=fs)
  x = signal.filtfilt(b, a, x, axis=0)
  x = x.astype(dtype)
  return x


def resample(x, channel_size):  # x: (channel_size, num_channels)
  dtype = x.dtype
  x = signal.resample(x, channel_size, axis=0)
  x = x.astype(dtype)
  return x


def random_crop(x, size):  # x: (channel_size, num_channels)
  start = np.random.randint(len(x) - size + 1)
  x = x[start:start + size]
  return x


MEAN = [.023,.015,-.007,-.019,.004,.014,-.018,-.004,.002,.017,.022,.022]
STD = [.155,.158,.166,.133,.143,.141,.207,.282,.284,.253,.222,.197]
ORDER = [0,1,2,3,5,4,6,7,8,9,10,11]


def global_preprocess(raw: np.ndarray) -> np.ndarray:
    """Official preprocessing, including the preprocessed float16 dump arithmetic."""
    x = np.array(raw, copy=True)
    if x.shape != (5000,12):
        raise ValueError(f'Expected source-order raw [5000,12], received {x.shape}.')
    interpolate_NaNs_(x)
    normalize_(x, mean_std=(np.array([MEAN], np.float16), np.array([STD], np.float16)))
    x.clip(-5,5,out=x)
    x = x[:,ORDER].transpose().astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Global preprocessing produced nonfinite data; check all-missing leads.')
    return x


def beat_preprocess(raw: np.ndarray) -> np.ndarray:
    x = np.array(raw, dtype=np.float32, copy=True)
    for lead in range(12):
        good = np.isfinite(x[:,lead])
        if not good.all():
            x[~good,lead] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), x[good,lead]) if good.any() else 0.
    x -= np.array([MEAN],np.float32)
    x /= np.array([STD],np.float32)
    return np.clip(x,-5,5)[:,ORDER].transpose().copy()

