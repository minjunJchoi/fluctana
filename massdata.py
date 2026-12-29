import numpy as np
from scipy.interpolate import griddata

# functions to massage the raw data including data from bad channels.

def fill_bad_channel(pdata, rpos, zpos, good_channels, cutoff):
    # cutoff = 0.0345 [m]
    # ## fake data
    # dist = np.sqrt((rpos - 1.8)**2 + (zpos - 0)**2)
    # pdata = 0.1*(1 - (dist/0.5)**2)
    # pdata = pdata * good_channels

    # do not change the input data
    pdata = np.copy(pdata)

    # remove NaN
    pdata[np.isnan(pdata)] = 0
    
    # recovery
    for c in range(pdata.size):
        if good_channels[c] == 0:
            dist = np.sqrt((rpos - rpos[c])**2 + (zpos - zpos[c])**2)
            dfct = np.exp(-2*(dist/cutoff)**4) * good_channels
            pdata[c] = np.sum(pdata * dfct)/np.sum(dfct)

    return pdata

def interp_pdata(pdata, rpos, zpos, istep, imethod, aspect_ratio=1.3):
    # interpolation
    # istep = 0.002 [m] radial resolution 
    # imethod = 'cubic'
    # aspect ratio is the ratio between vertical channel spacing and radial channel spacing

    ri = np.arange(np.min(rpos), np.max(rpos) + istep, istep)
    zi = np.arange(np.min(zpos), np.max(zpos) + istep*aspect_ratio, istep*aspect_ratio)
    ri, zi = np.meshgrid(ri, zi)
    pi = griddata((rpos,zpos), pdata, (ri,zi), method=imethod)

    return ri, zi, pi

def nanmedian_filter(A, size=5):
    """
    Perform 2D median filtering on array A, ignoring NaNs.

    Parameters:
    - A: 2D numpy array
    - size: scalar or tuple of 2 ints, size of the median filter window (must be odd)

    Returns:
    - M: filtered array, same shape as A
    """
    n1, n2 = np.broadcast_to(size, 2)

    # add NaN edges, and view all n1 x n2 windows at once
    pA = np.pad(np.asarray(A, dtype=float), ((n1//2, n1 - 1 - n1//2), (n2//2, n2 - 1 - n2//2)), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(pA, (n1, n2))
    windows = np.sort(windows.reshape(A.shape + (n1*n2,)), axis=-1) # NaNs are at the end

    # median of cnt valid values; NaN if there is no valid value
    cnt = np.sum(~np.isnan(windows), axis=-1)[..., None]
    m1 = np.take_along_axis(windows, np.maximum(cnt - 1, 0)//2, axis=-1)
    m2 = np.take_along_axis(windows, cnt//2, axis=-1)

    return ((m1 + m2)/2)[..., 0]
