import numpy as np
from scipy import signal
import os
import math
import itertools

import pickle 

import matplotlib.pyplot as plt


def skewness(x, detrend=1):
    if detrend == 1:
        x = signal.detrend(x, type='linear')

    nx = (x - np.mean(x)) / np.std(x - np.mean(x))
    skew = np.mean(nx**3) / np.mean(nx**2)**(3.0/2.0)

    return skew


def kurtosis(x, detrend=1):
    if detrend == 1:
        x = signal.detrend(x, type='linear')

    nx = (x - np.mean(x)) / np.std(x - np.mean(x))
    kurt = np.mean(nx**4) / np.mean(nx**2)**2 

    return kurt


# def hurst(t, x, bins=30, detrend=1, fitrange=[10,1000], **kwargs):
#     # R/S method for fGm
#     # (generalized hurst exponent for fBm)
#     # axis
#     bsize = int(1.0*len(t)/bins)
#     ax = np.floor( 10**(np.arange(1.0, np.log10(bsize), 0.01)) )

#     ers = np.zeros((bins, len(ax)))

#     for b in range(bins):
#         idx1 = b*bsize
#         idx2 = idx1 + bsize

#         sx = x[idx1:idx2]

#         if detrend == 1:
#             sx = signal.detrend(sx, type='linear')

#         for i in range(len(ax)):
#             ls = int( ax[i] ) # length of each sub-region
#             ns = int( 1.0*ax[-1]/ls ) # number of sub-region

#             delta = np.zeros((ls + 1, 1))
#             for j in range(ns):
#                 jdx1 = j*ls
#                 jdx2 = jdx1 + ls

#                 ssx = sx[jdx1:jdx2]

#                 delta[1:,0] = np.cumsum(ssx) - np.cumsum(np.ones(ls))*sum(ssx)/ls

#                 r = np.max(delta) - np.min(delta)
#                 s = np.sqrt(np.sum(ssx**2)/ls - (np.sum(ssx)/ls)**2)

#                 ers[b,i] = ers[b,i] + r/s/ns

#     # time lag axis
#     dt = t[1] - t[0]
#     tax = ax*dt*1e6 # [us]
#     # ERS
#     mean_ers = np.mean(ers, 0)
#     std_ers = np.std(ers, axis=0)

#     ptime = tax # time lag [us]
#     pdata = mean_ers
#     fidx = (fitrange[0] <= ptime) * (ptime <= fitrange[1])
#     fit = np.polyfit(np.log10(ptime[fidx]), np.log10(pdata[fidx]), 1)
#     fit_data = 10**(fit[1])*ptime**(fit[0])

#     # Hurst exponent
#     hurst_exp = fit[0]

#     return tax, mean_ers, std_ers, hurst_exp, fit_data


def hurst(t, x, bins=30, detrend=0, fitrange=[10,1000], **kwargs):
    # standard hurst exponent estimation using the R/S method for stationary processes such as fGm
    # generalized hurst exponent estimation using structure function analysis for non-stationary processes such as fBm
    # structure function analysis tells whether the process is stationary or not

    # axis
    bsize = int(1.0*len(t)/bins)
    # ax = np.floor( 10**(np.arange(1.0, np.log10(bsize), 0.01)) )
    ax = np.unique(np.int32(10**np.arange(np.log10(5), np.log10(bsize), 0.05)))

    ers = np.zeros((bins, len(ax)))

    for b in range(bins):
        idx1 = b*bsize
        idx2 = idx1 + bsize

        sx = x[idx1:idx2]

        if detrend == 1:
            sx = signal.detrend(sx, type='linear')

        for i in range(len(ax)):
            ls = int( ax[i] ) # length of each sub-region
            ns = int( 1.0*ax[-1]/ls ) # number of sub-region

            ssx = np.reshape(sx[0:ns*ls], (ns, ls)) # each row is a sub-region

            delta = np.zeros((ns, ls + 1))
            delta[:,1:] = np.cumsum(ssx, 1) - np.arange(1, ls + 1)*np.sum(ssx, 1, keepdims=True)/ls

            r = np.max(delta, 1) - np.min(delta, 1)
            s = np.sqrt(np.sum(ssx**2, 1)/ls - (np.sum(ssx, 1)/ls)**2)

            ers[b,i] = np.mean(r/s)

    # time lag axis
    dt = t[1] - t[0]
    tax = ax*dt*1e6 # [us]

    # ERS
    mean_ers = np.mean(ers, 0)
    std_ers = np.std(ers, axis=0)

    # Fit
    fidx = (fitrange[0] <= tax) * (tax <= fitrange[1])
    fit = np.polyfit(np.log10(tax[fidx]), np.log10(mean_ers[fidx]), 1)
    fit_data = 10**(fit[1])*tax**(fit[0])

    # Hurst exponent
    hurst_exp = fit[0]

    return tax, mean_ers, std_ers, hurst_exp, fit_data

def plot_strc_func(tax, Sqt, qs, fit_list, fitrange=[10,1000]):
    fidx = (fitrange[0] <= tax) * (tax <= fitrange[1])

    # Prepare figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))

    zs = np.zeros(len(qs))
    for j, q in enumerate(qs):
        ax1.plot(tax, Sqt[j,:], 'o-', label=f'S(q={q})')
        fit = fit_list[j]
        zs[j] = fit[0]

        ax1.plot(tax[fidx], 10**(fit[1]) * tax[fidx]**(fit[0]), '--', color='k', label=f'Slope at q={q}: {fit[0]:.4f}')

    ax1.set_xlabel('Time lag [us]')
    ax1.set_ylabel('S(q)')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_title(f'Structure function')

    ax2.plot(qs, zs, 's-')
    fit = np.polyfit(qs, zs, 1)
    ax2.plot(qs, fit[0]*qs + fit[1], '--', color='k', label=f'Hurst exponent: {fit[0]:.4f}')
    ax2.legend()
    ax2.set_xlabel('q')
    ax2.set_ylabel('qH(q)')
    ax2.set_title(f'Hurst exponent')
    plt.tight_layout()
    plt.show()  

def gen_hurst(t, x, qrange=[0.5, 5.0], fitrange=[10,1000], rescale=True, verbose=False):
    ## Structure function method 
    dt = t[1] - t[0] # time step [sec]

    # Rescale the data
    if rescale:
        x = (x - np.mean(x))/np.std(x)  # normalize the data to have zero mean and unit variance

    # Array of the order of the structure function
    qs = np.arange(qrange[0], qrange[1]+0.5, 0.5) 

    # # Array of the delay time index 
    idx1 = 1
    idx2 = int(len(x)/2 - 20)
    ax = np.unique(np.int32(10**np.arange(np.log10(idx1), np.log10(idx2)+0.05, 0.05)))

    # Array of time delay [us]
    tax = ax * dt * 1e6 

    # Identify fit range index 
    fidx = (fitrange[0] <= tax) * (tax <= fitrange[1])

    # Array of Slope 
    zs = np.zeros(len(qs))
    
    # Structure function array
    Sqt = np.zeros((len(qs), len(ax))) 
    rescaled_Sqt = np.zeros((len(qs), len(ax))) 
    fit_list = []
    for j, q in enumerate(qs):
        for i, d in enumerate(ax):
            # the structure function
            Sqt[j,i] = np.mean(np.abs(x[int(d):] - x[:-int(d)])**q)

        # Fit and get the slope
        fit = np.polyfit(np.log10(tax[fidx]), np.log10(Sqt[j,fidx]), 1)
        zs[j] = fit[0]
        fit_list.append(fit)

        # Take 1/q power of Sqt for mean_S and std_S
        rescaled_Sqt[j,:] = Sqt[j,:]**(1/q) 

    mean_S = np.mean(rescaled_Sqt, axis=0)  # average over q
    std_S = np.std(rescaled_Sqt, axis=0)  # standard deviation over q

    # Get fit of averaged SF
    fit = np.polyfit(np.log10(tax[fidx]), np.log10(mean_S[fidx]), 1)
    fit_list.append(fit)

    # Fit the slope with respect to q
    fit = np.polyfit(qs, zs, 1)
    hurst_exp = fit[0]

    if verbose:
        plot_strc_func(tax, Sqt, qs, fit_list, fitrange=fitrange)

    return tax, qs, Sqt, mean_S, std_S, fit_list, hurst_exp 

def bp_prob(x, d=6, bins=1):
    # BP_probability
    nst = math.factorial(d) # number of possible states
    ax = np.arange(nst) + 1 # state number

    bsize = int(1.0*len(x)/bins)
    # print('For an accurate estimation of the probability, bsize {:g} should be considerably larger than nst {:g}'.format(bsize, nst))

    # possible orders; each order is expressed by one integer, e.g. (0,2,1) with d=3 -> 0*9 + 2*3 + 1
    orders = np.array(list(itertools.permutations(np.arange(d))))
    digit = d**np.arange(d-1, -1, -1)
    codes = np.dot(orders, digit) # in ascending order

    # calculate permutation probability
    val = np.zeros((nst, bins))

    for b in range(bins):
        idx1 = b*bsize
        idx2 = idx1 + bsize

        sx = x[idx1:idx2]

        jnum = len(sx) - d + 1
        ssx = np.lib.stride_tricks.sliding_window_view(sx, d) # ssx[j,:] = sx[j:(j+d)]

        sso = np.argsort(ssx, axis=1)
        bingo = np.searchsorted(codes, np.dot(sso, digit)) # state index of each j
        val[:, b] = np.bincount(bingo, minlength=nst)/jnum

    pi = np.mean(val, 1) # bin averaged pi
    pierr = np.std(val, 1)

    # sort
    pio = np.argsort(-pi)
    val = pi[pio]     # bin averaged sorted pi
    std = pierr[pio]

    return ax, val, std


def ns_entropy(pi):
    nst = len(pi)
    pinz = pi[pi != 0] # to avoid blow up in entropy calculation
    spi = np.sum(-pinz * np.log(pinz)) # Shannon entropy
    nsent = spi/np.log(nst) # normalized Shannon entropy

    return nsent


def js_complexity(pi):
    # Jensen Shannon complexity with a given probability [Rosso PRL 2007]
    nst = len(pi)

    nsent = ns_entropy(pi)
    spi = nsent * np.log(nst) # Shannon entropy

    pe = 1.0*np.ones(nst)/nst
    spe = np.sum(-pe * np.log(pe))

    pieh = (pi + pe)/2.0
    spieh = np.sum(-pieh * np.log(pieh))

    # Jensen Shannon complexity
    jscom = -2.0*(spieh - spi/2.0 - spe/2.0)/((nst + 1.0)/nst*np.log(nst+1.0) - 2.0*np.log(2.0*nst) + np.log(nst))*nsent

    return jscom


def ch_measure(pi):
    # Jensen Shannon complexity, normalized Shannon entropy measure with a given BP probability [Rosso PRL 2007]
    # chaotic : moderate C and H, above fBm
    # stochastic : low C and high H, below fBm

    # normalized Shannon entropy
    nsent = ns_entropy(pi)

    # Jensen Shannon complexity
    jscom = js_complexity(pi)

    return jscom, nsent


def lmc_complexity(pi, nst):
    pe = np.ones(nst)/nst

    pinz = pi[pi != 0] # to avoid blow up in log
    nent = -1.0/np.log(nst)*np.sum(pinz * np.log(pinz))

    diseq = np.sum((pi - pe)**2)

    clmc = diseq*nent

    return clmc, nent


def complexity_limits(d):
    nst = math.factorial(d)

    pval = np.arange(1.0/nst,1,0.001)
    Hone = -1.0/np.log(nst)*(pval * np.log(pval) + (1.0-pval)*np.log((1.0-pval)/(nst-1.0)))
    Cone = np.zeros(len(Hone))
    for i in range(len(Hone)):
        pi = np.zeros(nst)
        pi[0] = pval[i]
        pi[1:] = (1.0 - pval[i])/(nst - 1.0)
        Cone[i] = js_complexity(pi)
    # plt.plot(Hone, Cone, 'k')

    Htwo = np.array([1])
    Ctwo = np.array([0])
    for n in range(nst-1):
        pmin = np.arange(0.001,1.0/(nst-n),0.001)
        # pmin = np.arange(0.001,0.1,0.001)
        Hext = -1.0/np.log(nst)*(pmin * np.log(pmin) + (1.0-pmin)*np.log((1.0-pmin)/(nst-n-1.0)))
        Cext = np.zeros(len(Hext))
        for i in range(len(Hext)):
            pi = np.zeros(nst)
            pi[0:n] = 0
            pi[n:(n+1)] = pmin[i]
            pi[(n+1):] = (1.0 - pmin[i])/(nst - n - 1.0)
            Cext[i] = js_complexity(pi)
        # plt.plot(Hext, Cext, 'k')
        Htwo = np.concatenate((Htwo, Hext), axis=0)
        Ctwo = np.concatenate((Ctwo, Cext), axis=0)
    idx = np.argsort(Htwo)
    Htwo = Htwo[idx]
    Ctwo = Ctwo[idx]

    return Hone, Cone, Htwo, Ctwo


def fbm_fgn_locus(d, data_dir=os.path.dirname(os.path.abspath(__file__))):
    try:
        with open('{:s}/chdata/ch_fbm_fgn_d{:d}.pkl'.format(data_dir, d), 'rb') as f:
            [c_fbm, h_fbm, c_fgn, h_fgn] = pickle.load(f)
    except:
        [c_fbm, h_fbm, c_fgn, h_fgn] = [0,0,0,0]

    return c_fbm, h_fbm, c_fgn, h_fgn


def ch_bdry(d):
    # calculate complexity limits
    h_one, c_one, h_two, c_two = complexity_limits(d)
    # load fbm, fgn locus
    c_fbm, h_fbm, c_fgn, h_fgn = fbm_fgn_locus(d)
    # find c_max, c_min lines
    if c_one[20] > c_two[20]:
        h_max = h_one
        c_max = c_one
        h_min = h_two
        c_min = c_two
    else:
        h_max = h_two
        c_max = c_two
        h_min = h_one
        c_min = c_one
    # find c_cen line
    h_cen = np.append(h_fbm, h_fgn)
    c_cen = np.append(c_fbm, c_fgn)
    odx = np.argsort(h_cen)
    h_cen = h_cen[odx]
    c_cen = c_cen[odx]

    return h_min, c_min, h_max, c_max, h_cen, c_cen


def complexity_rescale(entp, comp, h_min, c_min, h_max, c_max, h_cen, c_cen):
    # find c_cen values at given entropy values
    c0 = np.interp(entp, h_cen, c_cen)
    # use c_max values for norm. amplitude
    norm = np.interp(entp, h_max, c_max)
    # for complexity lower than c0, use c_min values 
    ndx = comp - c0 < 0 
    norm[ndx] = np.interp(entp[ndx], h_min, c_min)
    norm = np.abs(norm - c0)
    # rescaled complexity
    rs_comp = (comp - c0)/norm

    return rs_comp


def fisher_measure(pi):
    # fisher information measure
    if ns_entropy(pi) == 0:
        f0 = 1.0
    else:
        f0 = 1.0/2.0

    fim = f0*np.sum( ( np.sqrt(pi[1:]) - np.sqrt(pi[:-1]) )**2 )

    return fim


def intermittency(t, x, bins=20, overlap=0.2, qstep=0.3, fitrange=[20.0,100.0], verbose=True, **kwargs):
    # intermittency parameter from multi-fractal analysis [Carreras PoP 2000]
    # this ranges from 0 (mono-fractal) to 1
    # add D fitting later

    # axis
    qax = np.arange(-2,8,qstep) # order axis
    N = len(x)
    Tmax = int( N/(bins - overlap*(bins - 1.0)) ) # minimum bin -> maximum data length
    Tax = np.floor( 10**(np.arange(1, np.log10(Tmax), 0.1)) ) # sub-data length axis
    nTax = Tax/N # normalized axis

    # data dimension
    eTq = np.zeros((len(Tax), len(qax)))
    K = np.zeros(len(qax))
    C = np.zeros(len(qax))
    D = np.zeros(len(qax))

    # first axes
    # x = signal.detrend(x, type='linear')

    if verbose:
        fig = plt.figure(facecolor='w', figsize=(8,12))
        plt.subplots_adjust(bottom = 0.05, top = 0.95, hspace = 0.5, wspace = 0.3)
        axes1 = plt.subplot(5,1,1)
        plt.plot(t, x)
        plt.xlabel('Time [s]')

    ndxe = (x - np.mean(x))**2 / np.mean((x - np.mean(x))**2) # Eq.(7)

    for t, T in enumerate(Tax): # loop over different length T
        bins = int( N/(T - overlap*(T-1)) ) # number of bins with length T

        eT = np.zeros(bins)
        bstep = int(T*(1 - overlap))
        for j in range(bins):
            idx1 = j*bstep
            idx2 = int(idx1 + T)

            eT[j] = np.mean(ndxe[idx1:idx2]) # Eq.(9)

        # calculate moments
        for k, q in enumerate(qax):
            eTq[t, k] = np.mean(eT**(q)) # Eq.(10)

    # second axes
    if verbose: plt.subplot(5,1,2)
    # calculate K
    for k, q in enumerate(qax):
        if verbose: plt.plot(nTax, eTq[:,k], 'o')

        # fit range
        nT1 = fitrange[0]/N
        nT2 = fitrange[1]/N
        idx = (nT1 < nTax) * (nTax < nT2)

        lx = np.log(nTax[idx])
        ly = np.log(eTq[idx,k])

        fit = np.polyfit(lx, ly, 1)
        fit_func = np.poly1d(fit)
        K[k] = -fit[0]

        fx = np.arange(nTax.min(), nTax.max(), 1.0/N)
        fy = np.exp(fit_func(np.log(fx)))
        if verbose:
            plt.plot(fx, fy)

            plt.axvline(x=nT1, color='r')
            plt.axvline(x=nT2, color='r')

    if verbose:
        plt.title('Linear fit of loglog plot is -K(q)')
        plt.xlabel('T/N')
        plt.ylabel('eTq moments')
        plt.xscale('log')
        plt.yscale('log')

        # third axes
        plt.subplot(5,1,3)
        plt.plot(qax, K, '-o')
        plt.xlabel('q')
        plt.ylabel('K(q)')

    # calculate C and D
    for k, q in enumerate(qax):
        if (0.9 <= q) and (q <= 1.1):
            Kgrad = np.gradient(K, qax[1] - qax[0])
            C[k] = Kgrad[k]

            intmit = C[k]
            if verbose:
                print('C({:g}) intermittency parameter is {:g}'.format(q, intmit))
        else:
            C[k] = K[k] / (q - 1)

        D[k] = 1 - C[k]

    if verbose:
        # fourth axes
        plt.subplot(5,1,4)
        plt.plot(qax, C, '-o')
        plt.xlabel('q')
        plt.ylabel('C(q)')

        # fifth axes
        plt.subplot(5,1,5)
        plt.plot(qax, D, '-o')
        plt.xlabel('q')
        plt.ylabel('D(q)')

        plt.show()

    return intmit
