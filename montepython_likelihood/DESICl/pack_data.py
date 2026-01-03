import json
import numpy as np
def get_wl(data,name1,name2):
    """
    Returns the measured window function.
    (agnostic towards the order of the names in data)
    """
    try:    return np.array(data[f'wl_{name1}_{name2}'])
    except: return np.array(data[f'wl_{name2}_{name1}'])

def get_scale_cuts(data, amin, amax, xmin, xmax):
    """
    Returns scale cuts
    """
    n     = len(amin)
    m     = len(xmin)
    ell   = np.array(data['ell'])
    
    acuts = [np.where((ell<=amax[i])&(ell>=amin[i]))[0] for i in range(n)]
    xcuts = [[np.where((ell<=xmax[j][i])&(ell>=xmin[j][i]))[0] for i in range(n)] for j in range(m)]
    return acuts, xcuts

def pack_cl_wl(data, kapNames, galNames, amin, amax, xmin, xmax):
    """
    Packages data from .json file and returns
    window functions and the data vector.
    
    If kapNames = [k1,k2,...,kn] and galNames = [g1,g2,...,gm] then the 
    data vector is concatenate(Cg1g1,Ck1g1,...,Ckng1,Cg2g2,Ck1g2,...,Ckngm)
    """
    nsamp        = len(galNames)
    acuts, xcuts = get_scale_cuts(data, amin, amax, xmin, xmax)
    wla          = []
    wlx          = []
    odata        = np.array([])
    # cl,wla
    for i,galName in enumerate(galNames):
        wla.append(get_wl(data,galName,galName)[acuts[i],:])

    # wlx 
    for j,kapName in enumerate(kapNames):
        wlx_ = []
        for i,galName in enumerate(galNames): 
            wlx_.append(get_wl(data,kapName,galName)[xcuts[j][i],:])
        wlx.append(wlx_)  
    
    return wla,wlx#,odata
