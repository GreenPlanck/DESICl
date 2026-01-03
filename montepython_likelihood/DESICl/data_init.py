from .mapar_wrapper import BGSLRG_PR4DR6
import numpy as np
import os
import re
from scipy.interpolate import interp1d
from scipy.integrate import quad
import h5py
from plk20_clgg_clkg_cltg.swiftcl import montepython_ISW as ISW_swift
from plk20_clgg_clkg_cltg.limber import montepython_ISW as ISW_limber
import json
from MaPar.ckg_cgg.pack_data import pack_dndz
from .pack_data import pack_cl_wl

def bin_cl(l,cl,bins,cov=None):
    # This function bins l,C_l, and the covariance matrix in given bins in l
    B=[]
    for i in range(1,len(bins)):
        if i!=len(bins)-1:
            a=np.where((l<=bins[i])&(l>bins[i-1]))[0]
        else:
            a=np.where((l<=bins[i])&(l>=bins[i-1]))[0]
        c=np.zeros(len(l))
        c[a]=1./len(a)
        B.append(c)
    #l_binned=np.dot(B,l)
    l_binned = 0.5 * (bins[:-1] + bins[1:])
    cl_binned=np.dot(B,cl)
    if cov is not None:
        cov_binned=np.dot(B,np.dot(cov,np.transpose(B)))
        return l_binned,cl_binned,cov_binned
    else:
        return l_binned,cl_binned

def get_dict_from_hdf5(group, none_flag="NoneValue"):
    d = {}
    for key in group.keys():
        if isinstance(group[key], h5py.Group):
            d[key] = get_dict_from_hdf5(group[key], none_flag=none_flag)
        elif isinstance(group[key], h5py.Dataset):
            data = group[key][()]

            if np.array_equal(data, none_flag):
                d[key] = None
            else:
                d[key] = data
    return d
            


class Data:
    def __init__(self,BGSLRG_PR4DR6):

        self.use_namaster_cov=True
        self.use_namaster_obs = True


        if self.use_mapar:
            # if use_mapar

            self.kapNames = ['PR4']
            self.galNames = ['LRGz1','LRGz2','LRGz3','LRGz4']
            self.model='linear'
            self.snfrac=0.00000000001
            self.jeffreys=False
            self.maximize=True
            self.init_mapar()
        else:
            self.init_data()
            self.init_engine()

    
    def init_data(self):
        self.load_dndz()
        self.load_bin_edges()
        self.init_obs_and_cov()
        self.load_full_dict_and_get_window()
        self.update_obs_and_cov()
        self.build_final_obs_and_cov()
        
  
    def init_engine(self):
        print("preparing the angular power spectrum engine")
        
        z = np.linspace(0.,3,1000)
        self.ntot = []
        for i,_ in enumerate(self.bin_index):
            ntemp = np.zeros((z.shape[0],2))
            ntemp[:,0] = z
            ntemp[:,1] = self.dndz[i](z)
            self.ntot.append(ntemp)
        self.global_ell_for_swift = np.arange(0,1000)
        if self.use_swift:
            self.isw = [ISW_swift(n=self.ntot[i],ell=self.global_ell_for_swift,
                                    path=self.fftlog_path,rsd=self.rsd) for i,_ in enumerate(self.bin_index)]
        else:
            self.isw = [ISW_limber(zmin=0,zmax=2,include_smu=self.include_smu,nonlinear=self.nonlinear),
                    ISW_limber(zmin=0,zmax=2,include_smu=self.include_smu,nonlinear=self.nonlinear),
                    ISW_limber(zmin=0,zmax=2,include_smu=self.include_smu,nonlinear=self.nonlinear),
                    ISW_limber(zmin=0,zmax=2,include_smu=self.include_smu,nonlinear=self.nonlinear)]
        

    def load_dndz(self):

        '''calculate dndz and norm'''
        self.zeff=[0.47,0.625,0.785,0.914]
        self.norm=[0,0,0,0] # irrelevant for swiftcl
       
        # data = np.loadtxt(os.path.join(self.data_directory,'desi9_cmb_clgg_clkg_clTg','main_lrg_pz_dndz_iron_v0.4_dz_0.01.txt')).T
          
        # self.zmin = data[0]
        # self.zmax = data[1]
        # bin1 = data[3]
        # bin2 = data[4]
        # bin3 = data[5]
        # bin4 = data[6]
        # z_centers = (self.zmin + self.zmax) / 2
        # ibin1 = interp1d(z_centers,bin1,kind='cubic',fill_value=np.array([0.]),bounds_error=False)
        # ibin2 = interp1d(z_centers,bin2,kind='cubic',fill_value=np.array([0.]),bounds_error=False)
        # ibin3 = interp1d(z_centers,bin3,kind='cubic',fill_value=np.array([0.]),bounds_error=False)
        # ibin4 = interp1d(z_centers,bin4,kind='cubic',fill_value=np.array([0.]),bounds_error=False)
        
        # dndz1=ibin1
        # dndz2=ibin2
        # dndz3=ibin3
        # dndz4=ibin4
        
        # self.dndz=[dndz1,dndz2,dndz3,dndz4]

        # # swiftcl doesn't need the norm
        # norm1=quad(dndz1,self.zmin[0],self.zmax[-1])[0]
        # norm2=quad(dndz2,self.zmin[0],self.zmax[-1])[0]
        # norm3=quad(dndz3,self.zmin[0],self.zmax[-1])[0]
        # norm4=quad(dndz4,self.zmin[0],self.zmax[-1])[0]
        # self.norm=[norm1,norm2,norm3,norm4]


        
        dndzs     = [np.loadtxt(os.path.join("/Users/zhiyulu/Documents/Science/Cosmology_data/cobaya_likelihood/data/DESI-LRG_x_Planck-PR4_ACT-DR6", f"bgs+lrg_cross_pr4+dr6/{name}_dNdz.txt")) for name in [f'LRGz{i}' for i in self.bin_index]]
        dndz_ = pack_dndz(dndzs)
        
        self.dndz = [
            interp1d(dndz_[:,0],dndz_[:,j+1],
                        kind='linear',fill_value=np.array([0.]),bounds_error=False) for j,_ in enumerate(self.bin_index)
        ]

    def load_bin_edges(self):

        if not np.all(np.diff(self.bin_index) > 0):
            raise ValueError("arange the zbins from low to high, like 1,2,3,4")

        '''define bin edges'''
        self.bin_edge_full = np.array([10, 20, 44, 79, 124, 178, 243, 317, 401, 495, 600])
        
        self.gg_bin_edge = [np.array(self.bin_edge_full[(self.bin_edge_full>=self.gg_min[i])&(self.bin_edge_full<=self.gg_max[i])])
                                        for i in range(len(self.gg_min))]
        self.kg_bin_edge = [np.array(self.bin_edge_full[(self.bin_edge_full>=self.kg_min[i])&(self.bin_edge_full<=self.kg_max[i])])
                                        for i in range(len(self.kg_min))]
        self.tg_bin_edge = [np.array(self.bin_edge_full[(self.bin_edge_full>=self.tg_min[i])&(self.bin_edge_full<=self.tg_max[i])])
                                        for i in range(len(self.tg_min))]
        
        print("gg_bin_edge",self.gg_bin_edge)
        print("kg_bin_edge",self.kg_bin_edge)
        print("tg_bin_edge",self.tg_bin_edge)
    
    def init_obs_and_cov(self):
        '''
        This function loads the data and covariance matrix from polspice and gaussian formula; It's nolonger used. Serve as initilize the dict only.
        '''
        
        with h5py.File(os.path.join(self.data_directory,self.init_data_file), 'r') as hf: 
            L = get_dict_from_hdf5(hf)

        with h5py.File(os.path.join(self.data_directory,self.cross_diag_cov_file), 'r') as hf: 
            Cross_cov = get_dict_from_hdf5(hf)

        '''first do the bin for the cross cov'''
        non_diag_cov={k:{} for k in Cross_cov.keys()}
        # print(self.gg_bin_edge,self.kg_bin_edge,self.tg_bin_edge)
        # print(np.union1d(self.gg_bin_edge,self.kg_bin_edge))
        # print(np.intersect1d(self.gg_bin_edge,self.kg_bin_edge))
        for k in Cross_cov.keys():
            if 'ggi' in k and 'ggj' in k:  a,b = self.gg_bin_edge,self.gg_bin_edge
            elif 'ggi' in k and 'kgj' in k:  a,b = self.gg_bin_edge,self.kg_bin_edge
            elif 'ggi' in k and 'tgj' in k:  a,b = self.gg_bin_edge,self.tg_bin_edge
            elif 'kgi'in k and 'kgj' in k:  a,b = self.kg_bin_edge,self.kg_bin_edge
            elif 'tgi' in k and 'kgj' in k:  a,b = self.tg_bin_edge,self.kg_bin_edge
            elif 'tgi' in k and 'tgj' in k:  a,b = self.tg_bin_edge,self.tg_bin_edge

            '''
            if gg=[from 44 to 317] kg=[from 20 to 124],
            then union_edge = 20, 44, 79, 124, 178, 243, 317
            common_edge = 44, 79, 124
            the cross_cov is only on common_edge, but we need to pad zeros to make shape=(gg.shape,kg.shape)
            We calculate the binned_cov on union_edge
            20 [ell0] 44 [ell1] 79 [ell2] 124 [ell3] 178 [ell4] 243 [ell5] 317, 
            when we do  np.where(np.in1d(union_edge,common_edge))[0] we get idx=[1,2,3]
            !!!apply idx=[1,2,3] to binned_cov and we get ell1,ell2,ell3 which is incorrect!!!!
            becasue what we want is 20 [0] 44 [ell1] 79 [ell2] 124 [0] 178 [0] 243 [0] 317
            so we have to use idx[:-1];
            now with union_edge we get 7*7 cov whose 3*3 part is nonzero according to common_edge;
            finally we have to cut the 7*7 cov into 7*3
            '''
            

            for q in Cross_cov[k].keys():
                match = re.match(r'cl\D*(\d+)\D*(\d+)', q)
                if match:
                    i, j = int(match.group(1)), int(match.group(2))
                
                #input()
                union_edge =  np.union1d(a[i-1],b[j-1])
                common_edge = np.intersect1d(a[i-1],b[j-1])
                idx = np.where(np.in1d(union_edge,common_edge))[0][:-1]
                #print(f'union_edge={union_edge},common_edge={common_edge},idx={idx}')
                aidx = np.where(np.in1d(union_edge,a[i-1]))[0][:-1]
                bidx = np.where(np.in1d(union_edge,b[j-1]))[0][:-1]
                
                
                orignal_cov = np.diag(Cross_cov[k][q])
                ell,_,binned_cov_ = bin_cl(np.arange(0,orignal_cov.shape[0]),
                                np.arange(0,orignal_cov.shape[0]),
                                union_edge,
                                orignal_cov)
                cov_masked = np.zeros_like(binned_cov_)
                cov_masked[np.ix_(idx, idx)] = binned_cov_[np.ix_(idx, idx)]
                binned_cov = cov_masked[np.ix_(aidx, bidx)] 
                #print(q,binned_cov.shape)
                # we don't include include the diag part here, as they are loaded from polspice
                if q not in [f'clkg{i}kg{i}' for i in self.bin_index]:
                    if q not in [f'cltg{i}tg{i}' for i in self.bin_index]:
                        if q not in [f'clgg{i}gg{i}' for i in self.bin_index]:
                            non_diag_cov[k][q] = binned_cov
                            if not self.nonzero_offdiag_cov and 'tg' in q:
                                print(f'you have set cov{q} as 0')
                                non_diag_cov[k][q] = np.zeros_like(binned_cov)
                            

        print(non_diag_cov.keys())
        print("finish initial and bin the cross cov")
        

        '''read and bin the data, the diag part of cov'''
        self.tot_obs={}
        self.tot_cov = {}
        for i in self.bin_index:
            for theory in self.observables:
                ell=L['sky'][f's0{i}'][f'cl{theory}'][:,0]
                cl=L['sky'][f's0{i}'][f'cl{theory}'][:,1]
                cov=L['sky'][f's0{i}'][f'cov_cl{theory}']
                binned_ell_temp,binned_cl,binned_cov = bin_cl(ell,
                                cl,
                                getattr(self,f'{theory}_bin_edge')[i-1],
                                cov)
                self.tot_obs[f'{theory}{i}']=binned_cl
                setattr(self,f'{theory}{i}_binned_ell',binned_ell_temp)
                # ensure we loaded the correct cov(gg,gg),cov(kg,kg),cov(tg,tg)
                if 'gg' not in theory:
                    if 'tg' in theory: self.tot_cov[f'cltg{i}tg{i}']=binned_cov
                    if 'kg' in theory: self.tot_cov[f'clkg{i}kg{i}']=binned_cov
                else:
                    if 't' not in theory or 'k' not in theory: self.tot_cov[f'clgg{i}gg{i}']=binned_cov

        # self.tot_cov.update(non_diag_cov['clggikgj'])
        self.tot_cov.update(non_diag_cov['clggitgj'])
        # self.tot_cov.update(non_diag_cov['clggiggj'])
        # self.tot_cov.update(non_diag_cov['clkgikgj'])
        # self.tot_cov.update(non_diag_cov['cltgitgj'])
        self.tot_cov.update(non_diag_cov['cltgikgj'])

    def load_full_dict_and_get_window(self):

        mapar_data_path = os.path.join(self.data_directory,self.mapar_public_file)
        with open(mapar_data_path, 'r', encoding='utf-8') as f:
            self.mapar_public_data = json.load(f)
        self.mapar_public_ell = np.array(self.mapar_public_data['ell'])
        print("mapar_public_ell",self.mapar_public_ell)

        '''load the pix window and mask window'''
        
        kapNames = ['PR4']
        galNames = [f'LRGz{i}' for i in [1,2,3,4]]
        self.wla,self.wlx = pack_cl_wl(self.mapar_public_data,kapNames,galNames,self.gg_min,self.gg_max,[self.kg_min],[self.kg_max])
        self.pixwin = np.array(self.mapar_public_data['pixwin'])

        if self.sky_cut=='noDES':
            '''use the remeasured clgg data where the overlap with DES is removed; clkg/cltg is the same'''
            gg_noDES_path = os.path.join(self.data_directory,self.gg_noDES_file)
            with open(gg_noDES_path, 'r', encoding='utf-8') as f:
                self.gg_noDES_data = json.load(f)
            self.wla,_ = pack_cl_wl(self.gg_noDES_data,[],galNames,self.gg_min,self.gg_max,[self.kg_min],[self.kg_max])
            self.gg_noDES_ell = np.array(self.gg_noDES_data['ell'])
            print("gg nodes",self.gg_noDES_ell)


        if 'tg' in self.observables:
            tg_data_path = os.path.join(self.data_directory,self.tg_file)
            with open(tg_data_path, 'r', encoding='utf-8') as f:
                self.tg_data = json.load(f)
            _,self.wltg = pack_cl_wl(self.tg_data,['PR4TT'],galNames,self.gg_min,self.gg_max,[self.tg_min],[self.tg_max])
            self.tg_ell=np.array(self.tg_data['ell'])

    def update_obs_and_cov(self):
    
        #print(self.gg_min,self.gg_max,'\n',mapar_ell,idx_gg_mapar)
        for i,bin_index_i in enumerate(self.bin_index):
            if self.sky_cut=='noDES':
                idx_gg_mapar_i = np.where((self.gg_noDES_ell>self.gg_bin_edge[bin_index_i-1][0])&(self.gg_noDES_ell<self.gg_bin_edge[bin_index_i-1][-1]))[0]
            else:
                idx_gg_mapar_i = np.where((self.mapar_public_ell>self.gg_bin_edge[bin_index_i-1][0])&(self.mapar_public_ell<self.gg_bin_edge[bin_index_i-1][-1]))[0]
            
            idx_kg_mapar_i = np.where((self.mapar_public_ell>self.kg_bin_edge[bin_index_i-1][0])&(self.mapar_public_ell<self.kg_bin_edge[bin_index_i-1][-1]))[0]
            if 'tg' in self.observables:
                idx_tg_mapar_i = np.where((self.tg_ell>self.tg_bin_edge[bin_index_i-1][0])&(self.tg_ell<self.tg_bin_edge[bin_index_i-1][-1]))[0]

            if self.use_namaster_obs:
                '''replace the polspice obs with namaster obs'''
                if self.sky_cut=='noDES':
                #if False:
                    self.tot_obs[f'gg{bin_index_i}'] = np.array(self.gg_noDES_data[f'cl_LRGz{bin_index_i}_LRGz{bin_index_i}'])[idx_gg_mapar_i]
                else:
                    self.tot_obs[f'gg{bin_index_i}'] = np.array(self.mapar_public_data[f'cl_LRGz{bin_index_i}_LRGz{bin_index_i}'])[idx_gg_mapar_i]
                self.tot_obs[f'kg{bin_index_i}'] = np.array(self.mapar_public_data[f'cl_PR4_LRGz{bin_index_i}'])[idx_kg_mapar_i]
                if 'tg' in self.observables:
                    self.tot_obs[f'tg{bin_index_i}'] = np.array(self.tg_data[f'cl_PR4TT_LRGz{bin_index_i}'])[idx_tg_mapar_i]
            
            if self.use_namaster_cov:
                '''replace the polspice cov with namaster cov'''
                for j,bin_index_j in enumerate(self.bin_index):
                    if self.sky_cut=='noDES':
                        idx_gg_mapar_j = np.where((self.gg_noDES_ell>self.gg_bin_edge[bin_index_j-1][0])&(self.gg_noDES_ell<self.gg_bin_edge[bin_index_j-1][-1]))[0]
                    else:
                        idx_gg_mapar_j = np.where((self.mapar_public_ell>self.gg_bin_edge[bin_index_j-1][0])&(self.mapar_public_ell<self.gg_bin_edge[bin_index_j-1][-1]))[0]
                    idx_kg_mapar_j = np.where((self.mapar_public_ell>self.kg_bin_edge[bin_index_j-1][0])&(self.mapar_public_ell<self.kg_bin_edge[bin_index_j-1][-1]))[0]
                    if 'tg' in self.observables:
                        idx_tg_mapar_j = np.where((self.tg_ell>self.tg_bin_edge[bin_index_j-1][0])&(self.tg_ell<self.tg_bin_edge[bin_index_j-1][-1]))[0]

                    if j>=i:
                        if self.sky_cut=='noDES':
                        #if False:
                            self.tot_cov[f'clgg{bin_index_i}gg{bin_index_j}'] = np.array(self.gg_noDES_data[f'cov_LRGz{bin_index_i}_LRGz{bin_index_i}_LRGz{bin_index_j}_LRGz{bin_index_j}'])[np.ix_(idx_gg_mapar_i, idx_gg_mapar_j)]
                        else:
                            self.tot_cov[f'clgg{bin_index_i}gg{bin_index_j}'] = np.array(self.mapar_public_data[f'cov_LRGz{bin_index_i}_LRGz{bin_index_i}_LRGz{bin_index_j}_LRGz{bin_index_j}'])[np.ix_(idx_gg_mapar_i, idx_gg_mapar_j)]
                        self.tot_cov[f'clkg{bin_index_i}kg{bin_index_j}'] = np.array(self.mapar_public_data[f'cov_PR4_LRGz{bin_index_i}_PR4_LRGz{bin_index_j}'])[np.ix_(idx_kg_mapar_i, idx_kg_mapar_j)]
                        if 'tg' in self.observables:
                            self.tot_cov[f'cltg{bin_index_i}tg{bin_index_j}'] = np.array(self.tg_data[f'cov_PR4TT_LRGz{bin_index_i}_PR4TT_LRGz{bin_index_j}'])[np.ix_(idx_tg_mapar_i, idx_tg_mapar_j)]
                        
                        self.tot_cov[f'clgg{bin_index_j}gg{bin_index_i}'] = self.tot_cov[f'clgg{bin_index_i}gg{bin_index_j}'].T
                        self.tot_cov[f'clkg{bin_index_j}kg{bin_index_i}'] = self.tot_cov[f'clkg{bin_index_i}kg{bin_index_j}'].T
                        if 'tg' in self.observables:
                            self.tot_cov[f'cltg{bin_index_j}tg{bin_index_i}'] = self.tot_cov[f'cltg{bin_index_i}tg{bin_index_j}'].T
                
                    self.tot_cov[f'clgg{bin_index_i}kg{bin_index_j}'] = np.array(self.mapar_public_data[f'cov_PR4_LRGz{bin_index_j}_LRGz{bin_index_i}_LRGz{bin_index_i}'])[np.ix_(idx_kg_mapar_j,idx_gg_mapar_i)].T
                    # cov[ggitgj] and cov[kgtgj] are loaded before. They are not from namaster code. So let's set them zero by setting "nonzero_offdiag_cov"=0
                    
                

    def build_final_obs_and_cov(self):
                
                    
        '''arange the cov blocks into a big matrix; and the observables into an array'''
        variables = [f"{obs}{i}" for i in self.bin_index for obs in self.observables]
        print('following variables in data',variables)
        
        n_var = len(variables)
        # initialize the block matrix
        blocks = [[None for _ in range(n_var)] for _ in range(n_var)]
        for i, var_i in enumerate(variables):
            for j, var_j in enumerate(variables):
                # 构建可能的 key 名称
                key1 = f'cl{var_i}{var_j}'
                key2 = f'cl{var_j}{var_i}' 
                
                if key1 in self.tot_cov:
                    blocks[i][j] = self.tot_cov[key1]
                elif key2 in self.tot_cov:
                    blocks[i][j] = self.tot_cov[key2].T
                else:
                    raise KeyError(f'Missing key for ({var_i}, {var_j})')
                print(key1,key2,blocks[i][j].shape)
        
        big_cov = np.block(blocks)            
        big_obs = np.concatenate([self.tot_obs[f'{v}'] for v in variables])

        self.tot_obs = big_obs
        self.inv_tot_cov = np.linalg.inv(big_cov)

        for theory in self.observables:
            print(f'{theory} ell:',[getattr(self,f'{theory}{i}_binned_ell') for i in self.bin_index])

        print("You have used these variables")
        print(variables)
        snr = np.sqrt(self.tot_obs@self.inv_tot_cov@self.tot_obs)
        print(f"SNR:{snr}")
        print("end of initiallize")
        self.first_evaluation = True

        print("========================")


        
        
    def init_mapar(self):

        
        user_setting_dict = {}
        for name in ['data_base_path','model','snfrac','jeffreys','maximize']:
            if hasattr(self, name):
                user_setting_dict[name] = getattr(self, name)
                
        self.likelihood_defaults = {
            'linear': {
                #'kapNames': ['PR4','DR6'],
                #'galNames': ['LRGz2','LRGz3','LRGz4'],
                'kapNames': self.kapNames,
                'galNames': self.galNames,
                'amin': [124,79,79,79],
                'amax': [178,178,243,243],
                'xmin': [[20,20,20,20]],
                'xmax': [[178,178,243,243]],
                'fidSN': [4.07e-6,2.25e-6, 2.05e-6, 2.25e-6],
                'snfrac':  0.00000000001,
                'fidsmag': [1.,1.,1.,1.],
                'fida0':  [0.,0.,0.,0.],
                'a0prior': [0.0000000001,0.0000000001,0.0000000001,0.0000000001],
                'fidaX':  [0.,0.,0.,0.],
                'aXprior': [0.0000000001,0.0000000001,0.0000000001,0.0000000001],
                'nuisance': ['b1','smag'],
                'chenprior': False,
                'maximize': True,
                },
            'heft': {
                'kapNames': self.kapNames,
                'galNames': self.galNames,
                'amin': [79,79,79,79],
                'amax': [600,600,600,600],
                'xmin': [[20,20,20,20],[44,44,44,44]],
                'xmax': [[600,600,600,600],[600,600,600,600]],
                'fidSN': [4.07e-6, 2.25e-6, 2.05e-6, 2.25e-6],
                'fidsmag': [1.,1.,1.,1.],
                'fida0':  [0.,0.,0.,0.],
                'a0prior': [50.,50.,50.,50.],
                'fidaX':  [0.,0.,0.,0.],
                'aXprior': [2.,2.,2.,2.],
                'nuisance': ['b1','b2','bs','smag'],
                'chenprior': True,
                }
            }

        
        #self.calculator = BGSLRG_PR4DR6(user_setting_dict)
        BGSLRG_PR4DR6.__init__(self,user_setting_dict)

    