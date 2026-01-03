import numpy as np
import sys, os, json
from cobaya.likelihoods.base_classes import InstallableLikelihood
from MaPar.ckg_cgg import limb 
from MaPar.ckg_cgg import gaussLike
from MaPar.ckg_cgg.pack_data import pack_cl_wl,pack_cov,pack_dndz
from plk20_clgg_clkg_clTg.swiftcl import montepython_ISW as ISW_swift
from scipy.interpolate import interp1d



default_url = "https://zenodo.org/records/15307488/files/"
default_dataset = "bgs+lrg_cross_pr4+dr6"
default_file_root = "DESI-LRG_x_Planck-PR4_ACT-DR6"



kval = np.logspace(np.log10(0.005),np.log10(5.),200) #h/Mpc
zinterp = np.linspace(0,1300,5000)

class BGSLRG_PR4DR6(InstallableLikelihood):
    """
    likelihood
    """
    install_options: dict = {
        "download_url": f"{default_url}{default_dataset}.tgz",
        "data_path": default_file_root
    }


    def initialize(self):
        super().initialize()
        print("do we initizalize everytime?=========")
        # set defaul value
        if not hasattr(self,'data_base_path'): self.data_base_path=None
        if not hasattr(self,'model'): self.model='linear'
        if not hasattr(self,'snfrac'): self.snfrac=0.3
        if not hasattr(self,'jeffreys'): self.jeffreys=False
        if not hasattr(self,'maximize'): self.maximize=True
        
        
        if self.data_base_path is None:
            if self.packages_path:
                self.data_base_path = self.get_path(self.packages_path)
            else:
                self.data_base_path = os.path.abspath(os.path.dirname(__file__))
        #print("base path", self.data_base_path,flush=True)
        #
        if not (self.model in self.likelihood_defaults.keys()):
            raise RuntimeError(f'model must be one of {likelihood_defaults.keys()}')
        self.settings = self.likelihood_defaults[self.model]
        for atr in self.settings.keys():
            if hasattr(self, atr): self.settings[atr] = getattr(self, atr)
        
        
            
        #
        # def background(thy_args,zs):
        #     pp      = self.provider
        #     thermo  = pp.get_CLASS_thermodynamics()
        #     bkgrnd  = pp.get_CLASS_background()
        #     h       = bkgrnd['H [1/Mpc]'][-1]*2.99792458e3
        #     zstar   = thermo['z'][np.argmin(np.abs(np.array(thermo['x_e']) - 0.5))]
        #     chistar = np.interp(zstar,bkgrnd['z'][::-1],bkgrnd['comov. dist.'][::-1])*h
        #     Ez  = np.interp(zs,bkgrnd['z'][::-1],bkgrnd['H [1/Mpc]'][::-1])
        #     Ez  = Ez/Ez[0]
        #     chi = np.interp(zs,bkgrnd['z'][::-1],bkgrnd['comov. dist.'][::-1])*h
        #     matter_keys = ['(.)rho_cdm','(.)rho_b']+[key for key in bkgrnd.keys() if 'rho_ncdm' in key]
        #     OmM = sum([bkgrnd[key][-1] for key in matter_keys])/bkgrnd['(.)rho_crit'][-1]
        #     return OmM,chistar,Ez,chi
        
        def background(thy_args,zs):
            #lzy
            pp      = self.cosmo
            thermo  = pp.get_thermodynamics()
            bkgrnd  = pp.get_background()
            h       = bkgrnd['H [1/Mpc]'][-1]*2.99792458e3
            zstar   = thermo['z'][np.argmin(np.abs(np.array(thermo['x_e']) - 0.5))]
            chistar = np.interp(zstar,bkgrnd['z'][::-1],bkgrnd['comov. dist.'][::-1])*h
            Ez  = np.interp(zs,bkgrnd['z'][::-1],bkgrnd['H [1/Mpc]'][::-1])
            Ez  = Ez/Ez[0]
            chi = np.interp(zs,bkgrnd['z'][::-1],bkgrnd['comov. dist.'][::-1])*h
            matter_keys = ['(.)rho_cdm','(.)rho_b']+[key for key in bkgrnd.keys() if 'rho_ncdm' in key]
            OmM = sum([bkgrnd[key][-1] for key in matter_keys])/bkgrnd['(.)rho_crit'][-1]
            return OmM,chistar,Ez,chi
                    
        # def Pk(zz):
        #     pp    = self.provider
        #     bkgrnd= pp.get_CLASS_background()
        #     h     = bkgrnd['H [1/Mpc]'][-1]*2.99792458e3
        #     Pfunc = pp.get_Pk_interpolator()
        #     res = np.array([float(Pfunc.P(zz,kk*h,grid=False)*h**3) for kk in kval])
        #     return np.array([float(Pfunc.P(zz,kk*h,grid=False)*h**3) for kk in kval])
        def Pk(zz):
            pp    = self.cosmo
            bkgrnd= pp.get_background()
            h     = bkgrnd['H [1/Mpc]'][-1]*2.99792458e3
            #Pfunc = pp.get_Pk_interpolator()
            # kval [h/Mpc] res [Mpc/h]^3
            res = np.array([float(pp.pk(kk*h,zz)*h**3) for kk in kval])
            return res
        # 
        if self.model == 'linear': # thy_args = [b1]
            def pgm(thy_args,z): return np.array([kval,thy_args[0]*Pk(z),-0.5*kval**2*Pk(z)]).T
            def pgg(thy_args,z): return np.array([kval,thy_args[0]**2*Pk(z),-0.5*kval**2*Pk(z)]).T
            def pmm(thy_args,z):
                if isinstance(z, (np.floating, float)): return np.array([k,Pk(z)]).T
                return np.array([kval]+[Pk(zz) for zz in z]).T
        if self.model == 'heft':  # thy_args = [omb,omc,ns,ln10As,H0,Mnu,b1,b2,bs]
            from .heft_emu import pgmHEFT, pggHEFT, pmmHEFT
            pgm, pgg, pmm = pgmHEFT, pggHEFT, pmmHEFT
        self.nsamp = len(self.settings['galNames']) 
        self.nkap  = len(self.settings['kapNames'])
        self.load_data()
        # set up theory class
        self.clPred = limb(self.dndz, pgm, pgg, pmm, background, zmin=0.001, zmax=1.8, Nz=80)
        # set up priors for analytically marginalized parameters and Gaussian likelihood
        def template_priors(isamp):
            a0 = self.settings['fida0'][isamp] ; a0p = self.settings['a0prior'][isamp]
            SN = self.settings['fidSN'][isamp] ; SNp = self.snfrac*SN
            aX = self.settings['fidaX'][isamp] ; aXp = self.settings['aXprior'][isamp]
            return [[a0,a0p],[SN,SNp],[aX,aXp]]
        tmp_priors = template_priors(0)
        for i in range(1,self.nsamp): tmp_priors += template_priors(i)
        self.tmp_priors = tmp_priors
        #print('Using template priors =',tmp_priors,flush=True)
        self.glk = gaussLike(self.data, self.cov, tmp_priors=np.array(tmp_priors), jeffreys=self.jeffreys)
        
        if self.use_swift:
            self.zeff=[0.47,0.625,0.785,0.914]
            z = np.linspace(0.,3,1000)
            from MaPar.ckg_cgg.pack_data import pack_dndz
            dndzs     = [np.loadtxt(os.path.join("/Users/zhiyulu/Documents/Science/Cosmology_data/cobaya_likelihood/data/DESI-LRG_x_Planck-PR4_ACT-DR6", f"bgs+lrg_cross_pr4+dr6/{name}_dNdz.txt")) for name in [f'LRGz{i}' for i in self.bin_index]]
            dndz_ = pack_dndz(dndzs)
            self.dndz = [
                interp1d(dndz_[:,0],dndz_[:,j+1],
                         kind='linear',fill_value=np.array([0.]),bounds_error=False) for j in range(4)
            ]

            self.ntot = []
            for i in range(4):
                ntemp = np.zeros((z.shape[0],2))
                ntemp[:,0] = z
                ntemp[:,1] = self.dndz[i](z)
                self.ntot.append(ntemp)
            self.isw = [ISW_swift(n=self.ntot[i],ell=np.arange(0,1001),
                                    path=self.fftlog_path) for i in range(4)]
            
    # \checkmark
    def load_data(self):
        """Load the data."""
        jsonpath = os.path.join(self.data_base_path, f"{default_dataset}/{default_dataset}.json")
        with open(jsonpath) as outfile: jsondata = json.load(outfile)
        keys = ['kapNames','galNames','amin','amax','xmin','xmax']
        kapNames,galNames,amin,amax,xmin,xmax = [self.settings[key] for key in keys]
        self.wla,self.wlx,self.data = pack_cl_wl(jsondata,kapNames,galNames,amin,amax,xmin,xmax)
        self.cov                    = pack_cov(  jsondata,kapNames,galNames,amin,amax,xmin,xmax)
        dndzs     = [np.loadtxt(os.path.join(self.data_base_path, f"{default_dataset}/{name}_dNdz.txt")) for name in galNames]
        self.dndz = pack_dndz(dndzs)
        self.pixwin = np.array(jsondata['pixwin'])

    # \checkmark
    def get_requirements(self):
        """What we require."""
        #reqs = {'CLASS_thermodynamics': None, 'Omega_b': {'z':[0]}, 'Omega_cdm':{'z':[0]}, 
        #        'Omega_nu_massive': {'z':[0]}, 'Hubble': {'z':zinterp}, 'comoving_radial_distance': {'z':zinterp}}
        reqs = {'CLASS_thermodynamics': None,'CLASS_background':None}
        if self.model == 'linear':
            reqs['Pk_interpolator'] = {'z':self.clPred.z, 
                                       'k_max':10., 
                                       'nonlinear':True,
                                       'vars_pairs':([['delta_tot', 'delta_tot']])}
        if self.model == 'heft':
            reqs['omega_b']   = None
            reqs['omega_cdm'] = None
            reqs['n_s']       = None
            reqs['ln1e10As']  = None
            reqs['H0']        = None
            reqs['m_ncdm']    = None
        return reqs

    # \checkmark
    def compute_full(self,**params_values):
        """
        Do the full prediction (including [pixel] window functions)
        Returns a table with coefficients
        # (1, alpha_a(z1), SN(z1), alpha_x(z1), alpha_a(z2), SN(z2), alpha_x(z2), ...)
        """
        full_pred = []
        Nls       = []
        for i,suf in enumerate(self.settings['galNames']):   
            # smag = self.provider.get_param(f'smag_{suf}')
            # if self.model == 'linear': 
            #     params = np.array([self.provider.get_param(f'b1_{suf}')])
            #     b1 = params[0]
            # if self.model == 'heft':
            #     pars   = ['omega_b','omega_cdm','n_s','ln1e10As','H0',
            #               'm_ncdm',f'b1_{suf}',f'b2_{suf}',f'bs_{suf}'] 
            #     params = np.array([self.provider.get_param(p) for p in pars])
            #     b1 = params[6]

            smag = params_values[f'smag_{suf}']
            if self.model == 'linear':
                params=np.array([params_values[f'b1_{suf}']])
                b1 = params[0]
            if self.model == 'heft':
                raise ValueError("test the unit for H0")
                params_values.update(self.cosmo.pars)
                params_values.update({'H0':self.cosmo.h*100, # what's the unit for H0?
                                     'ln1e10As':self.cosmo.pars['ln10^{10}A_s']})
                pars   = ['omega_b','omega_cdm','n_s','ln1e10As','H0',
                          'm_ncdm',f'b1_{suf}',f'b2_{suf}',f'bs_{suf}'] 
                params = np.array([params_values[p] for p in pars])
                b1 = params[6]
                
            
            # Cgg and Ckg are tables of shape (nell,4)
            # where the four columns correspond to 
            # 1, alpha_auto, shot noise, alpha_cross

            if not self.use_swift:
                Cgg,Ckg = self.clPred.computeCggCkg(i,params,smag)


            else:
                Cgg,Ckg = np.zeros((1001,4)),np.zeros((1001,4))
                #Cgg,Ckg = self.clPred.computeCggCkg(i,params,smag)
                Cgg[:,2]=1
                self.isw[i].prepare_cosmo(zfid=self.zeff[i],
                                            cosmo=self.cosmo,modify_gravity=self.modify_gravity)
                Cgg[:,0] = getattr(self.isw[i],"get_clgg")(bg=params_values[f'b1_LRGz{i+1}'],
                                                          smu=params_values[f'smag_LRGz{i+1}'],
                                                          sn=0.,
                                                          Atg=params_values[f'Atg'],
                                                          Akg=params_values[f'Akg']
                                                         )
                Ckg[:,0] = getattr(self.isw[i],"get_clkg")(bg=params_values[f'b1_LRGz{i+1}'],
                                                          smu=params_values[f'smag_LRGz{i+1}'],
                                                          sn=0.,
                                                          Atg=params_values[f'Atg'],
                                                          Akg=params_values[f'Akg']
                                                         )

            self.Cgg,self.Ckg = Cgg,Ckg # for test
            #print(np.sum(Cgg[:,0]),np.sum(Ckg[:,0]))
            if self.settings['chenprior']:
                Cgg[:,1] += Cgg[:,3]/(2.*(1.+b1))
                Ckg[:,1] += Ckg[:,3]/(2.*(1.+b1))
            Nkg = Ckg.shape[0] ; Ngg = Cgg.shape[0]
            # correct for pixel window function
            # shot noise is left untouched
            pixwin_idxs = [0,1,3] 
            for idx in pixwin_idxs:
                Ckg[:,idx] = Ckg[:,idx]*self.pixwin[:Nkg]
                Cgg[:,idx] = Cgg[:,idx]*self.pixwin[:Ngg]**2
            # multiply by the "mask window"
            wa     = self.wla[i][:,:Ngg]
            Cggkgs = np.dot(wa,Cgg)
            for j in range(self.nkap):
                wx     = self.wlx[j][i][:,:Nkg]
                Cggkgs = np.concatenate((Cggkgs,np.dot(wx,Ckg)))
            # stack the data vector
            Nl,Nmon = Cggkgs.shape
            res = np.zeros((Nl,1+(Nmon-1)*self.nsamp))
            res[:,0] = Cggkgs[:,0]
            res[:,1+i*(Nmon-1):1+(i+1)*(Nmon-1)] = Cggkgs[:,1:]
            full_pred.append(res)
        return np.concatenate(full_pred)
        
    # \checkmark
    def logp(self,cosmo,**params_values):
        """Return the log-likelihood."""
        self.cosmo=cosmo
        if self.maximize: return self.glk.maxLogLike(self.compute_full(**params_values))
        return self.glk.margLogLike(self.compute_full(**params_values))
