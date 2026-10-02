import numpy as np
from scipy.constants import speed_of_light
from swiftcl.cl import ClComp
import jax.numpy as jnp
from scipy.interpolate import CubicSpline
from .utils import *

class montepython_ISW:
    def __init__(self,n,n2=None,ell=None,nonlinear=False,mg=False,jit=True,path=None,rsd=True):

        self.mg_engine = MG()
        
        self.k = np.logspace(-5, 1., num = 500)
        
        self.n = n
        self.n2=n2

        contr='g,mag'
        if rsd:
            contr+=',RSD'
            
        print(f"the contr are {contr}")
        
        if self.n2 is not None:
            
            self.swift_gigj = ClComp(z1=[n[0,0], n[-1,0]], z2 = [n2[0,0], n2[-1,0]], contr1 = contr, contr2 = contr, l = ell, k = self.k, jit = jit, path = path)
            
        else:
            self.swift_gg = ClComp(z1=[n[0,0], n[-1,0]], z2 = [n[0,0], n[-1,0]], contr1 = contr, contr2 = contr, l = ell, k = self.k, jit = jit, path = path)
        
            self.swift_kg = ClComp(z1 = [n[0,0], n[-1,0]], z2 = [n[0,0], n[-1,0]], contr1 = 'CMB_k', contr2 = 'g,mag', l = ell, k = self.k, jit = jit, path = path)
            
            self.swift_tg = ClComp(z1 = [n[0,0], n[-1,0]], z2 = [n[0,0], n[-1,0]], contr1 = 'CMB_T', contr2 = 'g', l = ell, k = self.k, jit = jit, path = path)
            
            
      
        

        
    def prepare_cosmo(self,zfid=None,cosmo=None,modify_gravity=False,**kwargs):
        self.H0 = cosmo.h()*100
        self.Om0 = cosmo.Omega0_m()
        self.P_class = cosmo.get_pk_all(self.k,[zfid])[0]
        self.P_lin_class = cosmo.get_pk_all(self.k,[zfid],nonlinear=False)[0]
        def Dk_class(z, k):
            P_nonlin = cosmo.get_pk_all(k,z)
            P_nonlin_z0 = cosmo.get_pk_all(k,[zfid])[0]
            d = np.array([np.sqrt(P_nonlin[i,:]/P_nonlin_z0) for i in range(len(z))])
            return d
            
        self.D_k_class = Dk_class(self.n[:,0], self.k)
        
        # hiclass requires numpy<=1.26
        self.chis_class = np.array([cosmo.comoving_distance(zi) for zi in self.n[:,0]])
        self.H_class = np.array([cosmo.Hubble(zi)*(speed_of_light*1e-3) for zi in self.n[:,0]]) # 100 km/s/Mpc

        # # in standard case, swiftcl use numpy>=2.2.6
        # self.chis_class = cosmo.comoving_distance(self.n[:,0])
        # self.H_class = cosmo.Hubble(self.n[:,0])*(speed_of_light*1e-3) # 100 km/s/Mpc



        
        
        if not modify_gravity:
       
            self.D_c_fid_class =cosmo.scale_independent_growth_factor(zfid)
            self.D_c_class = np.array([cosmo.scale_independent_growth_factor(zi)/self.D_c_fid_class for zi in self.n[:,0]])
            self.D_k_class = np.einsum('i,ij->ij',self.D_c_class,np.ones_like(self.D_k_class)) # for simplicity, the scale dependence in D_k is ignored
            
            self.f_class = np.array([cosmo.scale_independent_growth_factor_f(zi) for zi in self.n[:,0]])
            self.ft_class = self.f_class
            
            
        else:
            
            #  Original OLE doesn't work for "get_background".   Add "get_background" in OLE/interfaces/montepython_interface.py L97 CLASS_functions_list_string_in_dict_out=['get_current_derived_parameters','get_background']

            # z_bg = cosmo.get_background()['z'][::-1]
            # Mstar2 = cosmo.get_background()['M*^2_smg'][::-1]
            # alphaM = cosmo.get_background()['M2_running_smg'][::-1]
            # alphaB = cosmo.get_background()['braiding_smg'][::-1]
            # alphaK = cosmo.get_background()['kineticity_smg'][::-1]
            # cs2 = cosmo.get_background()['c_s^2'][::-1]


            # iMstar2 = CubicSpline(z_bg,Mstar2)
            # ialphaM = CubicSpline(z_bg,alphaM)
            # ialphaB = CubicSpline(z_bg,alphaB)
            # ialphaK = CubicSpline(z_bg,alphaK)
            # ics2 = CubicSpline(z_bg,cs2)

            # # mu is already included in D
            # # eq4.14b of 2411.12026; see also 2407.11968 eq 31; 1606.05339 eq27
            # Sigma = lambda z: 1/iMstar2(z)*(1+(ialphaM(z)+1/2*ialphaB(z))*(ialphaM(z)+ialphaB(z))/ics2(z)/(ialphaK(z)+1.5*ialphaB(z)**2)) 

            self.mg_engine.set_cosmo(cosmo)
            z_bg = np.linspace(np.min(self.n[:,0]),np.max(self.n[:,0]),50)
            x_bg = np.log(1/(1+z_bg))
            Mstar2=np.array([self.mg_engine.M2(xi) for xi in x_bg])
            alphaM=self.mg_engine.run(x_bg)
            alphaB=self.mg_engine.bra(x_bg)
            cs2num=np.array([self.mg_engine.cs2num(xi) for xi in x_bg])

            
            iMstar2 = CubicSpline(z_bg,Mstar2)
            ialphaM = CubicSpline(z_bg,alphaM)
            ialphaB = CubicSpline(z_bg,alphaB)
            ics2num = CubicSpline(z_bg,cs2num)

            # # mu is already included in D
            # # eq4.14b of 2411.12026; see also 2407.11968 eq 31; 1606.05339 eq27
            Sigma = lambda z: 1/iMstar2(z)*(1+(ialphaM(z)+1/2*ialphaB(z))*(ialphaM(z)+ialphaB(z))/ics2num(z)) 

            self.sigma_arr = Sigma(self.n[:,0])

            # scale_independent_growth_factor is incorrect in the mg case
            self.D_c_class = np.mean(self.D_k_class[:,np.where((self.k>=1e-2)&(self.k<=1e-1))[0]],axis=1) 
            self.D_k_class = np.einsum('i,ij->ij',self.D_c_class,np.ones_like(self.D_k_class))

            lna = np.log(1/(self.n[:,0]+1)) # z=np.linspace(0.,3,1000)
            lnD = CubicSpline(lna[::-1],np.log(self.D_c_class)[::-1])
            self.f_class = lnD.derivative()(lna) #f=dlnD/dlna

            # cltg~d(phi+psi)/dz~ d(Sigma*D)/dz
            lnDSigma = CubicSpline(lna[::-1],np.log(self.D_c_class*Sigma(self.n[:,0]))[::-1])
            self.ft_class = lnDSigma.derivative()(lna)

            
        
        if self.n2 is not None:
            self.chis2 = cosmo.comoving_distance(self.n2[:,0])
            self.H_2 = cosmo.Hubble(self.n2[:,0])*(speed_of_light*1e-3) # 100 km/s/Mpc
            self.D_k_2 = Dk_class(self.n2[:,0], self.k)            
            self.D_c_2 =cosmo.scale_independent_growth_factor(self.n2[:,0])/self.D_c_fid_class
            self.f_2 = cosmo.scale_independent_growth_factor_f(self.n2[:,0])
            self.D_k_2 = np.einsum('i,ij->ij',self.D_c_2,np.ones_like(self.D_k_2))
            

        

    def get_cltg(self,**kwargs):
        theory_cltg = self.swift_tg.C_l(n1=jnp.array(self.n), n2=jnp.array(self.n), 
                                chis1=self.chis_class, chis2=self.chis_class, 
                                D1=self.D_c_class*self.sigma_arr, D2 =self.D_k_class, 
                               P=self.P_lin_class, H1=self.H_class, H2=self.H_class, 
                                H0=self.H0, O_m=self.Om0,b_g2=kwargs['bg'],
                         f1=self.ft_class,f2=self.f_class)*kwargs['Atg']
        return theory_cltg
        
    
    def get_clgg(self,**kwargs):
        theory_clgg = self.swift_gg.C_l(n1=jnp.array(self.n), n2=jnp.array(self.n), 
                                chis1=self.chis_class, chis2=self.chis_class, 
                                D1=self.D_k_class, D2 =self.D_k_class, 
                               P=self.P_class, H1=self.H_class, H2=self.H_class, 
                                H0=self.H0, O_m=self.Om0,
                               C_g1 = (5*kwargs['smu']-2), C_g2 = (5*kwargs['smu']-2),b_g1=kwargs['bg'],b_g2=kwargs['bg'],
                         f1=self.f_class,f2=self.f_class)+kwargs['sn']
        return theory_clgg

    def get_clgigj(self,**kwargs):
        theory_clgg = self.swift_gigj.C_l(n1=jnp.array(self.n), n2=jnp.array(self.n2), 
                                chis1=self.chis_class, chis2=self.chis2, 
                                D1=self.D_k_class, D2 =self.D_k_2, 
                               P=self.P_class, H1=self.H_class, H2=self.H_2, 
                                H0=self.H0, O_m=self.Om0,
                               b_g1=kwargs['bg1'],b_g2=kwargs['bg2'],
                               C_g1 = (5*kwargs['smu1']-2), C_g2 = (5*kwargs['smu2']-2),
                         f1=self.f_class,f2=self.f_2)
        return theory_clgg
        

    def get_clkg(self,**kwargs):
        theory_clkg = self.swift_kg.C_l(n1=jnp.array(self.n), n2=jnp.array(self.n), 
                                chis1=self.chis_class, chis2=self.chis_class, 
                                D1=self.D_k_class*self.sigma_arr, D2 =self.D_k_class, 
                               P=self.P_class, H1=self.H_class, H2=self.H_class, 
                                H0=self.H0, O_m=self.Om0,b_g2=kwargs['bg'],C_g2 = (5*kwargs['smu']-2),
                         f1=self.f_class,f2=self.f_class)*kwargs['Akg']

        return theory_clkg
        
    

    
        