# numpy2.2.6
import numpy as np
from scipy.constants import speed_of_light
from swiftcl.cl import ClComp
import jax.numpy as jnp


class montepython_ISW:
    def __init__(self,n,n2=None,ell=None,nonlinear=False,mg=False,jit=True,path=None):

        self.k = np.logspace(-5, 1, num = 500)
        
        self.n = n
        self.n2=n2
        
        if self.n2 is not None:
            
            self.swift_gigj = ClComp(z1=[n[0,0], n[-1,0]], z2 = [n2[0,0], n2[-1,0]], contr1 = 'g,mag', contr2 = 'g,mag', l = ell, k = self.k, jit = jit, path = path)
            
        else:
            self.swift_gg = ClComp(z1=[n[0,0], n[-1,0]], z2 = [n[0,0], n[-1,0]], contr1 = 'g,mag', contr2 = 'g,mag', l = ell, k = self.k, jit = jit, path = path)
        
            self.swift_kg = ClComp(z1 = [n[0,0], n[-1,0]], z2 = [n[0,0], n[-1,0]], contr1 = 'CMB_k', contr2 = 'g,mag', l = ell, k = self.k, jit = jit, path = path)
            
            self.swift_tg = ClComp(z1 = [n[0,0], n[-1,0]], z2 = [n[0,0], n[-1,0]], contr1 = 'CMB_T', contr2 = 'g', l = ell, k = self.k, jit = jit, path = path)
            
            
      
        

        
    def prepare_cosmo(self,zfid=None,cosmo=None):
        self.H0 = cosmo.h()*100
        self.Om0 = cosmo.Omega0_m()
        def Dk_class(z, k):
            P_nonlin = cosmo.get_pk_all(k,z)
            P_nonlin_z0 = cosmo.get_pk_all(k,[zfid])[0]
            d = np.array([np.sqrt(P_nonlin[i,:]/P_nonlin_z0) for i in range(len(z))])
            return d
        self.chis_class = cosmo.comoving_distance(self.n[:,0])
        self.H_class = cosmo.Hubble(self.n[:,0])*(speed_of_light*1e-3) # 100 km/s/Mpc
        self.D_k_class = Dk_class(self.n[:,0], self.k)
        self.P_class = cosmo.get_pk_all(self.k,[zfid])[0]
        self.P_lin_class = cosmo.get_pk_all(self.k,[zfid],nonlinear=False)[0]
        
        self.D_c_fid_class =cosmo.scale_independent_growth_factor(zfid)
        self.D_c_class =cosmo.scale_independent_growth_factor(self.n[:,0])/self.D_c_fid_class
        self.f_class = cosmo.scale_independent_growth_factor_f(self.n[:,0])
        
        self.D_k_class = np.einsum('i,ij->ij',self.D_c_class,np.ones_like(self.D_k_class))
        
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
                                D1=self.D_c_class, D2 =self.D_k_class, 
                               P=self.P_lin_class, H1=self.H_class, H2=self.H_class, 
                                H0=self.H0, O_m=self.Om0,b_g2=kwargs['bg'],
                         f1=self.f_class,f2=self.f_class)*kwargs['Atg']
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
                                D1=self.D_k_class, D2 =self.D_k_class, 
                               P=self.P_class, H1=self.H_class, H2=self.H_class, 
                                H0=self.H0, O_m=self.Om0,b_g2=kwargs['bg'],C_g2 = (5*kwargs['smu']-2),
                         f1=self.f_class,f2=self.f_class)*kwargs['Akg']

        return theory_clkg
        
    

    
        