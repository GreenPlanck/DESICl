import scipy.constants as const
import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline as Spline
from scipy.interpolate import interp1d
from scipy.integrate import quad
#from scipy.misc import derivative
import numdifftools as nd
from scipy.interpolate import RegularGridInterpolator

class montepython_ISW:
    def __init__(self,zmin,zmax,include_smu=False,nonlinear=False,clgigj=False):
        '''
        zmin,zmax: this is the integral bound; we take dndz=0 out of this range
        
        '''
        self.z_min=zmin 
        self.z_max=zmax
        
        
        self.nonlinear=nonlinear
        self.clgigj=clgigj
        self.include_smu=include_smu
        if self.clgigj:
        # 2407.04607 table1, we use these value for fiduical clgigj which is used in covariance calculation
            print("you have asked to calculate clgigj, please input dndz=[dndz_i,dndz_j],norm=[norm_i,norm_j]")
            zeff_list = [0.470,0.625,0.785,0.914]
            bE1_list = [1.8,2.0,2.2,2.4]
            smu_list = [0.972,1.044,0.974,0.988]
            self.interp_bE1 = interp1d(zeff_list,bE1_list,bounds_error=False,fill_value='extrapolate')
            self.interp_smu = interp1d(zeff_list,smu_list,bounds_error=False,fill_value='extrapolate')



        
    def prepare_cosmo(self,zfid=None,dndz=None,norm=None,cosmo=None,modify_gravity=False):
        self.dndz=dndz
        self.norm=norm
        self.cosmo=cosmo
        
        self.kval = np.logspace(np.log10(0.005),np.log10(10.),200)

        if self.nonlinear:
            self.pk_cal = self.cosmo.pk
            
        else:
            self.pk_cal = self.cosmo.pk_lin
            
        res = np.array([float(self.pk_cal(kk,0)) for kk in self.kval])
        spline_pk0 = Spline(self.kval,res)

        res = np.array([float(self.pk_cal(kk,zfid)) for kk in self.kval])
        spline_pkz = Spline(self.kval,res)


        pk_2d,k_1d,z_1d=self.cosmo.get_pk_and_k_and_z(nonlinear=self.nonlinear)
        ipk2d = RegularGridInterpolator(
            (k_1d, z_1d),  
            pk_2d,  
            method='cubic',  
            bounds_error=False, 
            fill_value=0      
        )
        #ipk2d = lambda k: self.cosmo.get_pk_all(k[0],k[1])

            

        #self.Pggzeff = lambda k: self.bg**2*spline_pkz(k)
        #self.Pmgzeff = lambda k: self.bg*spline_pkz(k)
        self.Pmmzeff = lambda k: spline_pkz(k)
        self.Pmm = lambda k,z: ipk2d((k,z))

        
        self.H0=self.cosmo.Hubble(z=0)
        self.Om0=self.cosmo.Omega0_m()
        
        self.k=lambda z,l:(l+0.5)/(self.cosmo.comoving_distance(z))
        self.chi=lambda z:self.cosmo.comoving_distance(z)

        z_rec = self.cosmo.get_current_derived_parameters(['z_rec'])['z_rec']
        self.chi_star = self.chi(z_rec)

        self.spline_pk0=spline_pk0
        self.spline_pkz=spline_pkz


        # this part is for wmu
        if self.include_smu and not self.clgigj:
            z_array = np.linspace(0., 5.0, 50)
            integral_values = []
            integral_values = [quad(lambda zp: self.chi(z)*(self.chi(zp)-self.chi(z))/self.chi(zp)*self.dndz(zp)/self.norm, z, 100)[0] for z in z_array]
            self.wmu_part = Spline(z_array, integral_values, ext=1) # since zp>z, we have dndz(zp>max(z))=0, the integral is 0
        elif self.clgigj:
            z_array = np.linspace(0., 5.0, 50)
            integral_values = []
            integral_values = [quad(lambda zp: self.chi(z)*(self.chi(zp)-self.chi(z))/self.chi(zp)*self.dndz[0](zp)/self.norm[0], z, 100)[0] for z in z_array]
            self.wmu_part_i = Spline(z_array, integral_values, ext=1) # since zp>z, we have dndz(zp>max(z))=0, the integral is 0

            integral_values = []
            integral_values = [quad(lambda zp: self.chi(z)*(self.chi(zp)-self.chi(z))/self.chi(zp)*self.dndz[1](zp)/self.norm[1], z, 100)[0] for z in z_array]
            self.wmu_part_j = Spline(z_array, integral_values, ext=1) # since zp>z, we have dndz(zp>max(z))=0, the integral is 0
            
            
        
        #return spline_pkz
        
        if modify_gravity:
            z = self.cosmo.get_background()['z'][::-1]
            Mstar2 = self.cosmo.get_background()['M*^2_smg'][::-1]
            alphaM = self.cosmo.get_background()['M2_running_smg'][::-1]
            alphaB = self.cosmo.get_background()['braiding_smg'][::-1]
            alphaK = self.cosmo.get_background()['kineticity_smg'][::-1]
            cs2 = self.cosmo.get_background()['c_s^2'][::-1]
            
            iMstar2 = Spline(z,Mstar2)
            ialphaM = Spline(z,alphaM)
            ialphaB = Spline(z,alphaB)
            ialphaK = Spline(z,alphaK)
            ics2 = Spline(z,cs2)
            self.Sigma = lambda z: 1/iMstar2(z)*(1+(ialphaM(z)+1/2*ialphaB(z))*(ialphaM(z)+ialphaB(z))/ics2(z)/(ialphaK(z)+1.5*ialphaB(z)**2))
        else:
            self.Sigma = lambda z: 1

    def get_spectrum(self,ell,**kwargs):

        self.get_integral_clgg(ell)
        c1 = self.get_clgg(**kwargs)

        self.get_integral_clkg(ell)
        c2 = self.get_clkg(**kwargs)
        
        self.get_integral_cltg(ell)
        c3 = self.get_cltg(**kwargs)
        return np.array(c1),np.array(c2),np.array(c3)

    def get_cltg(self,**kwargs):
        '''get the final cltg by multiple the nusiance parameters'''
        bias_cltg = np.array([kwargs['bg']])
        return np.einsum('b,lb->l',bias_cltg,self.integral_cltg)*kwargs['Atg']
        
    def get_integral_cltg(self,ell):
        '''do integral for the nusiance irrelevant part'''
        integrad = lambda z,l:self.integrand_cltg(z,l)[0]
        integrad_list = [integrad]
        self.integral_cltg = np.array([[quad(integ_,self.z_min,self.z_max,args=(ll),epsrel=1e-8)[0] for integ_ in integrad_list] for ll in ell])
        #return np.array([(quad(self.integrand_clTg,self.z_min,self.z_max,args=(ell_edge[ll]))[0]+quad(self.integrand_clTg,self.z_min,self.z_max,args=(ell_edge[ll+1]))[0]+quad(self.integrand_clTg,self.z_min,self.z_max,args=(ell[ll]))[0])/3 for ll in range(ell.shape[0])])

    
    def integrand_cltg(self,z,l):
        '''define the integrand as a list, each element has different nusiance dependence'''
        '''bg_temp,smu_temp are stickly set to 1, as they are only use to show the position where we should update nusiances'''
        # This function will be integrated to calculate the exspected crosscorrelation between the survey and the CMB
        bg_temp = 1
        k_ = self.k(z,l)
        D = lambda z: self.cosmo.scale_independent_growth_factor(z)
        #D = lambda z: self.cosmo.scale_dependent_growth_factor_at_k_and_z(self.k(z,l),z)
        #D = lambda z: np.sqrt(self.spline_pkz(self.k(z,l))/self.spline_pk0(self.k(z,l)))
        lnDSigma = lambda z: np.log(D(z)*self.Sigma(z))
        d_lnDSigma_dz = nd.Derivative(lnDSigma,step=1e-5)(z)
        #d_lnDSigma_dz = derivative(lnDSigma,x0=z,dx=1e-4)
        A = self.Sigma(z)*(1+(1+z)*d_lnDSigma_dz)
        #return [(3*self.Om0*self.H0**2)/((l+0.5)**2)*self.dndz(z)/self.norm*self.cosmo.Hubble(z)*A*self.Pmmzeff(k_)*bg_temp]
        return [(3*self.Om0*self.H0**2)/((l+0.5)**2)*self.dndz(z)/self.norm*self.cosmo.Hubble(z)*A*self.spline_pk0(k_)*D(z)**2*bg_temp]
        #return [(3*self.Om0*self.H0**2)/((l+0.5)**2)*self.dndz(z)*self.cosmo.Hubble(z)*self.cosmo.scale_independent_growth_factor(z)*nd.Derivative(lambda z:self.cosmo.scale_independent_growth_factor(z)*(1+z),step=1e-4)(z)*self.spline_pk0(k_)/self.norm]
        # d[(1+z)D]/dz=D(1-f), f=dlnD/dlna
        #return [(3*self.Om0*self.H0**2)/((l+0.5)**2)*self.dndz(z)*self.cosmo.Hubble(z)*self.cosmo.scale_independent_growth_factor(z)*(D(z)*(1-self.cosmo.scale_independent_growth_factor_f(z)))*self.spline_pk0(k_)/self.norm]

    
    def get_clgg(self,**kwargs):
        bias_clgg = np.array([kwargs['bg']**2,(5*kwargs['smu']-2)*kwargs['bg'],(5*kwargs['smu']-2)**2])
        return np.einsum('b,lb->l',bias_clgg,self.integral_clgg)+kwargs['sn']
        

    def get_integral_clgg(self,ell):
        integrad0 = lambda z,l:self.integrand_clgg(z,l)[0]
        integrad1 = lambda z,l:self.integrand_clgg(z,l)[1]
        integrad2 = lambda z,l:self.integrand_clgg(z,l)[2]
        integrad_list = [integrad0,integrad1,integrad2]
        self.integral_clgg = np.array([[quad(integ_,self.z_min,self.z_max,args=(ll),epsrel=1e-8)[0] for integ_ in integrad_list] for ll in ell])
    
    def integrand_clgg(self,z,l):
        # This function will be integrated to calculate the expected autocorrelation of the survey
        bg_temp=1
        smu_temp=1 # 5*smu-2
        
        k_ = self.k(z,l)
        window_mu = 0
        if self.include_smu: window_mu = smu_temp*1.5*self.Om0*self.H0**2*(1+z)*self.wmu_part(z)
        window_g = self.cosmo.Hubble(z)*self.dndz(z)/self.norm
        return [1/self.chi(z)**2/self.cosmo.Hubble(z)*(window_g**2*self.Pmmzeff(k_)*bg_temp**2),
               1/self.chi(z)**2/self.cosmo.Hubble(z)*(2*window_g*window_mu*self.Pmmzeff(k_)*bg_temp),
                1/self.chi(z)**2/self.cosmo.Hubble(z)*(window_mu**2*self.Pmm(k_,z))]

    
    def get_clkg(self,**kwargs):
        bias_clkg=[kwargs['bg'],5*kwargs['smu']-2]
        return np.einsum('b,lb->l',bias_clkg,self.integral_clkg)*kwargs['Akg']
        # warnings: why the code calculate the theory at the binned_ell theory_cl(bin_ell), otherwise bin(theory_cl)?
        #return np.array([quad(self.integrand_clkg,self.z_min,self.z_max,args=(ll),epsrel=1e-8)[0] for ll in ell])

    def get_integral_clkg(self,ell):
        integrad0 = lambda z,l:self.integrand_clkg(z,l)[0]
        integrad1 = lambda z,l:self.integrand_clkg(z,l)[1]
        integrad_list = [integrad0,integrad1]
        self.integral_clkg = np.array([[quad(integ_,self.z_min,self.z_max,args=(ll),epsrel=1e-8)[0] for integ_ in integrad_list] for ll in ell])
        
    def integrand_clkg(self,z,l):
        # for CMBLensing-galaxy cross correaltion, cl_kg 2407.04607 Eq4.9, 
        # dchi=-dz/H
        bg_temp = 1
        smu_temp = 1 #5*smu-2
    
        window_mu = 0
        if self.include_smu: window_mu = smu_temp*1.5*self.Om0*self.H0**2*(1+z)*self.wmu_part(z)
        k_ = self.k(z,l)
        window_g = self.cosmo.Hubble(z)*self.dndz(z)/self.norm
        window_k = 1.5*self.Om0*self.H0**2*(1+z)*self.chi(z)*(self.chi_star-self.chi(z))/self.chi_star
        return [1/self.chi(z)**2/self.cosmo.Hubble(z)*window_k*(window_g*self.Pmmzeff(k_))*bg_temp,
               1/self.chi(z)**2/self.cosmo.Hubble(z)*window_k*(window_mu*self.Pmm(k_,z))]


    
    def integrand_clgigj(self,z,l):
        k_ = self.k(z,l)
        window_mu_i = (5*self.interp_smu(z)-2)*1.5*self.Om0*self.H0**2*(1+z)*self.wmu_part_i(z)
        window_mu_j = (5*self.interp_smu(z)-2)*1.5*self.Om0*self.H0**2*(1+z)*self.wmu_part_j(z)
        window_g_i =  self.cosmo.Hubble(z)*self.dndz[0](z)/self.norm[0]
        window_g_j =  self.cosmo.Hubble(z)*self.dndz[1](z)/self.norm[1]
        Pgg = self.interp_bE1(z)**2*self.Pmm(k_,z)
        Pgm = self.interp_bE1(z)*self.Pmm(k_,z)
        Pmm = self.Pmm(k_,z)
        return 1/self.chi(z)**2/self.cosmo.Hubble(z)*(window_g_i*window_g_j*Pgg+window_g_i*window_mu_j*Pgm+window_g_j*window_mu_i*Pgm+window_mu_i*window_mu_j*Pmm)
    
    def get_clgigj(self,ell):
        return np.array([quad(self.integrand_clgigj,self.z_min,self.z_max,args=(ll),epsrel=1e-8)[0] for ll in ell])

    

    
        