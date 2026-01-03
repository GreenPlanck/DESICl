from scipy.integrate import quad
import numpy as np
from scipy.interpolate import CubicSpline



class MG:
    '''This module is used to calculate sound speed assuming matter and dark energy only. The accuracy is good enough and no shift in chi2 since we only need those values at low redshift. A simpler way is to use class.get_background, but it seems not work well with OLE. So this module is used as substitute'''
    def set_cosmo(self,M):
        self.Omega0_m=M.Omega0_m()
        self.w0=M.get_current_derived_parameters(['parameters_smg_real__2'])['parameters_smg_real__2']
        self.wa=M.get_current_derived_parameters(['parameters_smg_real__3'])['parameters_smg_real__3']
        self.H0=M.Hubble(0)
        
        
        
        self.cK=M.get_current_derived_parameters(['parameters_2_smg_real__1'])['parameters_2_smg_real__1']
        self.cB=M.get_current_derived_parameters(['parameters_2_smg_real__2'])['parameters_2_smg_real__2']
        self.cM=M.get_current_derived_parameters(['parameters_2_smg_real__3'])['parameters_2_smg_real__3']
        self.cT=M.get_current_derived_parameters(['parameters_2_smg_real__4'])['parameters_2_smg_real__4']
      
        
    def w(self,x):
        a = np.exp(x)
        return self.w0+self.wa*(1-a)
    
    def dwdx(self,x):
        a = np.exp(x)
        return -self.wa*a
       
    
    def hw(self,x):
        # 1/lna int_a^{a_0}dlna w= 1/lna* int_0^z w/(1+z)dz
        a = np.exp(x)
        
        return (self.wa-a*self.wa+(self.w0+self.wa)*x)/(x+1e-20)
        
    
    def H(self,x):
        a = np.exp(x)
        return self.H0*(self.Omega0_m*a**(-3)+(1.-self.Omega0_m)*a**(-3-3*self.hw(x)))**0.5
    
    
    def rho_tot(self,x):
        return self.H(x)**2
    
    def rho_m(self,x):
        return self.Om(x)*self.rho_tot(x)
    
    def rho_de(self,x):
        return self.Ode(x)*self.rho_tot(x)
    
    def dHdx(self,x):
        return -1.5*self.H(x)*self.Om(x)-1.5*(1+self.w(x))*self.H(x)*self.Ode(x)
    
    def d2Hdx2(self,x):
        return -1.5*self.dHdx(x)*self.Om(x)-1.5*self.H(x)*self.dOmdx(x)-1.5*self.dwdx(x)*self.H(x)*self.Ode(x)-1.5*(1+self.w(x))*self.dHdx(x)*self.Ode(x)-1.5*(1+self.w(x))*self.H(x)*self.dOdedx(x)
    
    def Om(self,x):
        a = np.exp(x)
        return self.Omega0_m*a**-3/(self.H(x)**2/self.H0**2)
    
    def Ode(self,x):
        a = np.exp(x)
        return (1.-self.Omega0_m)*a**(-3.-3.*self.hw(x))/(self.H(x)**2/self.H0**2)
    
    def dOmdx(self,x):
        #return 3*Om(x)*Ode(x)*(1+w(x))+3*Om(x)*(Om(x)-1)
        return 3*self.w(x)*self.Om(x)*self.Ode(x)
    
    def dOdedx(self,x):
        #return 3*Ode(x)*Om(x)+3*Ode(x)*(1+w(x))*(Ode(x)-1)
        return -3*self.w(x)*self.Om(x)*self.Ode(x)
        
    def run(self,x):
        return self.cM*self.Ode(x)
        
    def M2(self,x, x_ini=-7.0):
        result, err = quad(lambda x_: self.run(x_), x_ini, x)
        return np.exp(result)
    
    def bra(self,x):
        return self.cB*self.Ode(x)
    
    def kin(self,x):
        return self.cK*self.Ode(x)
    
    def ten(self,x):
        return self.cT*self.Ode(x)
    
    def bra_p(self,x):
        a = np.exp(x)
        return self.cB*self.dOdedx(x)*a*self.H(x)
    
    def run_p(self,x):
        a = np.exp(x)
        return self.cM*self.dOdedx(x)*a*self.H(x)  
    
    
    def beh(self,x): return 0
    def beh_p(self,x): return 0
        
    def cs2num(self,x):
        a = np.exp(x)
        return ((2. - self.bra(x))*(self.bra(x) + 2.*self.beh(x) + 2.*self.run(x) + 2.*self.beh(x)*self.run(x) - 2.*self.ten(x) + self.bra(x)*self.ten(x))/2.
         +3./2.*(2. - self.bra(x))*(1. + self.beh(x))*self.H(x)**-2*(self.rho_de(x) + self.rho_de(x)*self.w(x))
          - 3./2.*(1. + self.beh(x))*(2. + 2.*self.beh(x) - 2.*self.M2(x) + self.bra(x)*self.M2(x))*self.H(x)**-2/self.M2(x)*(self.rho_m(x) + self.rho_m(x)*0)
         + (1. + self.beh(x))*self.bra_p(x)/a/self.H(x)
         + (2. - self.bra(x))*self.beh_p(x)/a/self.H(x)
               )
    def kinetic_D(self,x):
        return self.kin(x) + 3./2.*self.bra(x)**2


