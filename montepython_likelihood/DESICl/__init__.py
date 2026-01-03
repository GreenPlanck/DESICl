import numpy as np
from montepython.likelihood_class import Likelihood
from .data_init import Data
import traceback
from .mapar_wrapper import BGSLRG_PR4DR6



class DESICl(Likelihood,Data):

    def __init__(self, path, data, command_line):
        Likelihood.__init__(self, path, data, command_line)

        Data.__init__(self,BGSLRG_PR4DR6)



    def loglike(self, cosmo, data):
        #Cls = self.provider.get_Cl(ell_factor=False, units='FIRASmuK2')
        #Cls = self.get_cl(cosmo)

        params_values={par:data.mcmc_parameters[par]['current']*data.mcmc_parameters[par]['scale'] for par in data.get_mcmc_parameters(['nuisance'])}
        #print(params_values)
        if self.use_mapar:
            return self.logp(cosmo=cosmo,**params_values)
        else:
            theory_pred=[]
            
            for i,bin_index in enumerate(self.bin_index):
                self.isw[i].prepare_cosmo(zfid=self.zeff[bin_index-1],
                                            dndz=self.dndz[i],norm=self.norm[i],
                                            cosmo=cosmo,modify_gravity=self.modify_gravity)
                for theory in self.observables:
                    if not self.use_swift:
                        getattr(self.isw[i],f"get_integral_cl{theory}")(self.global_ell_for_swift)
                    pred_ = getattr(self.isw[i],f"get_cl{theory}")(bg=params_values[f'b1_LRGz{bin_index}'],
                                                          smu=params_values[f'smag_LRGz{bin_index}'],
                                                          sn=params_values[f'sn_LRGz{bin_index}'],
                                                          Atg=params_values[f'Atg'],
                                                          Akg=params_values[f'Akg']
                                                         )
                    '''bin the theory'''
                    if not self.use_mapar_data:
                        binned_ell,binned_pred = self.bin_cl(l=self.global_ell_for_swift,
                                                             cl=pred_,
                                                             bins=getattr(self,f'{theory}_bin_edge')[i])
                        
                        '''
                        correct for pixel window function
                        shot noise is left untouched
                        multiply by the "mask window"
                        this correction leads to delta-loglike~6
                        '''
                        #if self.use_mapar_data:
                    else:
                        if theory=='gg': 
                            pred_=(pred_-params_values[f'sn_LRGz{bin_index}'])*self.pixwin[:self.global_ell_for_swift.shape[0]]**2+params_values[f'sn_LRGz{bin_index}']
                            #pred_=(pred_)*self.pixwin[:self.global_ell_for_swift.shape[0]]**2 # test
                            wa     = self.wla[bin_index-1][:,:self.global_ell_for_swift.shape[0]]
                            binned_pred = np.dot(wa,pred_)
                        elif theory=='kg': 
                            pred_=(pred_)*self.pixwin[:self.global_ell_for_swift.shape[0]]
                            wx     = self.wlx[0][bin_index-1][:,:self.global_ell_for_swift.shape[0]]
                            binned_pred = np.dot(wx,pred_)
                        elif theory=='tg':
                            pred_=(pred_)*self.pixwin[:self.global_ell_for_swift.shape[0]]
                            wx     = self.wltg[0][bin_index-1][:,:self.global_ell_for_swift.shape[0]]
                            binned_pred = np.dot(wx,pred_)
                                        
                    
                    #print(f'{i} {theory} {binned_pred}')
                    if np.isnan(binned_pred).any(): 
                        print(f"you have {np.isnan(pred_).sum()} nan in {theory},sky{i}")
                    theory_pred.append(binned_pred)

        theory_pred = np.concatenate(theory_pred)

        print(self.tot_obs.shape,theory_pred.shape )
        '''remove the possible nan'''
        valid_mask = ~np.isnan(theory_pred)
        tp = theory_pred[valid_mask]
        obs = self.tot_obs[valid_mask]
        invcov=self.inv_tot_cov[np.ix_(valid_mask, valid_mask)]
        residual = tp - obs
        lkl = -0.5 * residual @ invcov @ residual

        return lkl

    def loglkl(self, cosmo, data):
        try:
            lkl=self.loglike(cosmo,data)
        except Exception as e:
            print(f'error: {e}')
            traceback.print_exc()
            lkl = -np.inf
        return lkl

        
        
            
        