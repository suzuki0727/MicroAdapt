"""
model_core (LDS/HMM)
-------------------------



"""
import numpy as np
import matplotlib.pyplot as plt
import mswarms.core.myutils as utl
from mswarms.core.fit_em_LDS   import Fit_em_LDS
from mswarms.core.model_lds import Model_LDS
from mswarms.core.model_lds import model_func
from mswarms.core.fit_LeastSquare import Fit_LeastSquare

import logging
logger = logging.getLogger(__name__)
DBG = False
FIT_TYPE='FIT_Q'

class Model_CORE:
    """Model_CORE

     Examples: 
     ----------
     ```
     model = Model_CORE(trange_seq_X, seq_X_train, model_type, name)
     
     ```

    """


    def __init__(self, 
                    trange_seq_X:range,  #np.ndarray, 
                    seq_X_train:np.ndarray, 
                    model_type:dict,     # e.g., model_type={'mode': 'LDS', 'dim_hidden': 4} 
                    name:str = '',
                    th_update_max_R:float  = np.inf,
                    len_time_points:int    = 1): 
         #--------------------------------# 
        self.trange_seq_X  =  trange_seq_X
        self.seq_X_train   =  seq_X_train
        (self.len_seq_X, self.dim_seq_X) = np.shape(self.seq_X_train)
        #--------------------------------#
        self.model_type   =  model_type
        if(model_type['mode'] == 'STATIC'): self.model_type['dim_hidden'] = self.dim_seq_X
        #--------------------------------#
        self.model_lds    =  Model_LDS(dim_hidden=self.model_type['dim_hidden'], dim_seq_X=self.dim_seq_X) #, len_seq_X=self.len_seq_X)
        self.model_func   =  model_func
        self.rmse         =  utl.INF
        self.name         =  name # sequence name of seq_X_train
        #--------------------------------#

        # original data & model (estimate)
        self.seq_X_train_org  =  seq_X_train
        self.model_lds_org    =  None

        # optional (threshold min/max)
        self.th_update_max_R  = th_update_max_R
        if(self.th_update_max_R != np.inf): (self.th_min_s, self.th_max_s) = utl.compute_minmax_R(self.seq_X_train_org, self.th_update_max_R)
            
        self.seq_X_pred  = None
        self.len_time_points    = len_time_points  # kept for compatibility/index metadata
        self.seq_X_train_short  = self.seq_X_train
        (self.len_seq_X_train_short,_) = np.shape(self.seq_X_train_short)
            

    def __getitem__(self, key):
        return self.__dict__[key]
    def __setitem__(self, key, value):
        self.__dict__[key] = value
    def __str__(self):
        return f'[model_core] ' #rmse:{self.rmse:.2f}, speed:{self.speed:.2f}'
    def __repr__(self):
        return f'[model_core] ' #rmse:{self.rmse:.2f}, speed:{self.speed:.2f}'


    def reset_params(self):
        self.model_lds    =  Model_LDS(dim_hidden=self.model_type['dim_hidden'], dim_seq_X=self.dim_seq_X) #, len_seq_X=self.len_seq_X)
        self.rmse         =  utl.INF

    def estimate(self, lqfit=True, fit_type='FIT_Q'):
        #--------------------------------#
        self.fit_em_LDS   =  Fit_em_LDS(self.model_lds, self.seq_X_train_short, figfn='')
        #--------------------------------#
        self.model_lds    =  self.fit_em_LDS.fit_em(TRIALS=4, viz=False)
        #--------------------------------#
        if(lqfit): self._estimate_lq(FIT_TYPE=fit_type)
        #--------------------------------#
        if(self.model_type['mode'] == 'STATIC'): 
            self.model_lds.set_Static_Params()
            self.update(self.trange_seq_X, self.seq_X_train)
        #--------------------------------#
        self.seq_X_pred   =  self.generate_seq_X_pred(len(self.seq_X_train))
        self.rmse         =  utl.RMSE(self.seq_X_train, self.seq_X_pred)
        #--------------------------------#
        # keep original estimated model
        self.model_lds_org   =  utl.dcopy(self.model_lds)
        #--------------------------------#



    def _estimate_lq(self, method='LS', BOUNDS=np.inf, WFIT='uniform', FIT_TYPE='FIT_Q'): 
        self.update(self.trange_seq_X, self.seq_X_train, method, BOUNDS, WFIT, FIT_TYPE=FIT_TYPE) 
        
        # #-----------------

    def update(self, 
               trange_seq_X_new, seq_X_train_new, 
               method='LS', BOUNDS=np.inf, WFIT='uniform', FIT_TYPE=''): 
        #--------------------------------#
        self.model_lds.set_Fit_Type(FIT_TYPE)
        #--------------------------------#
        self.trange_seq_X  =  trange_seq_X_new 
        self.seq_X_train   =  seq_X_train_new 
        (self.len_seq_X, self.dim_seq_X) = np.shape(self.seq_X_train)
        #--------------------------------#
        self.seq_X_train_short = self.seq_X_train
        (self.len_seq_X_train_short,_) = np.shape(self.seq_X_train_short)
        #--------------------------------#
        fit_LSQ      =  Fit_LeastSquare(self.model_lds, self.model_func, self.seq_X_train_short, method=method, BOUNDS=BOUNDS, WFIT=WFIT)
        #--------------------------------#
        self.model_lds     =  fit_LSQ.minimize()
        self.seq_X_pred    =  self.generate_seq_X_pred(len(self.seq_X_train))
        self.rmse          =  utl.RMSE(self.seq_X_train, self.seq_X_pred)
        #--------------------------------#


    def plot_seq_X_train_pred(self, figsize=(4,2), figfn='', viz=True): 
        fig = plt.figure(figsize=figsize)
        plt.plot(self.trange_seq_X, self.seq_X_train, '-', linewidth=5, alpha=0.2)
        # plt.plot(self.trange_seq_X, self.seq_X_train, '--')
        # plt.plot(trange_CFP, msnap.seq_X_CFP_true, '-', linewidth=5, alpha=0.2)

        utl.resetCol()
        plt.plot(self.trange_seq_X, self.seq_X_pred, '-')
        # plt.title(f' rmse: { self.rmse :.2f}, {self.name}, t=[{self.trange_seq_X[0]}:{self.trange_seq_X[-1]}]') #({self.len_time_points}/{self.len_seq_X_train_short})')
        plt.title(f' rmse: { self.rmse :.2f}, {self.name}, t=[{self.trange_seq_X[0]}:{self.trange_seq_X[-1]}] (points: {self.len_seq_X_train_short})')
        if(figfn!=''): plt.savefig(figfn) 
        if(viz==False): plt.close()

    def generate_seq_X_pred(self, len_seq_X_pred):
        #--------------------------------#
        len_generate = len_seq_X_pred
        (_, Obs) = self.model_lds.generate(len_generate)
        seq_X_pred = Obs
        # logging.warning(f'xxx{np.max(seq_X_pred.flatten()) } >= {self.th_max_s}, {np.min(seq_X_pred.flatten())} <= {self.th_min_s}')

        #--------------------------------#
        # (*) avoid unappropriate seq_X_pred
        if(self.th_update_max_R != np.inf):
            if( np.max(seq_X_pred.flatten()) >= self.th_max_s  or  np.min(seq_X_pred.flatten()) <= self.th_min_s): 
                # logging.warning(f'{np.max(seq_X_pred.flatten()) } >= {self.th_max_s}, {np.min(seq_X_pred.flatten())} <= {self.th_min_s}')
                if(self.model_lds_org is not None): 
                    (_, Obs)    =  self.model_lds_org.generate(len_generate)
                    seq_X_pred  =  Obs
        #--------------------------------#
        seq_X_pred = seq_X_pred[0:len_seq_X_pred] 
        #--------------------------------#
        return seq_X_pred

 
