"""
Least square fitting method
-------------------------

"""
import numpy as np
import mswarms.core.myutils as utl
from scipy.optimize import leastsq, least_squares
# from lmfit import minimize, Parameters
from mswarms.core.model_lds import Model_LDS




import logging
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)  # remove runtimewarning @ leastsq

class Fit_LeastSquare:
    """Fit_LeastSquare

     Examples: 
     ----------
     ```
     fit_LS = Fit_LeastSquare(params_init, 
                   model_func, seq_X_train, method='LQ')
     fit_LS.minimize()
     fit_LS.params_opt.plot_seq_X_train_pred(seqX_s)

     
     ```

    """

    def __init__(self, 
                 params_init:Model_LDS, 
                 model_func, 
                 seq_X_train:np.ndarray, 
                 method='LS', # LS (least-square) / LM (lm-fit)
                 BOUNDS=np.inf, # LB/UB of params_Vec, default : INF (NO-BOUNDS)
                 WFIT='uniform' # weighted fitting = {'uniform', 'linear'}, default: uniform
                 ):

        # model/func/data settings
        self.model_func    = model_func
        self.seq_X_train   = seq_X_train

        #  param settings
        self.params_init:Model_LDS     = utl.dcopy(params_init)
        self.params_Vec:np.ndarray     = self.params_init.get_params_Vec()
        self.n_params                  = params_init.n_params
        self.params_opt:Model_LDS      = utl.dcopy(params_init)
        self.method = method
        self.BOUNDS = BOUNDS
        self.WFIT   = WFIT # weighted fitting
        
        # # LM-fitting (optional)
        # if(method=='LM' and BOUNDS is np.inf):
        #     self.params_lmfit = Parameters()
        #     for i in range(0, self.n_params):
        #         self.params_lmfit.add('p_%d'%(i), self.params_Vec[i])
        # if(method=='LM' and BOUNDS is not np.inf):
        #     self.params_lmfit = Parameters()
        #     for i in range(0, self.n_params):
        #         self.params_lmfit.add('p_%d'%(i), self.params_Vec[i], 
        #                                 min = self.params_Vec[i] - BOUNDS,
        #                                 max = self.params_Vec[i] + BOUNDS)



        # update current best params
        #self.params_opt = self.get_params_opt()
        #self.speed      =   utl.NAN
        #self.rmse       =   utl.NAN

    def minimize(self):

        #-------------------------------#
        if(self.method=='NO'):
            pass # do nothing
        elif(self.method=='LS' and self.BOUNDS is not np.inf):
            LB           =    self.params_Vec-self.BOUNDS;  UB =  self.params_Vec+self.BOUNDS
            result       =   least_squares(_residual_leastsq,  self.params_Vec,  bounds=(LB, UB), args=(self.model_func, self.params_init, self.seq_X_train, self.WFIT))
            self.params_Vec   =   result.x
        elif(self.method=='LS' and self.BOUNDS is np.inf):
            result       =  leastsq(_residual_leastsq,  self.params_Vec, args=(self.model_func, self.params_init, self.seq_X_train, self.WFIT)) 
            self.params_Vec   =  result[0]
        #-------------------------------#
        # elif(self.method=='LM'):
        #     params_lmfit   =   self.params_lmfit
        #     n_params       =   self.n_params
        #     out_lmfit      =   minimize(_residual_lmfit, params_lmfit, args=(self.model_func, self.params_init, n_params, self.seq_X_train, self.WFIT))
        #     for i in range(0,n_params):
        #          self.params_Vec[i] = out_lmfit.params['p_%d'%(i)]
        #-------------------------------#
        else:
            logging.warning(f'usage: method=NO/LS/LM')
        self.params_opt  =   self.get_params_opt()
        return self.params_opt

    def get_params_opt(self):
        params_opt = utl.dcopy(self.params_init)
        params_opt.set_params(self.params_Vec)
        return params_opt



def _residual_leastsq(params_Vec, model_func, params_init, seq_X_train, WFIT='uniform'):
    (len_seq_X, _) = np.shape(seq_X_train)
    params_init.set_params(params_Vec)
    seqX_pred = model_func(params_init, len_seq_X)
    res=seq_X_train.flatten() -seqX_pred.flatten()
    # weighted-fit
    if(WFIT is not 'uniform'): res=res*utl.func_Weight(len(res), WFIT)
    return res


# def _residual_lmfit(params_lm, model_func, params_init, n_parameters, seq_X_train, WFIT='uniform'):
#     params_Vec = np.zeros(n_parameters)
#     for i in range(0,n_parameters):
#         params_Vec[i] = params_lm['p_%d'%(i)]
#     return _residual_leastsq(params_Vec, model_func, params_init, seq_X_train, WFIT)
