"""
LDS fitting method
-------------------------

"""
import numpy as np
import mswarms.core.myutils as utl
import matplotlib.pyplot as plt
from pykalman import KalmanFilter


import logging
logger = logging.getLogger(__name__)
DBG = False #True # speed (True ~= False)

N_TRIAL=4
N_ITER=10
        
class Fit_em_LDS:
    """Fit_LDS

     Examples: 
     ----------
     ```
     fit_em_LDS = Fit_em_LDS(model_func, seq_X_train, figfn)
     
     ```

    """
    def __init__(self, model_lds, 
                  seq_X_train:np.ndarray, 
                  figfn=''):

        self.figfn         = figfn
        self.seq_X_train   =  seq_X_train
        self.model_lds     =  model_lds
        self.dim_hidden    =  model_lds.dim_hidden
        self.dim_seq_X     =  model_lds.dim_seq_X
        #self.len_seq_X     =  model_lds.len_seq_X
        self.model_kf      =  _init_KF(model_lds)
        _update_model_lds_from_kf(self.model_lds, self.model_kf)


    def fit_em(self, TRIALS=N_TRIAL, viz=False):
        seq_X_train = utl.dcopy(self.seq_X_train) # len_seq_X x dim_seq_X
        (len_seq_X, dim_seq_X) = np.shape(seq_X_train)
        dim_hidden   =  self.dim_hidden
        model_kf     =  self.model_kf
        model_lds    =  self.model_lds
        # add noize
        seq_X_train += utl.ZERO*np.random.rand(len_seq_X, dim_seq_X)
        if(DBG): logging.warning("kf.em: dim_seq_X=%d, len_seq_X=%d, dim_hidden=%d"%(dim_seq_X, len_seq_X, dim_hidden))
        if(DBG): logging.warning("start EM algorithm ... )")
        time_st = utl.time_st()
        model_kf_best = []; model_lds_best = []; rmse_best = utl.INF
        model_kf_i = utl.dcopy(model_kf); model_lds_i = utl.dcopy(model_lds);
        for i in range(0, TRIALS):
            model_kf_i.em(X=seq_X_train, n_iter=N_ITER)
            _update_model_lds_from_kf(model_lds_i, model_kf_i)
            (Sta, seq_X_pred)   =  model_lds_i.generate(len_seq_X)
            rmse_i = utl.RMSE(seq_X_train, seq_X_pred)
            if(DBG): logging.warning("[%d/%d] %.4f (best:%.4f) (iter: %d)"%(i+1,TRIALS, rmse_i, rmse_best,  N_ITER)) 
            if(rmse_i < rmse_best): # if it finds better model, then, update model_best
                rmse_best       =  rmse_i
                model_kf_best   =  utl.dcopy(model_kf_i)
                model_lds_best  =  utl.dcopy(model_lds_i)
        # use best model
        self.model_kf  =  model_kf_best
        self.model_lds =  model_lds_best
        self.rmse      =  rmse_best
        self.speed     =  utl.time_ed(time_st)
        if(DBG): logging.warning("end (time: %f, rmse: %f)"%(self.speed, self.rmse))
        #_update_model_lds_from_kf(self.model_lds, self.model_kf)
        if(self.figfn != '' or viz): self.plot_result(viz)
        return (self.model_lds)

    def plot_result(self, viz=False):
        _plot_result(self, self.figfn, viz)



def _init_KF(model_LDS):
    """_init_KF (initialize kalman filter parameters)
    
        KF parameters:
        p = np.random.random(dim_hidden)*utl.ZERO       # p: transition_offsets
        Q = np.random.random((dim_hidden,dim_hidden))     # Q: transition_matrices
        u = np.random.random(dim_seq_X)*utl.ZERO         # u: observation_offsets
        V = np.random.random((dim_seq_X,dim_hidden))       # V: observation_matrices

    """
    s_0 =  model_LDS.s_0
    p   =  model_LDS.p
    Q   =  model_LDS.Q
    u   =  model_LDS.u
    V   =  model_LDS.V
    # set KF params
    model_kf = KalmanFilter(
            transition_offsets   = p,
            transition_matrices  = Q,  
            observation_offsets  = u,
            observation_matrices = V, 
            initial_state_mean   = s_0,
            #transition_covariance  = np.eye(k)*tl.ZERO, #((k,k)), 
            #observation_covariance = np.eye(d)*tl.ZERO, #((k,k)), 
            #n_dim_state=k, n_dim_obs=d,
            em_vars=[
                'transition_matrices', 
                'transition_covariance', 
                'transition_offsets', 
                'observation_matrices',
                'observation_covariance',
                'observation_offsets', 
                'initial_state_mean', 
                'initial_state_covariance'])
    return model_kf

def _update_model_lds_from_kf(model_lds, model_kf):
    model_lds.p   = model_kf.transition_offsets 
    model_lds.Q   = model_kf.transition_matrices - np.eye(model_lds.dim_hidden)  
    model_lds.u   = model_kf.observation_offsets
    model_lds.V   = model_kf.observation_matrices
    model_lds.s_0 = model_kf.initial_state_mean


def _plot_result(model, figfn, viz=True):
    _update_model_lds_from_kf(model.model_lds, model.model_kf)
    seq_X_train    =  model.seq_X_train
    (len_seq_X, dim_seq_X) = np.shape(seq_X_train)
    #len_seq_X      =  model.len_seq_X
    (Sta, Obs)     =  model.model_lds.generate(len_seq_X)
    (g_Sta, g_Obs) =  _generate(model, len_seq_X)
    (f_Sta, f_Obs) =  _filter(model)
    (s_Sta, s_Obs) =  _smoother(model)
    #
    fig = plt.figure(figsize=(8, 6))
    #
    plt.subplot(421)
    plt.plot(Sta, label='states(filter)')
    plt.title("States (filter)")
    plt.subplot(422)
    plt.plot(seq_X_train, '--', label='org')
    utl.resetCol()
    plt.plot(Obs, '-', label='gen(filter)')
    plt.title("Generated (model_lds), rmse=%f"%(utl.RMSE(seq_X_train, Obs)))
    #
    plt.subplot(423)
    plt.plot(f_Sta, label='states(filter)')
    plt.title("States (filter)")
    plt.subplot(424)
    plt.plot(seq_X_train, '--', label='org')
    utl.resetCol()
    plt.plot(f_Obs, '-', label='gen(filter)')
    plt.title("Generated (filter), rmse=%f"%(utl.RMSE(seq_X_train, f_Obs)))
    #
    plt.subplot(425)
    plt.plot(s_Sta, label='states(filter)')
    plt.title("States (smoother)")
    plt.subplot(426)
    plt.plot(seq_X_train, '--', label='org')
    utl.resetCol()
    plt.plot(s_Obs, '-', label='gen(filter)')
    plt.title("Generated (smoother), rmse=%f"%(utl.RMSE(seq_X_train, s_Obs)))
    #
    plt.subplot(427)
    plt.plot(g_Sta, label='states(filter)')
    plt.title("States (generate)")
    plt.subplot(428)
    plt.plot(seq_X_train, '--', label='org')
    utl.resetCol()
    plt.plot(g_Obs, '-', label='gen(filter)')
    plt.title("Generated (generate), rmse=%f"%(utl.RMSE(seq_X_train, g_Obs)))
    #
    fig.set_tight_layout(True)
    if(figfn!=''): plt.savefig('%s_fit.pdf'%(figfn))
    if(not viz): plt.close()


def _filter(model):
    model_kf=model.model_kf
    observations=model.seq_X_train
    # Estimate the hidden states using observations up to and including
    # time t for t in [0...n_timesteps-1].  This method outputs the mean and
    # covariance characterizing the Multivariate Normal distribution for
    #   P(x_t | z_{1:t})
    f_state = model_kf.filter(observations)[0]
    f_obs=np.dot(model_kf.observation_matrices, f_state.T).T+model_kf.observation_offsets
    return (f_state, f_obs)

def _smoother(model):
    model_kf=model.model_kf
    observations=model.seq_X_train
    # Estimate the hidden states using all observations.  These estimates
    # will be 'smoother' (and are to be preferred) to those produced by
    # simply filtering as they are made with later observations in mind.
    # Probabilistically, this method produces the mean and covariance
    # characterizing,
    #    P(x_t | z_{1:n_timesteps})
    s_state = model_kf.smooth(observations)[0]
    s_obs=np.dot(model_kf.observation_matrices, s_state.T).T+model_kf.observation_offsets
    return (s_state, s_obs)


def _generate(model, len_seq_X):
    model_kf=model.model_kf
    dim_hidden=model.dim_hidden
    #len_seq_X = model.len_seq_X
    # Estimate the state without using any observations.  This will let us see how
    # good we could do if we ran blind.
    g_state=np.zeros((len_seq_X, dim_hidden))
    for t in range(len_seq_X - 1):
        if t == 0:
            g_state[t] = model_kf.initial_state_mean
        g_state[t + 1] = (
        np.dot(model_kf.transition_matrices, g_state[t])
        + model_kf.transition_offsets
        )
    g_obs=np.dot(model_kf.observation_matrices, g_state.T).T+model_kf.observation_offsets
    return (g_state, g_obs)

