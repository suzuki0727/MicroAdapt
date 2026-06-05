"""
model: LDS (linear dynamical system)
-------------------------



"""
import numpy as np
import mswarms.core.myutils as utl
# from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

import logging
logger = logging.getLogger(__name__)


class Model_LDS:
    """Model_LDS
        ds(t)/dt = p + Q s(t)  \\
        e(t)     = u + V s(t)  \\
            (s(0) = s_0)

     Examples: 
     ----------
     ```
     params = Model_LDS()
     
     ```

    """


    #def __init__(self, dim_hidden:int, dim_seq_X:int, len_seq_X:int): 
    def __init__(self, dim_hidden:int, dim_seq_X:int): 
        self.n_params = dim_hidden
        self.dim_hidden  =  dim_hidden # dim_hidden: dim_seq_X_Sta
        self.dim_seq_X   =  dim_seq_X   # d: dim_seq_X_Obs
        #self.len_seq_X   =  len_seq_X  # k: n: len_seq_X
        self.s_0:np.ndarray  = np.random.rand(dim_hidden)
        self.p:np.ndarray    = np.random.rand(dim_hidden) * utl.ZERO
        self.Q:np.ndarray    = np.random.rand(dim_hidden, dim_hidden) 
        self.u:np.ndarray    = np.random.rand(dim_seq_X) * utl.ZERO
        self.V:np.ndarray    = np.random.rand(dim_seq_X, dim_hidden)
        #self.Sta = np.zeros((len_seq_X, dim_hidden)) 
        #self.Obs = np.zeros((len_seq_X, dim_seq_X)) 
        self.FULL_FIT = False ; self.FIT_p = False; self.FIT_Q = False
 

    def __getitem__(self, key):
        return self.__dict__[key]
    def __setitem__(self, key, value):
        self.__dict__[key] = value
    def __str__(self):
        return str(self.__dict__)
    def __repr__(self):
        return str(self.__dict__)
    
    # Obs(t) = Sta(t)
    def set_Static_Params(self):
        self.p *= 0
        self.Q *= 0
        self.u *= 0
        self.V *= 1

    def set_Fit_Type(self, type:str): # = { DEFAULT | FULL | FIT_p | FIT_Q }
        self.FULL_FIT = False ; self.FIT_p = False; self.FIT_Q = False
        if(type is 'FULL'):    self.FULL_FIT = True
        if(type is 'FIT_p'):   self.FIT_p    = True
        if(type is 'FIT_Q'):   self.FIT_Q    = True



    def generate(self, n):  
        # speed: RK = about 3-4x Euler
        RK = False
        dt = 1 #float(dps)
        dim_hidden = self.dim_hidden
        s_0 = self.s_0
        p   = self.p
        Q   = self.Q
        u   = self.u
        V   = self.V
        #Sta = self.Sta
        #Obs = self.Obs
        # (1) compute latent states - Sta[n x dim_hidden]
        Sta=np.zeros((n,dim_hidden)) 
        Sta[0] = s_0
        for t in range(0,n-1): 
            if(RK): # Runge-Kutta (RK4) method
                f1=dFunc(t, Sta[t], p, Q)
                f2=dFunc(t, Sta[t]+dt/2.0*f1,  p, Q)
                f3=dFunc(t, Sta[t]+dt/2.0*f2,  p, Q)
                f4=dFunc(t, Sta[t]+dt*f3,      p, Q)
                Sta[t+1]=Sta[t]+dt/6.0*(f1 + 2.0*f2 + 2.0*f3 + f4)
            else:   # Euler method
                Sta[t+1]=Sta[t] + dt*dFunc(t, Sta[t], p, Q)
        # (2) compute observations - Obs[n x d]               
        Obs= u + np.dot(V, Sta.T).T
        return (Sta, Obs) 
    
    # def generate_ivp(self, seq_X_ticks):
    #     # https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
    #     len_seq_X = len(seq_X_ticks)
    #     s_0 = self.s_0
    #     p   = self.p
    #     Q   = self.Q
    #     u   = self.u
    #     V   = self.V
    #     sol = solve_ivp(fun=dFunc, t_span=[0,len_seq_X], t_eval=seq_X_ticks, y0=s_0, args=(p, Q), method='RK45')
    #     Sta = sol.y.T
    #     Obs = u + np.dot(V, Sta.T).T
    #     return (Sta, Obs)

    
    def set_params(self, params_Vec:np.ndarray):
        self.s_0 = params_Vec
        if(self.FULL_FIT):
            dim_hidden = self.dim_hidden
            dim_seq_X = self.dim_seq_X
            # s_0 [dim_hidden]
            k_idx = 0;  k_len = dim_hidden
            self.s_0 = params_Vec[k_idx:k_idx + k_len]
            # p [dim_hidden]
            k_idx += k_len; k_len = dim_hidden
            self.p   = params_Vec[k_idx:k_idx + k_len]
            # Q [dim_hidden x dim_hidden]
            k_idx += k_len; k_len = dim_hidden * dim_hidden
            self.Q   = params_Vec[k_idx:k_idx + k_len]
            self.Q   = self.Q.reshape(dim_hidden, dim_hidden)
            # u [dim_seq_X]
            k_idx += k_len; k_len = dim_seq_X
            self.u   = params_Vec[k_idx:k_idx + k_len]
            # V [dim_seq_X x dim_hidden]
            k_idx += k_len; k_len = dim_seq_X * dim_hidden
            self.V   = params_Vec[k_idx:k_idx + k_len]
            self.V   = self.V.reshape(dim_seq_X, dim_hidden)
        if(self.FIT_p):
            dim_hidden = self.dim_hidden
            dim_seq_X = self.dim_seq_X
            # s_0 [dim_hidden]
            k_idx = 0;  k_len = dim_hidden
            self.s_0 = params_Vec[k_idx:k_idx + k_len]
            # p [dim_hidden]
            k_idx += k_len; k_len = dim_hidden
            self.p   = params_Vec[k_idx:k_idx + k_len]
        if(self.FIT_Q):
            dim_hidden = self.dim_hidden
            dim_seq_X = self.dim_seq_X
            # s_0 [dim_hidden]
            k_idx = 0;  k_len = dim_hidden
            self.s_0 = params_Vec[k_idx:k_idx + k_len]
            # Q [dim_hidden x dim_hidden]
            k_idx += k_len; k_len = dim_hidden * dim_hidden
            self.Q   = params_Vec[k_idx:k_idx + k_len]
            self.Q   = self.Q.reshape(dim_hidden, dim_hidden)                        
        return self

    def get_params_Vec(self):
        params_Vec = self.s_0
        if(self.FULL_FIT):
            s_0 = self.s_0
            p   = self.p
            Q   = self.Q
            u   = self.u
            V   = self.V
            params_Vec:np.ndarray = np.concatenate((s_0, p, Q.flatten(), u, V.flatten()))    
        if(self.FIT_p):
            s_0 = self.s_0
            p   = self.p
            params_Vec:np.ndarray = np.concatenate((s_0, p)) 
        if(self.FIT_Q):
            s_0 = self.s_0
            Q   = self.Q
            params_Vec:np.ndarray = np.concatenate((s_0, Q.flatten()))                                    
        return params_Vec
        


    def plot_seq_X_train_pred(self, seq_X_train, figsize=(4,2), figfn='', viz=True):
        (len_seq_X, _) = np.shape(seq_X_train)
        seq_X_pred  =  model_func(self, len_seq_X)
        fig = plt.figure(figsize=figsize)
        plt.plot(seq_X_train, '--')
        utl.resetCol()
        plt.plot(seq_X_pred, '-')
        plt.title('rmse: %f'%(utl.RMSE(seq_X_train, seq_X_pred)))
        if(figfn!=''): plt.savefig(figfn) #, 'png')
        if(viz==False): plt.close()


def dFunc(t, Sta, p, Q):
    dSta = p + (np.dot(Q, Sta))
    return dSta


def model_func(params, len_seq_X:int):
    (Sta, Obs) = params.generate(len_seq_X)
    seq_X_pred = Obs
    return seq_X_pred




