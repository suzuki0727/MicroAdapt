"""
Time series sequences
-------------------------

"""

import logging
from typing import Optional
import matplotlib.pyplot as plt
import mswarms.core.myutils as utl
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)

class TimeSequence:
     """TimeSequence

     Parameters:
     ----------
     df: DataFrame (pandas)
     
     Examples: 
     ----------
     ```
     df=pd.DataFrame(data={'col1': [1, 2], 'col2': [3, 4]})
     ts=TimeSequence(df)
     ts.print()
     ts.plot()
     ```

     """

     def __init__(self):
          # (X,y)
          self.X_exists    = False
          self.y_exists    = False
          # init params
          self.col_dims_X  = None
          self.seq_X       = None
          self.col_dims_y  = None
          self.seq_y       = None
          self.name        = ''
          # init scaler (=None)
          self.scaler      =  None



     # def __getitem__(self, key):
     #      return self.__dict__[key]
     # def __setitem__(self, key, value):
     #      self.__dict__[key] = value
     def __str__(self):
          return f'[TimeSequence] len_seq_X: {np.shape(self.seq_X)}' #rmse:{self.rmse:.2f}, speed:{self.speed:.2f}'
     def __repr__(self):
          return f'[TimeSequence] ' #rmse:{self.rmse:.2f}, speed:{self.speed:.2f}'



     def load_csv(self, fn_seq_X=None, fn_seq_y=None, name=''):
          # --- Load CSV data 
     # def Load_CSV(fn_seq_X=None, fn_seq_y=None, name=''):  
          """Create sequence from csv file

          Parameters
          ----------
          fn_seq_X : str
               sequence X filename
          fn_seq_y : str, optional
               sequence y filename

          # Returns
          # -------
          # ts: TimeSequence
          #      time sequence (from csv file)
          """   
          df_X = None; df_y = None
          if(fn_seq_X is not None):
               df_X = pd.read_csv(fn_seq_X, sep=',', header=0, engine='python')
          if(fn_seq_y is not None):
               df_y = pd.read_csv(fn_seq_y, sep=',', header=0, engine='python')

          self.set_df(df_X=df_X, df_y=df_y, name=name)
          # ts = TimeSequence(df_X=df_X, df_y=df_y, name=name)
          # return ts


     def set_df(self, 
                  df_X: Optional[pd.DataFrame] = None, 
                  df_y: Optional[pd.DataFrame] = None,
                  name: str=''):

          self.name  = name
          # dataframe -> ndarray
          if(df_X is not None):  
               self.X_exists    =  True
               self.col_dims_X  =  df_X.columns     # labels (e.g., 1dim, 2dim, ...)
               self.seq_X       =  df_X.to_numpy()  # ndarray (len_seq x dim_seq_X)
          if(df_y is not None): 
               self.y_exists    =  True
               self.col_dims_y  =  df_y.columns     # labels (e.g., alert_ID, ...)
               self.seq_y       =  df_y.to_numpy()  # ndarray (len_seq x dim_seq_y)
          # seq_X [len x dim]
          (self.len_seq_X, self.dim_seq_X) = np.shape(self.seq_X)
          # padding seq_y if None
          if(df_X is not None and df_y is None):
               self.seq_y       =  np.zeros((self.len_seq_X, 1))


     def append_ts(self, ts_new):
          self.seq_X = np.append(self.seq_X, ts_new.seq_X, axis = 0)
          # seq_X [len x dim]
          (self.len_seq_X, self.dim_seq_X) = np.shape(self.seq_X)
          logging.warning(f'append_ts (new): {self.len_seq_X} x {self.dim_seq_X}')

     def subseq_ts(self, t_st, t_ed):
          ts_new:TimeSequence = utl.dcopy(self)
          ts_new.seq_X = ts_new.seq_X[t_st:t_ed,:]
          (ts_new.len_seq_X, ts_new.dim_seq_X) = np.shape(ts_new.seq_X)
          return ts_new

     def create_df_nf(self):
          df_seq_X  = pd.DataFrame(self.seq_X, columns=self.col_dims_X)
          df_seq_X  = pd.melt(df_seq_X, var_name='unique_id', value_name='y')
          df_seq_X['ds'] = pd.Timestamp('2000-01-01T12') #'2020-01-01panda'
          return df_seq_X

     def Save_CSV(self, dir_output:str, head_N=utl.INF):
          logging.warning(f'save: {dir_output}, name: {self.name}')
          if(self.X_exists):
               utl.mkdir(f'{dir_output}X/')
               df_X=pd.DataFrame(self.seq_X)
               df_X.columns = self.col_dims_X
               # print(df_X)
               if(head_N < len(df_X)): df_X = df_X.head(head_N) # (optional) save only top N rows
               df_X.to_csv(f'{dir_output}X/{self.name}', index=False)
          if(self.y_exists):
               utl.mkdir(f'{dir_output}y/')
               df_y=pd.DataFrame(self.seq_y)
               df_y.columns = self.col_dims_y
               if(head_N < len(df_y)): df_y = df_y.head(head_N) # (optional) save only top N rows
               df_y.to_csv(f'{dir_output}y/{self.name}', index=False)



     def generate_multi_scale_seq_X_H(self, num_levels, len_moving_average_H, fn='', viz=False):
          self.seq_X_H  =  []
          if(num_levels > len(len_moving_average_H)): logging.warning('num_level > len(len_moving_average_H)'); utl.myerror()
          # create multi-scale MA window (sort->select)
          len_moving_average_H_tmp = utl.dcopy(len_moving_average_H)
          len_moving_average_H_tmp.sort(reverse=True)
          len_moving_average_H_tmp  =  len_moving_average_H_tmp[-num_levels:]
          # compute seq_X at each level
          seq_X_i       =  utl.dcopy(self.seq_X)
          #--------------------------------#
          # multi-scale
          for i in range(0, num_levels-1):
               self.seq_X_H.append(utl.smoothMA(seq_X_i, len_moving_average_H_tmp[i]))
               seq_X_i = seq_X_i - self.seq_X_H[i]
          # residual
          self.seq_X_H.append(seq_X_i)
          #--------------------------------#
          plt.figure(figsize=(6,5))
          plt.subplot(num_levels+2, 1,1)
          plt.plot(self.seq_X)
          plt.ylabel('Original')
          for i in range(0, num_levels):
               plt.subplot(num_levels+2, 1,i+2)
               plt.plot(self.seq_X_H[i])
               plt.ylabel(f'Level {i}')
          plt.subplot(num_levels+2, 1,num_levels+2)
          plt.plot(np.nansum(self.seq_X_H, axis=0))
          plt.ylabel(f'sum(seq_X_H)')
          plt.tight_layout()
          if(fn!=''): plt.savefig(fn)
          if(not viz): plt.close()
          #--------------------------------#



     def change_sampling_rate_seq_X(self, sampling_wd:int=1):
          self.seq_X = utl.smootherAVG(self.seq_X, wd=sampling_wd)
          return self

     def smooth_MA_seq_X(self, len_window_size:int=1):
          self.seq_X = utl.smoothMA(self.seq_X, wd=len_window_size)
          #self.seq_X = utl.smoothMAo(self.seq_X, wd=len_window_size)
          #self.seq_X = utl.make_smooth_MA_online(self.seq_X, len_window_size)
          return self

     def normalize_seq_X(self, scaler=None):
          seq_X, scaler  =   _normalize_seqX(self.seq_X, scaler=scaler)
          self.seq_X     =   seq_X
          self.scaler    =   scaler
          return self

     
     def plot_sequence(self, plot_y=True, fsize=[6,2], fn='', viz=True):
          fig=plt.figure(figsize=fsize) #, dpi= 100, facecolor='w', edgecolor='k')
          if(plot_y and self.y_exists): 
               fig = plt.figure(figsize=(6,2))
               gs = GridSpec(4, 4,wspace=0.8, hspace=.8) 
               ss1 = gs.new_subplotspec((0, 0),  colspan=4, rowspan=1)  
               ss2 = gs.new_subplotspec((1, 0),  colspan=4, rowspan=3)  
               #--------------------------------#
               ax1 = plt.subplot(ss1)
               plt.xticks([])
               plt.yticks([])
               plt.imshow(np.expand_dims(self.seq_y, axis=0), aspect='auto', cmap="Blues") 
               #plt.plot(self.seq_y, 'r--')               
               #--------------------------------#
               ax2 = plt.subplot(ss2)
               #plt.plot(self.seq_X_ticks, self.seq_X)
               plt.plot(self.seq_X)
               plt.xlim([0, len(self.seq_X)])
               #plt.xlim([self.seq_X_ticks[0], self.seq_X_ticks[-1]])
               plt.xlabel('Time')
               plt.ylabel('Value')
               #--------------------------------#
          else:
               plt.plot(self.seq_X)
               plt.xlim([0, len(self.seq_X)])
               plt.xlabel('Time')
               plt.ylabel('Value')
               plt.legend(self.col_dims_X, loc='upper left')
               plt.tight_layout()
          if(fn!=''): plt.savefig(fn)
          if(not viz): plt.close()


def _normalize_seqX(X_org:np.ndarray, 
                    scaler_type='MinMaxScaler', 
                    scaler=None):
     # --- if scaler is None, init scaler(MinMax/Standard/MaxAbs) 
     if(scaler is None):
          # if scaler_type is None: 
          #      scaler = MinMaxScaler(feature_range=(0, 1))
          if scaler_type == 'MinMaxScaler': 
               scaler = MinMaxScaler()
          if scaler_type == 'StandardScaler': 
               scaler = StandardScaler()
          if scaler_type == 'MaxAbsScaler': 
               scaler = MaxAbsScaler()
          scaler = scaler.fit(X_org)
     # --- transform X_org -> X_scaled
     X_scaled:np.ndarray = scaler.transform(X_org)
     return X_scaled, scaler