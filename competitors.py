"""
competitors_forecast_core
- train 
- pred 
-------------------------

"""
import logging

import matplotlib.pyplot as plt
import mswarms.core.myutils as utl
from mswarms.mswarms_core import MSwarms_CORE
import pandas as pd

from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS, NHITS, PatchTST, TFT, Informer, FEDformer
# from neuralforecast.models import TSMixer
from neuralforecast.auto import AutoFEDformer

import numpy as np
from mswarms.core.mparams import MSwarm_Parameters
from mswarms.core.time_sequence import TimeSequence
from tqdm import tqdm

from darts import TimeSeries
from darts.models import NBEATSModel, NHiTSModel, TFTModel, TCNModel, RNNModel, VARIMA, TSMixerModel, LightGBMModel, XGBModel
# from darts.models import NBEATSModel, NHiTSModel, TFTModel, TCNModel, RNNModel, VARIMA


logger = logging.getLogger(__name__)
#================================================================#
#
# MSwarms_CORE
#
#================================================================#
class Competitors:
    """Competitors

     Examples: 
     ----------
     ```
     comps = Competitors(msws, dir_output)
     
     ```

    """


    def __init__(self, msws:MSwarms_CORE, dir_output:str, model_type='darts'):
        #--------------------------------#
        self.msws = msws
        #--------------------------------#
        self.horizon        = msws.params.len_forecast_window_seq_X + msws.params.len_report_window
        self.input_size     = msws.params.len_current_window
        # self.season_length  = msws.params.len_forecast_window_seq_X 
        logging.warning(f'horizon: {self.horizon}, input_size: {self.input_size}')
        #--------------------------------#
        self.dir_output = dir_output
        #--------------------------------#
        utl.mkdir(self.dir_output)
        logging.warning(f'horizon (len_forecast_window): {self.horizon}')
        #--------------------------------#
        self.accr = {"accelerator": "gpu", "devices": [0]}
        self.n_epochs  = 100 # default: 100 
        self.max_steps = 100 # default: 100  #20
        #--------------------------------#
        self.model_set   = []
        self.model_names = []
        #--------------------------------#
        if(model_type=='neuralforecast'):  self.set_models_nf()
        elif(model_type=='darts'):         self.set_models_darts()
        else: logging.warning('usage: model_type=neuralforecast/darts'); utl.myerror()
        #--------------------------------#
        self.speed_train_set          = {} #np.zeros((len(self.model_set)))
        self.speed_test_set           = {}
        self.accuracy_test_set        = {}
        self.seq_X_forecast_set       = {}
        #--------------------------------#


    #--------------------------------#
    def set_models_darts(self):
        self.model_type = 'darts'
        self.model_set = [
            VARIMA(),
            LightGBMModel(lags=self.input_size,output_chunk_length=self.horizon),
            XGBModel(     lags=self.input_size, output_chunk_length=self.horizon),
            RNNModel(     input_chunk_length= self.input_size, output_chunk_length=self.horizon,  training_length = self.input_size+self.horizon, model='RNN', n_epochs = self.n_epochs),
            NBEATSModel(  input_chunk_length= self.input_size, output_chunk_length=self.horizon,  n_epochs = self.n_epochs,  pl_trainer_kwargs=self.accr),
            NHiTSModel(   input_chunk_length= self.input_size, output_chunk_length=self.horizon,  n_epochs = self.n_epochs,  pl_trainer_kwargs=self.accr),
            TFTModel(     input_chunk_length= self.input_size, output_chunk_length=self.horizon,  add_relative_index=True,  n_epochs = self.n_epochs),
            TSMixerModel( input_chunk_length= self.input_size, output_chunk_length=self.horizon,  use_reversible_instance_norm=True,  n_epochs = self.n_epochs),
            ]
        self.model_names = [
            'ARIMA',
            'LightGBM',
            'XGBoost',
            'deepAR',
            'NBEATS',
            'NHITS',
            'TFT',
            'TSMixer',
        ]
    #--------------------------------#
    def set_models_nf(self):
        self.model_type = 'neuralforecast'
        self.model_set = [
            NeuralForecast(models= [PatchTST(input_size=self.input_size, h=self.horizon, max_steps=self.max_steps)], freq='M'),
            NeuralForecast(models=   [NBEATS(input_size=self.input_size, h=self.horizon, max_steps=self.max_steps)], freq='M'),
            NeuralForecast(models=    [NHITS(input_size=self.input_size, h=self.horizon, max_steps=self.max_steps)], freq='M'),
            # NeuralForecast(models=  [TSMixer(input_size=self.input_size, h=self.horizon, max_steps=self.max_steps)], freq='M'),
        ]
        self.model_names = [
            'PatchTST',
            'NBEATS',
            'NHITS',
            # 'TSMixer',
        ]
    #--------------------------------#


    def train_all(self, ts_train:TimeSequence):
        num_models = len(self.model_set)
        for model_idx in range(0, num_models):
            self.speed_train_set[model_idx] = self.train_m(ts_train, model_idx)
        logging.warning(f'# ================================================ #')
        logging.warning(f'#  model_train: {self.model_names}')
        logging.warning(f'#  speed_train: {self.speed_train_set}')
        logging.warning(f'# ================================================ #')

    def predict_all(self, ts_scan:TimeSequence, want_plot_SS=False):
        num_models = len(self.model_set)
        for model_idx in range(0, num_models):
            (seq_X_pred, speed_pred) = self.predict_m(ts_scan, model_idx, want_plot_SS)
            self.seq_X_forecast_set[model_idx]  =  seq_X_pred
            self.speed_test_set[model_idx]      =  speed_pred
            self.accuracy_test_set[model_idx]   =  utl.accuracy_metrics(ts_scan.seq_X, seq_X_pred)
    


    def train_m(self, ts_train:TimeSequence, model_idx:int):
        logging.warning(f'# ================================================ #')
        logging.warning(f'#  model.fit : [ {self.model_names[model_idx]} ]')
        logging.warning(f'# ================================================ #')
        #--------------------------------#
        self.ts_train:TimeSequence    = ts_train
        #--------------------------------#
        model_name = self.model_names[model_idx]
        model      = self.model_set[model_idx]
        logging.warning(f'model fitting: {model_name, model}')
        #--------------------------------#
        time_st      =  utl.time_st()
        #--------------------------------#
        if(self.model_type == 'darts'):
            data_train = TimeSeries.from_values(self.ts_train.seq_X)
        elif(self.model_type == 'neuralforecast'):
            data_train = utl.ndarray2dfnf(self.ts_train.seq_X)
        else: # if, darts
            logging.warning('darts/neuralforecast')
            utl.myerror()
        #--------------------------------#
        model.fit(data_train) 
        #--------------------------------#
        speed_train   =  utl.time_ed(time_st)
        #--------------------------------#
        dir_model = f'{self.dir_output}{model_name}/'
        logging.warning(f'mkdir: {dir_model}')
        utl.mkdir(dir_model)
        return speed_train



    def predict_m(self, ts_scan:TimeSequence, model_idx:int, want_plot_SS):
        logging.warning(f'# ================================================ #')
        logging.warning(f'#  model.predict : [ {self.model_names[model_idx]} ]')
        logging.warning(f'# ================================================ #')
        self.ts_test:TimeSequence    = ts_scan
        self.mn=float(np.min(self.ts_test.seq_X.flatten()))
        self.mx=float(np.max(self.ts_test.seq_X.flatten()))
        (len_seq_X, dim_seq_X) = np.shape(self.ts_test.seq_X)
        num_subseqs  =  int(( len_seq_X - self.msws.params.len_monads ) / self.msws.params.len_report_window ) 
        seq_X_forecast:np.ndarray    =  np.zeros((len_seq_X, dim_seq_X))*utl.NAN
        speed_pred:np.ndarray = np.zeros((len_seq_X))
        #--------------------------------#
        model_name = self.model_names[model_idx]
        model      = self.model_set[model_idx]
        figdir     = self.dir_output + model_name + '/figs/'
        utl.mkdir(figdir+'_ss/')
        logging.warning(f'model: {model_name}')
        # for t_idx in tqdm(range(0, num_subseqs)):
        for t_idx in range(0, num_subseqs):
            #--------------------------------#
            t_s    =   t_idx * self.msws.params.len_report_window
            t_e    =   t_s   + self.msws.params.len_current_window
            tf_s   =   t_e   + self.msws.params.len_forecast_window_seq_X
            tf_e   =   tf_s  + self.msws.params.len_report_window
            seq_X_C           =  self.ts_test.seq_X[t_s:t_e]
            seq_X_CFP_true    =  self.ts_test.seq_X[t_s:tf_e]
            #--------------------------------#
            #--------------------------------#
            time_st         =  utl.time_st()
            #--------------------------------#
            #--------------------------------#
            seq_X_CFP_pred = _predict_C(model, self.model_type, model_name, seq_X_C, self.msws.params)
            #--------------------------------#
            #--------------------------------#
            speed_pred[tf_s:tf_e]   =  utl.time_ed(time_st)
            #--------------------------------#
            if(want_plot_SS):
                plt.figure() #figsize=(3,1))
                _plot_true_and_pred_seq_X(seq_X_C, seq_X_CFP_true, seq_X_CFP_pred, 
                    t_s, t_e, tf_s, tf_e, self.mn, self.mx)
                plt.savefig(f'{figdir}/_ss/ss_{t_idx:05d}.png')
                plt.close() 
            #--------------------------------#
            seq_X_forecast[tf_s:tf_e] = seq_X_CFP_pred[-self.msws.params.len_report_window:]
            #--------------------------------#
        if(want_plot_SS): 
            try: 
                utl.make_gif_from_folder(f'{figdir}/_ss/', f'{figdir}ss.gif', remove_folder=True)
                # utl.make_mp4_from_png(f'{figdir}/_ss/', f'{figdir}animation.mp4', remove_folder=True)
            except: logging.warning('cannot create gif file')

    
        #--------------------------------#
        np.savetxt(f'{figdir}/seq_X_true', self.ts_test.seq_X,  delimiter=",")
        np.savetxt(f'{figdir}/seq_X_pred', seq_X_forecast, delimiter=",")
        #--------------------------------#
        plt.figure(figsize=(6,4))
        plt.subplot(411)
        plt.plot(self.ts_test.seq_X)
        plt.title('Original sequence: seq_X')
        plt.subplot(412)
        plt.plot(seq_X_forecast)
        plt.title(f'Forecasted sequence: seq_X(f)  (horizon): {self.horizon}') #, len_out (forecast+report window): {self.len_forecast_window}')
        plt.subplot(413)
        plt.plot(utl.RMSE_each(self.ts_test.seq_X, seq_X_forecast), label='forecast')
        plt.legend(loc='upper left')
        #accuracy_rmse = utl.accuracy_metrics(self.ts_test.seq_X, seq_X_forecast)['RMSE']
        accuracy_mse = utl.accuracy_metrics(self.ts_test.seq_X, seq_X_forecast)['MSE']
        accuracy_mae  = utl.accuracy_metrics(self.ts_test.seq_X, seq_X_forecast)['MAE']
        accuracy_r2   = utl.accuracy_metrics(self.ts_test.seq_X, seq_X_forecast)['R2']
        plt.title(f'Forecasting errors: mse:{accuracy_mse:.4f}, mae:{accuracy_mae:.4f}, R2:{accuracy_r2:.4f}')
        #plt.title(f'Forecasting errors: avg. {utl.mynanmean(utl.RMSE_each(self.ts_test.seq_X, seq_X_forecast)):.4f}')
        plt.subplot(414)
        plt.plot(speed_pred)
        plt.title(f'scalability ({model_name}): avg. { utl.mynanmean(speed_pred):.4f}')
        plt.tight_layout()
        plt.savefig(f'{figdir}/results.png')
        plt.close()
        #--------------------------------#
        return seq_X_forecast, speed_pred

    



    def compute_results(self):
        num_models   =  len(self.model_set)
        #--------------------------------#
        results_all       =   {}
        speed_train       =   {}
        speed_pred_avg    =   {} 
        rmse_avg          =   {}
        accuracy_pred     =   {}
        #--------------------------------#
        for model_idx in range(0, num_models):
                speed_train[self.model_names[model_idx]]    = self.speed_train_set[model_idx]
                speed_pred_avg[self.model_names[model_idx]] = utl.mynanmean(self.speed_test_set[model_idx])
                #rmse_avg[self.model_names[model_idx]]       = utl.mynanmean(utl.RMSE_each(self.ts_test.seq_X, self.seq_X_forecast_results_test[model_idx]))
                accuracy_pred[self.model_names[model_idx]]  = self.accuracy_test_set[model_idx]
                # 
                results_all[self.model_names[model_idx]]   = self.accuracy_test_set[model_idx]
                results_all[self.model_names[model_idx]]['speed (train)']   = self.speed_train_set[model_idx]
                results_all[self.model_names[model_idx]]['speed (test_avg)']   = utl.mynanmean(self.speed_test_set[model_idx])
        #--------------------------------#
        logging.warning(f'speed (train)')
        logging.warning(speed_train)
        utl.plot_compare_matrix(speed_train, fn_output=f'{self.dir_output}results_speed_train', want_print=True) 
        logging.warning(f'speed (test/avg)')
        logging.warning(speed_pred_avg)
        utl.plot_compare_matrix(speed_pred_avg, fn_output=f'{self.dir_output}results_speed_test_avg', want_print=True)
        logging.warning(rmse_avg)
        logging.warning(f'rmse_each_avg (test)')
        utl.plot_compare_matrix(rmse_avg, fn_output=f'{self.dir_output}results_rmse_each_avg_test', want_print=True)
        logging.warning(accuracy_pred)
        logging.warning(f'accuracy (test)')
        utl.plot_compare_matrix(accuracy_pred, fn_output=f'{self.dir_output}results_accuracy_test', want_print=True)
        # fullset
        logging.warning(results_all)
        logging.warning(f'results_all')
        utl.plot_compare_matrix(results_all, fn_output=f'{self.dir_output}results_all', want_print=True)

                
         
    def save_WS(self, tag:str=''):
        outfn = f'{self.dir_output}compatitors_{tag}.obj'
        logging.warning('save --- [%s]'%(outfn))
        utl.save_obj(self, outfn)
        return outfn
    


    
def _plot_true_and_pred_seq_X(seq_X, seq_X_CFP_true, seq_X_CFP_pred, t_s, t_e, tf_s, tf_e, mn, mx):
    # logging.warning(f'{t_s, t_e, tf_s, tf_e}, size: {np.shape(seq_X), np.shape(seq_X_CFP_true), np.shape(seq_X_CFP_pred)}')
    plt.plot(range(t_s, t_e), seq_X, '-', linewidth=5, alpha=0.3)
    utl.resetCol()
    plt.plot(range(t_s, tf_e), seq_X_CFP_true, '-', linewidth=5, alpha=0.1)
    utl.resetCol()
    plt.plot(range(t_s, tf_e), seq_X_CFP_pred, '-')
    utl.plot_lines([t_s, t_e],   mn, mx, 0.5, 'k')    
    utl.plot_lines([tf_s, tf_e], mn, mx, 0.5, 'r')    
    plt.ylim([mn, mx])
    plt.title(f'[t_s:t_e:tf_s:tf_e]={t_s,t_e,tf_s,tf_e}')

        
def _predict_C(model:any, model_type:str, model_name:str, seq_X_C:np.ndarray, params:MSwarm_Parameters):
    len_FP     = params.len_forecast_window_seq_X + params.len_report_window
    #--------------------------------#
    if(model_type == 'darts'):
        data_test = TimeSeries.from_values(seq_X_C)
        ts_seq_X_CFP_pred  =  model.predict(len_FP, data_test) 
        seq_X_CFP_pred = np.append( seq_X_C,  ts_seq_X_CFP_pred.values(), axis=0 )
    elif(model_type == 'neuralforecast'):
        data_test =  utl.ndarray2dfnf(seq_X_C)
        df        =  model.predict(data_test) 
        (_, dim)  =  np.shape(seq_X_C)
        seq_X_CFP_pred = df[model_name].to_numpy().reshape(dim, int(len(df)/dim)).T
        seq_X_CFP_pred = np.append( seq_X_C,  seq_X_CFP_pred[0:len_FP,:], axis=0 )
    else: # if, darts
        logging.warning('darts/neuralforecast')
        utl.myerror()
    #--------------------------------#
    # logging.warning(f'len_forecast_window_seq_X:{params.len_forecast_window_seq_X}, len_report_window: {params.len_report_window}')
    # logging.warning(f'len_FP={len_FP}, size: seq_X_C: {np.shape(seq_X_C)}, seq_X_CFP_pred:{np.shape(seq_X_CFP_pred)}')
    #--------------------------------#
    return seq_X_CFP_pred


    # def load_models(self, dir_models):
    #     logging.warning(f'load models: {dir_models}')
    #     #for model_name in zip(self.model_names):

    #     num_models = len(self.model_set)
    #     for model_idx in range(0, num_models):
    #         fn_model = f'{dir_models}{self.model_names[model_idx]}/model'
    #         logging.warning(f'model: {self.model_names[model_idx]}, {fn_model}')
    #         self.model_set[model_idx] = self.model_set[model_idx].load(fn_model)

