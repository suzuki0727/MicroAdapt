"""
mswarms_core
- train 
- pred 
-------------------------

"""
import logging
import matplotlib.pyplot as plt
import mswarms.core.myutils as utl
import numpy as np
import seaborn as sns
import multiprocessing as mp
from tqdm import tqdm
from typing import Optional
from mswarms.core.mparams import MSwarm_Parameters
from mswarms.core.time_sequence import TimeSequence
from mswarms.core.model_core import Model_CORE
from mswarms.core.segmentation import Segmentation
from scipy.optimize import lsq_linear
from matplotlib.gridspec import GridSpec
# from mswarms.models.model_clf_reg import Model_CLF_REG


# --- main
logger = logging.getLogger(__name__)
MULTIPROCESSING_MONAD_CREATION = True
MULTIPROCESSING_MONAD_UPDATE = True
MULTIPROCESSING_MONAD_UPDATE_scan = False
# --- monad estimation
TH_UPDATE_MAX_monad_R   = 0.1 #0.2 # 0 #0.01 #0.2 # (+/-)20%
id_STATIC = 0 # index of "static monad", default: 0
ELIMINATE_LAST_IDXs     = 10  # (=LIFESPAN : AGE_OF_MONAD) in _mswarms_update_monads
AGE_OF_MONAD    = 10  # (=LIFESPAN : AGE_OF_MONAD) in _mswarms_update_monads



#================================================================#
#
# MSwarms_CORE
#
#================================================================#
class MSwarms_CORE:
    """MSwarms

     Examples: 
     ----------
     ```
     mswarms_core = MSwarms_CORE(fn_ini, dir_output)
     
     ```

    """
    def __init__(self, fn_ini:str, dir_output:str=''):
        #--------------------------------#
        self.params =  MSwarm_Parameters(fn_ini)
        if(dir_output != ''):
            self.dir_output = dir_output; utl.mkdir(self.dir_output)
            self.params.save_params(f'{self.dir_output}params_ini.ini')
        #--------------------------------#
        # data
        self.mscan_train:Optional[self.MScan]  =  None 
        self.mscan_test:Optional[self.MScan]   =  None 
        #--------------------------------#
        # model
        self.monad_set_H:dict   = {} # monad_set_H[i][j] # i-th monad, j-th level
        # segmentation (swarms)
        self.seg = Segmentation() 
        self.queen_id_set:list  = [] # int list
        self.assign_Matrix:Optional[np.ndarray] = None  # assign_Matrix[ num_monads x num_swarms ]
        #--------------------------------#
        # classification
        #self.mclf           = None
        #self.classifier_set = None
        #--------------------------------#
        

    class MScan():
        def __init__(self, params:MSwarm_Parameters, ts_scan:TimeSequence):
            #--------------------------------#
            self.ts_scan = ts_scan 
            (self.len_seq_X, _) = np.shape(ts_scan.seq_X)
            #--------------------------------#
            # outputs/results
            self.fitness_Matrix:np.ndarray       =  np.zeros((self.len_seq_X, params.num_monads))*utl.NAN
            self.fitness_Matrix_err:np.ndarray   =  np.zeros((self.len_seq_X, params.num_monads))*utl.NAN
            self.regime_Matrix:np.ndarray        =  np.zeros((self.len_seq_X, params.num_swarms))*utl.NAN
            self.swarm_Matrix:np.ndarray         =  np.zeros((self.len_seq_X, params.num_swarms))*utl.NAN
            self.seq_X_estimate:np.ndarray       =  np.zeros((self.len_seq_X, params.dim_seq_X))*utl.NAN
            self.seq_X_forecast:np.ndarray       =  np.zeros((self.len_seq_X, params.dim_seq_X))*utl.NAN
            self.seq_y_forecast:np.ndarray       =  np.zeros((self.len_seq_X, 1))*utl.NAN
            #--------------------------------#
            self.list_newborn_monads:list        =  []
            #--------------------------------#
            self.speed_scan:np.ndarray     =  np.zeros((self.len_seq_X))*utl.NAN
            self.speed_update:np.ndarray   =  np.zeros((self.len_seq_X))*utl.NAN
            #--------------------------------#
            (self.mn, self.mx)     =  utl.compute_minmax(ts_scan.seq_X)
            (self.mn_H, self.mx_H) =  utl.compute_minmax_H(ts_scan.seq_X_H)
            #--------------------------------#
            self.msnap_set   =  []  # snapshots
            #--------------------------------#
            self.results_all =  {} # results (accuracy, speed)
            #--------------------------------#


    class MSnapshot():
        def __init__(self, 
            params:MSwarm_Parameters, 
            t_s:int, t_e:int, tf_s:int, tf_e:int,
            seq_X_C:np.ndarray, 
            seq_X_C_H:list, 
            seq_X_CFP_true:Optional[np.ndarray]=None, 
            seq_X_CFP_true_H:list=None,
        ):
            #--------------------------------#
            # (input) given variables
            self.t_s  = t_s
            self.t_e  = t_e
            self.tf_s = tf_s
            self.tf_e = tf_e
            self.seq_X_C          = seq_X_C
            self.seq_X_CFP_true   = seq_X_CFP_true       # true (latent) values 
            self.seq_X_C_H        = seq_X_C_H
            self.seq_X_CFP_true_H = seq_X_CFP_true_H
            #--------------------------------#
            # (output) estimated variables
            self.fitness_C          =  np.zeros((params.num_monads))
            self.fitness_C_err      =  np.zeros((params.num_monads))   #fitness_C_acc
            self.swarm_C            =  np.zeros(params.num_swarms)
            self.speed_C            =  utl.INF #np.zeros((params.num_monads))
            self.seq_X_CFP_pred     =  np.zeros((params.len_monads, params.dim_seq_X)) # None
            self.seq_X_CFP_pred_H   =  []
            self.topk_idx                     =   None
            self.seq_X_CFP_pred_candidates    =   np.zeros((params.num_prediction_topk, params.len_monads, params.dim_seq_X)) #[]
            self.seq_X_CFP_pred_candidates_H  =   [[None for j in range(params.num_levels)] for i in range(params.num_prediction_topk)]  # num_prediction_topk x num_levels
            #--------------------------------#



    #================================================================#
    #
    # main-functions
    #
    #================================================================#



    #--------------------------------#
    # train
    #--------------------------------#
    def train(self, ts_train:TimeSequence, label='', viz=False, savefig=False):
        dir_train = f'{self.dir_output}0_train_{ts_train.name}{label}/'; utl.mkdir(dir_train); self.dir_train = dir_train
        logging.warning(f'# ======================================= #')
        logging.warning(f'#  Train model - ts_train')
        logging.warning(f'# ======================================= #')
        logging.warning('# ======================================= #')
        logging.warning('#  [0]. create seq_X_H (multi-scale)')
        logging.warning('# ======================================= #')
        ts_train.plot_sequence(viz=viz, fn=f'{dir_train}data_train.png')  
        ts_train.generate_multi_scale_seq_X_H(num_levels=self.params.num_levels, len_moving_average_H=self.params.len_moving_average_H,viz=viz, fn=f'{dir_train}data_train_mscale_H.png')
        logging.warning('# ======================================= #')
        logging.warning('#  [1]. create monads')
        logging.warning('# ======================================= #')
        #--------------------------------#
        self.monad_set_H = _create_monads_H(self.params, ts_train)
        if(savefig): self.plot_and_save_monads(dir_train)
        #--------------------------------#
        logging.warning('# ======================================= #')
        logging.warning('#  [2]. create swarms')
        logging.warning('# ======================================= #')
        #--------------------------------#
        self.segmentation(self.mscan_train, viz, savefig)
        if(savefig): self.plot_and_save_queens(dir_train)
        #--------------------------------#
        logging.warning('# ======================================= #')
        logging.warning('#  [3]. scan ts_train')
        logging.warning('# ======================================= #')
        #--------------------------------#
        self.mscan_train = self.mswarms_scan(ts_train, want_model_update=False)
        #--------------------------------#
        logging.warning('# ======================================= #')
        logging.warning('#  [4]. save results')
        logging.warning('# ======================================= #')
        self.plot_and_save_scan_all(self.mscan_train, figdir=dir_train, viz=viz)
        self.params.save_params(f'{dir_train}params_train.ini')
        

    #--------------------------------#
    # predict
    #--------------------------------#
    def predict(self, ts_test:TimeSequence, label='', viz:bool=False, savefig:bool=False) -> None:
        dir_test = f'{self.dir_output}1_test_{ts_test.name}{label}/'; utl.mkdir(dir_test); self.dir_test = dir_test
        logging.warning(f'# ======================================= #')
        logging.warning(f'#  predict/forecast ts_test')
        logging.warning(f'# ======================================= #')
        logging.warning('# ======================================= #')
        logging.warning('#  [0]. create seq_X_H (multi-scale)')
        logging.warning('# ======================================= #')
        ts_test.plot_sequence(viz=viz, fn=f'{dir_test}data_test.png')            
        ts_test.generate_multi_scale_seq_X_H(num_levels=self.params.num_levels, len_moving_average_H=self.params.len_moving_average_H,viz=viz, fn=f'{dir_test}data_train_mscale_H.png')
        logging.warning('# ======================================= #')
        logging.warning('#  [1]. scan ts_test')
        logging.warning('# ======================================= #')
        self.mscan_test = self.mswarms_scan(ts_test, want_model_update=True)
        logging.warning('# ======================================= #')
        logging.warning('#  [2]. update queens/segmentations (optional)')
        logging.warning('# ======================================= #')
        self.segmentation(self.mscan_test, viz, savefig)
        logging.warning('# ======================================= #')
        logging.warning('#  [3]. save results')
        logging.warning('# ======================================= #')
        if(savefig): self.plot_and_save_monads(dir_test)
        self.plot_and_save_scan_all(self.mscan_test, figdir=dir_test, viz=viz)
        self.params.save_params(f'{dir_test}params_pred.ini')


    #--------------------------------#
    # segmentation (optional)
    #--------------------------------#  
    def segmentation(self, mscan:MScan, viz:bool=False, savefig:bool=False):
        logging.warning(f'# ======================================= #')
        logging.warning(f'#  Segmentation')
        logging.warning(f'# ======================================= #')
        # (1) find swarms and their queens
        (self.queen_id_set, self.assign_Matrix) = self.seg.find_swarms(self.monad_set_H, self.params.num_swarms) 
        # (2) compute swarm_Matrix & regime_Matrix (if required)
        if(mscan is None): return # if not scan yet, ignore below
        mscan.swarm_Matrix   =  self.seg.compute_swarm_Matrix(mscan.fitness_Matrix, self.assign_Matrix)
        mscan.regime_Matrix  =  self.seg.compute_regime_Matrix_full(mscan.swarm_Matrix, mscan.regime_Matrix, growth_rate=self.params.growth_rate)
        # (3) save results
        dir_segmentation = f'{self.dir_output}2_seg_{mscan.ts_scan.name}/num_swarms_{self.params.num_swarms}'; utl.mkdir(dir_segmentation)
        if(savefig): self.plot_and_save_queens(dir_segmentation)
        self.plot_and_save_scan_all(mscan, figdir=dir_segmentation, viz=viz)





    #================================================================#
    #
    # sub-functions
    #
    #================================================================#

    #--------------------------------#
    # mswarms_scan, delete, later
    #--------------------------------#
    def mswarms_scan(self, ts_scan, want_model_update=True): 
        mscan = _mswarms_scan(self, ts_scan, want_model_update) 
        return mscan


    #--------------------------------#
    # viz
    #--------------------------------#
    def plot_and_save_monads(self, figdir) -> None:
        figdir=f'{figdir}/_monads/'; utl.mkdir(figdir)
        logging.warning(f'save monads (num_monads:{self.params.num_monads})')
        for i in tqdm(range(0, self.params.num_monads)):
            for j in range(0, self.params.num_levels):
                self.monad_set_H[i][j].plot_seq_X_train_pred(figfn=f'{figdir}/monad_{i:04d}_{j:02d}', viz=False)

    def plot_and_save_queens(self, figdir:str):
        figdir=f'{figdir}/_queens/'; utl.mkdir(figdir)
        for i, queen_i in enumerate(self.queen_id_set):
            for j in range(self.params.num_levels):
                self.monad_set_H[queen_i][j].plot_seq_X_train_pred(figfn=f'{figdir}/queen_{i:02d}_{queen_i:04d}_{j:02d}', viz=False)

    def plot_and_save_scan_all(self, mscan:MScan, figdir, viz=False):
        _plot_and_save_scan_viz(self.params, mscan, figdir, viz)
        _plot_and_save_scan_all(mscan, figdir, viz)

    def plot_and_save_scan_animation(self, mscan:MScan, figdir, want_remove_folder=True):
        dir_ss = f'{figdir}/_animation/'
        utl.mkdir(dir_ss)
        for t_idx in tqdm(range(0, len(mscan.msnap_set))):
            msnap = mscan.msnap_set[t_idx]
            _plot_and_save_msnapshot_t_idx(self, mscan, msnap, t_idx, dir_ss)
        utl.make_mp4_from_png(dir_ss, f'{figdir}animation.mp4', remove_folder=want_remove_folder)




#================================================================#
#
# CREATE MONAD
#
#================================================================#
def _create_monads_H(params:MSwarm_Parameters, ts_train:TimeSequence):
    if(MULTIPROCESSING_MONAD_CREATION): queue = {} 
    monad_set_H:dict = {}
    #--------------------------------#
    logging.warning(f'create monads using randomly selected subsequences (num_monads={params.num_monads}, len_monads={params.len_monads}), len_time_points={params.len_time_points}, num_levels={params.num_levels}') 
    #--------------------------------#
    wsize        = int( (ts_train.len_seq_X - params.len_monads)  / params.num_monads )
    monad_te_set = range(params.len_monads, ts_train.len_seq_X, wsize) 
    #--------------------------------#
    for i in range(0, params.num_monads):
        monad_set_H[i] = {}
    #--------------------------------#
    for i in tqdm(range(0, params.num_monads)):
        #--------------------------------#
        if(params.use_static_model is True and i == id_STATIC): 
            model_monads = params.model_monads_static; th_update_max_R = np.inf
        else:
            model_monads = params.model_monads;  th_update_max_R = TH_UPDATE_MAX_monad_R
        #--------------------------------#                     
        t_e = monad_te_set[i]
        t_s = t_e - params.len_monads
        for j in range(0, params.num_levels):
            len_time_points = (params.num_levels-j) * params.len_time_points
            trange_H_ij      = range(t_s, t_e)
            seq_X_train_H_ij = ts_train.seq_X_H[j][t_s:t_e]
            monad_set_H[i][j] =  Model_CORE(trange_H_ij, seq_X_train_H_ij, 
                                            model_monads, name=ts_train.name,
                                            len_time_points=len_time_points, 
                                            th_update_max_R=th_update_max_R )
        if(MULTIPROCESSING_MONAD_CREATION): 
            queue[i]   = mp.Queue()
            process    = mp.Process(target=_create_monads_multi_processing_H, args=(queue[i], monad_set_H[i], params.num_levels, params.use_lsfit))
            process.start()
        else:
            for j in range(0, params.num_levels):
                monad_set_H[i][j].estimate(lqfit=params.use_lsfit)
    #--------------------------------#
    if(MULTIPROCESSING_MONAD_CREATION): 
        logging.warning("--- Multiprocessing --- gathering fitting results")
        for i in tqdm(range(0, params.num_monads)):  monad_set_H[i] = queue[i].get()
    #--------------------------------#
    return monad_set_H
def _create_monads_multi_processing_H(queue, monad_set_H_i, num_levels, use_lsfit):
    for j in range(0, num_levels):  
        monad_set_H_i[j].estimate(lqfit=use_lsfit)
    queue.put(monad_set_H_i)




#================================================================#
#
# mswarms (SCAN) 
#
#================================================================#
def _mswarms_scan(msws:MSwarms_CORE, ts_scan:TimeSequence,want_model_update=True): 
    #--------------------------------#
    mscan = msws.MScan(msws.params, ts_scan)
    #--------------------------------#
    #  fitting & forecasting for each time point (with report window)
    #--------------------------------#
    for t_e in tqdm( range(msws.params.len_monads, ts_scan.len_seq_X) ):
        if(t_e % msws.params.len_report_window != 0): continue #  per report window
        #--------------------------------#
        # 1. scan current window C
        #--------------------------------#
        mscan = _mswarms_scan_t(msws, mscan, t_e)
        #--------------------------------#
        # 2. Insert newborn monad 
        #--------------------------------#
        if(want_model_update and t_e % msws.params.len_update_window < msws.params.len_report_window): 
            (msws, mscan) = _mswarms_update_monads(msws, mscan, t_e)
    # return scanned/estimated results
    return (mscan)


    



def _mswarms_scan_t(msws:MSwarms_CORE, mscan:MSwarms_CORE.MScan, t_e:int):
    monad_set_H_t = utl.dcopy(msws.monad_set_H)

    # seq_X
    # |--------------------------------------------|
    # |                 X_CFP                      |
    # |--------------------------------------------|
    # |          X_C          |   X_F         |X_P |
    # |--------------------------------------------|
    # |------------------|----|---------------|----|
    # t_s                tp_s t_e             tf_s tf_e

    #--------------------------------#
    # 0. Settings 
    #--------------------------------#
    # window, time points
    t_s    =   t_e   - msws.params.len_current_window
    tp_s   =   t_e   - msws.params.len_report_window
    tf_s   =   t_e   + msws.params.len_forecast_window_seq_X
    tf_e   =   tf_s  + msws.params.len_report_window
    #--------------------------------#
    if(tf_e <= msws.params.len_monads): return mscan
    if(tf_e >= mscan.len_seq_X): return mscan
    #--------------------------------#
    # Create subsequences (current window: seq_X_C, full window: seq_X_CFP)
    trange_C          =  range(t_s, t_e)
    seq_X_C           =  mscan.ts_scan.seq_X[t_s:t_e]
    seq_X_CFP_true    =  mscan.ts_scan.seq_X[t_s:tf_e]
    seq_X_C_H = []; seq_X_CFP_true_H = []
    for j in range(0, msws.params.num_levels):
        seq_X_C_H.append(mscan.ts_scan.seq_X_H[j][t_s:t_e])
        seq_X_CFP_true_H.append(mscan.ts_scan.seq_X_H[j][t_s:tf_e])
    #--------------------------------#
    # MSnapshot
    msnap = msws.MSnapshot( msws.params,  t_s, t_e, tf_s, tf_e,  seq_X_C, seq_X_C_H, seq_X_CFP_true, seq_X_CFP_true_H) 
    #--------------------------------#
    time_st         =  utl.time_st()
    #--------------------------------#
    #--------------------------------#
    # (1). Compute errors (rmse) for all monads (using LS-fit for static model / no-updates for others) 
    #--------------------------------#
    # always update static monad (optional)
    if(msws.params.use_static_model is True):
        for j in range(0, msws.params.num_levels):
            monad_set_H_t[id_STATIC][j].update(trange_C, msnap.seq_X_C, method='LS', WFIT= msws.params.type_fit) 
    #--------------------------------#
    # compute errors for each monad at each level
    for i in range(0, msws.params.num_monads):  # for each model in monad_set 
        msnap.fitness_C_err[i] = 0
        for j in range(0, msws.params.num_levels):
            seq_X_C_index           =  _create_model_index(msnap.seq_X_C_H[j], msws.params.len_report_window)
            seq_X_pred_index        =  _create_model_index(monad_set_H_t[i][j].seq_X_pred[0:msws.params.len_current_window], msws.params.len_report_window)
            acc_rmse_j              =  utl.accuracy(seq_X_C_index, seq_X_pred_index, 'RMSE')
            msnap.fitness_C_err[i] +=  acc_rmse_j
    #--------------------------------#
    # (2) update top-k monads
    #--------------------------------#
    # choose top-k monads
    topk_idx   =  np.argsort(msnap.fitness_C_err)[0:msws.params.num_prediction_topk]
    #--------------------------------#
    #--------------------------------#
    # (BEGIN) update params (using LS-fit/init-updates) for top-k monads at each level
    #--------------------------------#
    if(MULTIPROCESSING_MONAD_UPDATE_scan): 
        queue = {} 
        for i in range(0, msws.params.num_prediction_topk):
            for j in range(0, msws.params.num_levels):
                queue[i,j]   = mp.Queue()
                process      = mp.Process(target=_update_monads_multi_processing_H_scan, args=(queue[i,j], monad_set_H_t[topk_idx[i]][j], trange_C, msnap.seq_X_C_H[j], msws.params.type_fit))
                process.start()
        for i in range(0, msws.params.num_prediction_topk):
            for j in range(0, msws.params.num_levels):  
                monad_set_H_t[topk_idx[i]][j] = queue[i,j].get()
    else:
        for i in range(0, msws.params.num_prediction_topk):
            for j in range(0, msws.params.num_levels):
                monad_set_H_t[topk_idx[i]][j].update(trange_C, msnap.seq_X_C_H[j], method='LS', WFIT=msws.params.type_fit)
    #--------------------------------#
    # (END) update params (using LS-fit/init-updates) for top-k monads at each level
    #--------------------------------#
    # generate top-k candidates (seq_X_CFP predictions)
    for i in range(0, msws.params.num_prediction_topk):
        for j in range(0, msws.params.num_levels):
            msnap.seq_X_CFP_pred_candidates_H[i][j]  = monad_set_H_t[topk_idx[i]][j].generate_seq_X_pred(len_seq_X_pred=msws.params.len_monads)
            msnap.seq_X_CFP_pred_candidates[i]      += msnap.seq_X_CFP_pred_candidates_H[i][j] 
    # compute fitness of top-k candidates
    fitness_topk_candid = _compute_Fitness_of_topk_candid(msws.params, msnap.seq_X_C, msnap.seq_X_CFP_pred_candidates)
    # update fitness_C vector
    msnap.fitness_C[topk_idx] = fitness_topk_candid
    #--------------------------------#
    # (3) compute seq_X_CFP_pred, using top-k monad candidates and their fitness_candid
    #--------------------------------#
    #msnap.seq_X_CFP_pred = np.zeros((np.shape(msnap.seq_X_CFP_pred_candidates[i]))) ##np.zeros((len(), params.dim_seq_X))
    for i in range(0, msws.params.num_prediction_topk):
        msnap.seq_X_CFP_pred += fitness_topk_candid[i] * msnap.seq_X_CFP_pred_candidates[i]
    #--------------------------------#
    # (4) compute swarm_C 
    #--------------------------------#
    swarm_C = msws.seg.compute_swarm_Matrix(msnap.fitness_C, msws.assign_Matrix)
    #--------------------------------#
    msnap.topk_idx = topk_idx
    msnap.swarm_C  = swarm_C
    #--------------------------------#
    #--------------------------------#
    msnap.speed_C   =  utl.time_ed(time_st)
    #--------------------------------#
    # (5) update results C (fitness_matrix, seq_X)
    #--------------------------------#
    mscan.fitness_Matrix_err[ tp_s: t_e ]    =   msnap.fitness_C_err  
    mscan.fitness_Matrix[ tp_s: t_e ]        =   msnap.fitness_C  
    mscan.swarm_Matrix[   tp_s: t_e ]        =   msnap.swarm_C  
    #--------------------------------#
    mscan.speed_scan[ tp_s: t_e ]            =    msnap.speed_C
    #--------------------------------#
    mscan.seq_X_estimate[ tp_s: t_e ]        =    msnap.seq_X_CFP_pred[msws.params.len_current_window-msws.params.len_report_window:msws.params.len_current_window,:]     # i.e., seq_X_cP_pred 
    mscan.seq_X_forecast[tf_s: tf_e ]        =    msnap.seq_X_CFP_pred[-msws.params.len_report_window:]   # i.e., seq_X_fP_pred 
    #--------------------------------#
    # (6) compute regime_matrix
    #--------------------------------#
    if(tp_s-1 == 0):    regime_Matrix_ini = mscan.regime_Matrix[0,:] 
    else:               regime_Matrix_ini = mscan.regime_Matrix[tp_s-1,:]
    #--------------------------------#
    mscan.regime_Matrix[tp_s:  t_e] = msws.seg.compute_regime_Matrix_incremental(regime_Matrix_ini, mscan.swarm_Matrix[tp_s:t_e], mscan.regime_Matrix[tp_s:t_e], msws.params.growth_rate)
    #--------------------------------#
    #--------------------------------#
    # (7) return results
    #--------------------------------#
    mscan.msnap_set.append(msnap)
    return mscan


def _create_model_index(seq_X:np.ndarray, len_report_window:int):
    # Paper-style model index I: sample a full-resolution sequence F every report window.
    return seq_X[0::len_report_window]


def _update_monads_multi_processing_H_scan(queue, monad_set_H_i_j, trange_C, seq_X_C_H_j, type_fit):
    monad_set_H_i_j.update(trange_C, seq_X_C_H_j, method='LS', WFIT=type_fit)
    queue.put(monad_set_H_i_j)








def _compute_Fitness_of_topk_candid(params, seq_X_C, seq_X_CFP_pred_candidates):
    #--------------------------------#
    # (1). create flatten vector (seq_X_C, seq_X_C_candid)
    #--------------------------------#
    seq_X_C_flt   = seq_X_C.flatten('C') #('F') 
    seq_X_C_flt = seq_X_C_flt * utl.func_Weight(len(seq_X_C_flt), params.type_fit) # weighted fitting
    seq_X_C_candid_flt = []
    (len_seq_X_C, dim_seq_X_C) = np.shape(seq_X_C)
    for i in range(0, params.num_prediction_topk):
        seq_X_C_candid_flt_i = seq_X_CFP_pred_candidates[i][0:len_seq_X_C].flatten('C') #) #F'))
        seq_X_C_candid_flt_i = seq_X_C_candid_flt_i*utl.func_Weight(len(seq_X_C_candid_flt_i), params.type_fit) # weighted fitting
        seq_X_C_candid_flt.append(seq_X_C_candid_flt_i)
    seq_X_C_candid_flt = np.array(seq_X_C_candid_flt).T
    # logging.warning(f'{np.shape(seq_X_C_candid_flt), np.shape(seq_X_C_flt)}')
    #--------------------------------#
    # (2). estimate Fitness
    #      seq_X_C_flt = Fitness_candid * seq_X_C_candid_flt
    #      x = lsq_linear(A,b).x (here, ||A x - b||^2, 0<=x<=1)
    #--------------------------------#
    Fitness_candid:np.ndarray = lsq_linear(seq_X_C_candid_flt, seq_X_C_flt, bounds=(0, 1)).x  
    return Fitness_candid








def _mswarms_update_monads(msws:MSwarms_CORE, mscan:MSwarms_CORE.MScan, t_e):
    if(MULTIPROCESSING_MONAD_UPDATE): queue = {} 
    # check start/end position
    t_monad_st = t_e - msws.params.len_monads
    t_monad_ed = t_e
    if(t_monad_st < 0): return (msws, mscan)
    #--------------------------------#
    time_st         =  utl.time_st()
    #--------------------------------#
    #--------------------------------#
    # (a) find idx_newborn_monad (=least used monad) in fitness_Matrix
    #--------------------------------#
    # fitness_Matrix (train)
    counts_each_F        =   np.nansum(msws.mscan_train.fitness_Matrix, axis=0)
    # fitness_Matrix (test/current)
    counts_each_F       +=   np.nansum(mscan.fitness_Matrix, axis=0)
    # exclude important monads
    counts_each_F[mscan.list_newborn_monads[-ELIMINATE_LAST_IDXs:]] = utl.INF # exclude newborn monads
    counts_each_F[msws.queen_id_set] = utl.INF # exclude current queens
    if(msws.params.use_static_model): counts_each_F[id_STATIC] = utl.INF # exclude STATIC monad
    # choose non-active monad (least appeared monad)
    idx_newborn_monad   =   np.argmin(counts_each_F) 
    #--------------------------------#
    # (b) create newborn monad using seq_X[t_monad_st:t_monad_ed] 
    #--------------------------------#
    if(MULTIPROCESSING_MONAD_UPDATE):
        #--------------------------------#
        for j in range(0, msws.params.num_levels):
            len_time_points = (msws.params.num_levels-j) * msws.params.len_time_points
            seq_X_C_monad_j = mscan.ts_scan.seq_X_H[j][t_monad_st:t_monad_ed]
            msws.monad_set_H[idx_newborn_monad][j] =  Model_CORE(range(t_monad_st, t_monad_ed), seq_X_C_monad_j, msws.params.model_monads, mscan.ts_scan.name, 
                                                                len_time_points=len_time_points, th_update_max_R=TH_UPDATE_MAX_monad_R)
            #--------------------------------#
            queue[j]   = mp.Queue()
            process    = mp.Process(target=_update_monads_multi_processing_H, args=(queue[j], msws.monad_set_H[idx_newborn_monad][j], msws.params.use_lsfit))
            process.start()
            #--------------------------------#
        # logging.warning("--- Multiprocessing --- gathering fitting results")
        for j in range(0, msws.params.num_levels):  msws.monad_set_H[idx_newborn_monad][j] = queue[j].get()
        #--------------------------------#
    else:
        for j in range(0, msws.params.num_levels):
            len_time_points = (msws.params.num_levels-j) * msws.params.len_time_points
            seq_X_C_monad_j = mscan.ts_scan.seq_X_H[j][t_monad_st:t_monad_ed]
            msws.monad_set_H[idx_newborn_monad][j] =  Model_CORE(range(t_monad_st, t_monad_ed), seq_X_C_monad_j, msws.params.model_monads, mscan.ts_scan.name, 
                                                                len_time_points=len_time_points, th_update_max_R=TH_UPDATE_MAX_monad_R)
            msws.monad_set_H[idx_newborn_monad][j].estimate(lqfit=msws.params.use_lsfit)
    #--------------------------------#
        
        
    # (c) reset fitness_Matrix for newborn_monad 
    #--------------------------------#
    mscan.fitness_Matrix[:,idx_newborn_monad] = 0.0 # reset fitness_Matrix for newborn monad
    #--------------------------------#
    # (d) reset assign_Matrix for newborn_monad
    #--------------------------------#
    msws.assign_Matrix[idx_newborn_monad,:] = 0
    (idx_newborn_queen, rmse_newborn_queen) = _find_queen_of_newborn(msws.monad_set_H, msws.queen_id_set, idx_newborn_monad, msws.params.num_levels)
    msws.assign_Matrix[idx_newborn_monad,idx_newborn_queen] = 1.0
    #--------------------------------#
    # (e) update newborn monad list
    #--------------------------------#
    mscan.list_newborn_monads.append(idx_newborn_monad)
    #logging.warning(f'newborn vs. queen: ')
    #--------------------------------#
    speed_update   =  utl.time_ed(time_st)
    mscan.speed_update[t_e] = speed_update
    #--------------------------------#
    # (f) return updated monads and their matrices
    return (msws, mscan)


def _update_monads_multi_processing_H(queue, monad_set_H_j, use_lsfit):
    monad_set_H_j.estimate(lqfit=use_lsfit)
    queue.put(monad_set_H_j)







def _find_queen_of_newborn(monad_set_H:dict, queen_id_set:list, idx_newborn_monad:int, num_levels:int): 
    # find queen (idx_newborn_queen) for the newborn monad (idx_newborn_monad)
    rmse_set = []
    for queen_id in queen_id_set:
        err_rmse = 0
        for j in range(0, num_levels):
            monad_queen    =  utl.dcopy(monad_set_H[queen_id][j])
            monad_newborn  =  utl.dcopy(monad_set_H[idx_newborn_monad][j])
            monad_queen.update(monad_newborn.trange_seq_X, monad_newborn.seq_X_train, method='LS')
            #print(f'idx: {queen_id}, rmse:{monad_queen.rmse}')
            err_rmse += monad_queen.rmse
        rmse_set.append(err_rmse)
    idx_newborn_queen = np.argmin(rmse_set)
    rmse_nerborn_queen   = rmse_set[idx_newborn_queen]
    #logging.warning(f'new queen is: {idx_newborn_queen}, (ID:{queen_id_set[idx_newborn_queen]}, rmse: {rmse_nerborn_queen})')
    return (idx_newborn_queen, rmse_nerborn_queen)





#================================================================#
#
# viz (plot results) 
#
#================================================================#



def _plot_true_and_pred_seq_X(seq_X_C, seq_X_CFP_true, seq_X_CFP_pred, t_s, t_e, tf_s, tf_e, mn, mx):
    trange_C   = range(t_s, t_e)
    trange_CFP = range(t_s, tf_e)
    plt.plot(trange_C,   seq_X_C, '-', linewidth=5, alpha=0.3)
    utl.resetCol()
    plt.plot(trange_CFP, seq_X_CFP_true, '-', linewidth=5, alpha=0.1)
    utl.resetCol()
    plt.plot(trange_CFP, seq_X_CFP_pred, '-')
    utl.plot_lines([t_s, t_e],   mn, mx, 0.5, 'k')    
    utl.plot_lines([tf_s, tf_e], mn, mx, 0.5, 'r')    
    plt.ylim([mn, mx])
    #plt.title(f'[t_s:t_e:tf_s:tf_e]={t_s,t_e,tf_s,tf_e}')



def _plot_and_save_msnapshot_t_idx(msws:MSwarms_CORE, mscan:MSwarms_CORE.MScan, msnap:MSwarms_CORE.MSnapshot, t_idx:int, figdir:str):
    utl.mkdir(figdir)
    # (mscan.mn, mscan.mx) = utl.compute_minmax(mscan.ts_scan.seq_X)

    MAXCOL = 4; MAXRAW = 3
    #--------------------------------#
    trange_C   = range(msnap.t_s, msnap.t_e)
    trange_CFP = range(msnap.t_s, msnap.tf_e)
    #--------------------------------#
    regime_C   = mscan.regime_Matrix[msnap.t_e]
    #--------------------------------#
    num_viz_topk    = min(MAXCOL, msws.params.num_prediction_topk)
    num_viz_level   = min(MAXRAW, msws.params.num_levels)
    #--------------------------------#
    fig   =   plt.figure(figsize=(8,8))
    gs    =   GridSpec(2+num_viz_topk+1, 1+num_viz_level+1, wspace=0.8, hspace=.8) 
    # gs    =   GridSpec(2+num_viz_topk, 1+num_viz_level, wspace=0.8, hspace=.8) 
    sbplt_X       = gs.new_subplotspec((0, 0),  colspan=2, rowspan=2)
    sbplt_P       = gs.new_subplotspec((0, 2),  colspan=1, rowspan=2)  
    sbplt_set_k   = [] 
    sbplt_set_k_H = [] 
    for i in range(0, num_viz_topk):
        sbplt_set_k.append(gs.new_subplotspec((2+i, 0),  colspan=1, rowspan=1))
        sbplt_set_k_H.append([])
        for j in range(0, num_viz_level): sbplt_set_k_H[i].append(gs.new_subplotspec((2+i, 1+j),  colspan=1, rowspan=1))
    #--------------------------------#
    # viz (result - snapshot at time point t_e)
    #--------------------------------#
    plt.subplot(sbplt_X)
    plt.plot(trange_CFP, msnap.seq_X_CFP_true, '-', linewidth=5, alpha=0.2)
    utl.resetCol()
    plt.plot(trange_C, msnap.seq_X_C, '-', linewidth=5, alpha=0.3)
    utl.resetCol()
    plt.plot(trange_CFP, msnap.seq_X_CFP_pred)
    utl.plot_lines([msnap.t_s, msnap.t_e],   mscan.mn, mscan.mx, 0.5, 'k')    
    utl.plot_lines([msnap.tf_s, msnap.tf_e], mscan.mn, mscan.mx, 0.5, 'r')    
    plt.xlim([msnap.t_s, msnap.tf_e])
    plt.ylim([mscan.mn, mscan.mx])
    seq_X_P_true = msnap.seq_X_CFP_true[-msws.params.len_report_window:]
    seq_X_P_pred = msnap.seq_X_CFP_pred[-msws.params.len_report_window:]
    accuracy_mse = utl.accuracy_metrics(seq_X_P_true, seq_X_P_pred)['MSE']
    accuracy_mae = utl.accuracy_metrics(seq_X_P_true, seq_X_P_pred)['MAE']
    accuracy_r2  = utl.accuracy_metrics(seq_X_P_true, seq_X_P_pred)['R2']
    plt.title(f't_e:{msnap.t_e}, acc(mse/mae/r2) = {accuracy_mse:.4f}/{accuracy_mae:.4f}/{accuracy_r2:.4f}/')
    #--------------------------------#
    # viz (regime C)
    #--------------------------------#
    plt.subplot(sbplt_P)
    utl.plot_bar(regime_C)
    plt.title(f'Regime_C: P(t_e)')
    plt.ylim([0, 1.1])
    #--------------------------------#
    # viz (top-k fitting results at each level)
    #--------------------------------#
    # --- top-k fitting results (snapshot) --- #
    for i in range(0, num_viz_topk): 
        # aggregated candidates
        plt.subplot(sbplt_set_k[i])
        _plot_true_and_pred_seq_X(msnap.seq_X_C, msnap.seq_X_CFP_true, msnap.seq_X_CFP_pred_candidates[i], msnap.t_s, msnap.t_e, msnap.tf_s, msnap.tf_e, mscan.mn, mscan.mx)
        plt.title(f'mid: {msnap.topk_idx[i]}, rmse: {msnap.fitness_C_err[msnap.topk_idx[i]]:.2f}, F: {msnap.fitness_C[msnap.topk_idx[i]]:.2f}')
        # candidates at each level
        for j in range(0, num_viz_level):
            plt.subplot(sbplt_set_k_H[i][j])
            _plot_true_and_pred_seq_X(msnap.seq_X_C_H[j], msnap.seq_X_CFP_true_H[j], msnap.seq_X_CFP_pred_candidates_H[i][j], msnap.t_s, msnap.t_e, msnap.tf_s, msnap.tf_e, mscan.mn_H[j], mscan.mx_H[j])
    #--------------------------------#
    # savefig 
    #--------------------------------#
    plt.savefig(f'{figdir}/ss_{t_idx:05d}.png')
    plt.close()  
    #--------------------------------#



def _plot_and_save_scan_viz(params:MSwarm_Parameters, mscan:MSwarms_CORE.MScan, figdir:str, viz:bool=False):
    #--------------------------------#
    utl.mkdir(figdir)
    fig = plt.figure(figsize=(5,3))
    #--------------------------------#
    seq_X     = mscan.ts_scan.seq_X
    len_seq_X = mscan.len_seq_X
    #--------------------------------#
    seq_X_estimate = mscan.seq_X_estimate
    seq_X_forecast = mscan.seq_X_forecast
    #--------------------------------#
    # --- original sequence X and its segmentation --- #
    plt.subplot(2,1,1)
    plt.plot(seq_X)
    plt.xlim([0, len_seq_X])
    plt.ylim([mscan.mn, mscan.mx])
    plt.title('Original data stream X(t) and estimated regimes R(t)')
    regime_IDs = np.argmax(mscan.regime_Matrix, axis=1)
    utl.plot_segmentations(regime_IDs)
    plt.ylim([mscan.mn, mscan.mx])
    plt.xlim([0, len_seq_X])
    plt.ylabel('Value')
    # --- forecasted sequence (full) --- #
    plt.subplot(2,1,2)
    plt.plot(seq_X_forecast)
    plt.ylim([mscan.mn, mscan.mx])
    plt.xlim([0, len_seq_X])    
    plt.title('Forecasted values: Xf(t+l) ')
    plt.xlabel('Time')
    plt.ylabel('Value')

    # --- save fig 
    plt.tight_layout()
    plt.savefig(f'{figdir}/results_viz.png', bbox_inches='tight')
    plt.savefig(f'{figdir}/results_viz.pdf', bbox_inches='tight')
    if(viz is False): plt.close()  
    # --- save seq



def _plot_and_save_scan_all(mscan:MSwarms_CORE.MScan, figdir:str, viz:bool=False):
    #--------------------------------#
    utl.mkdir(figdir)
    fig = plt.figure(figsize=(6,12))
    #--------------------------------#
    seq_X     = mscan.ts_scan.seq_X
    len_seq_X = mscan.len_seq_X
    #--------------------------------#
    swarm_Matrix    =  mscan.swarm_Matrix
    regime_Matrix   =  mscan.regime_Matrix
    fitness_Matrix_rmse  =  mscan.fitness_Matrix_err
    fitness_Matrix  =  mscan.fitness_Matrix
    seq_X_estimate  =  mscan.seq_X_estimate
    seq_X_forecast  =  mscan.seq_X_forecast
    #--------------------------------#
    # --- original sequence X (full) --- #
    plt.subplot(10,1,1)
    plt.plot(seq_X)
    plt.xlim([0, len_seq_X])
    plt.ylim([mscan.mn, mscan.mx])
    plt.title('Original data: X')
    # --- estimated sequence (full) --- #
    plt.subplot(10,1,2)
    plt.plot(seq_X_estimate)
    plt.ylim([mscan.mn, mscan.mx])
    plt.xlim([0, len_seq_X])
    plt.title('Estimated values: Xe')
    # --- forecasted sequence (full) --- #
    plt.subplot(10,1,3)
    plt.plot(seq_X_forecast)
    plt.ylim([mscan.mn, mscan.mx])
    plt.xlim([0, len_seq_X])    
    plt.title('Forecasted values: Xf')
    # --- fitness (rmse) full --- #
    plt.subplot(10,1,4)
    sns.heatmap(fitness_Matrix_rmse.T, cmap="YlGnBu", cbar=False)
    plt.xlim([0, len_seq_X])
    plt.title('Fitness (RMSE)')
    # --- fitness full --- #
    plt.subplot(10,1,5)
    sns.heatmap(fitness_Matrix.T, cmap="YlGnBu", cbar=False)
    plt.xlim([0, len_seq_X])
    plt.title('Fitness Matrix: F')
    # --- assined (weighted) swarm (full) --- #
    plt.subplot(10,1,6)
    sns.heatmap(swarm_Matrix.T, cmap="YlGnBu", cbar=False)
    plt.xlim([0, len_seq_X])
    plt.title('Swarm Matrix: Z')
    plt.subplot(10,1,7)
    plt.plot(regime_Matrix)
    #sns.heatmap(regime_Matrix.T, cmap="YlGnBu", cbar=False)
    plt.xlim([0, len_seq_X])
    plt.title('Regime Matrix: P')
    plt.subplot(10,1,8)
    regime_IDs = np.argmax(regime_Matrix, axis=1)
    #plt.plot(np.argmax(regime_Matrix, axis=1))
    # regime_Matrix_01 = utl.dcopy(regime_Matrix)
    # regime_Matrix_01[regime_Matrix_01>=0.4]=1.0
    # regime_Matrix_01[regime_Matrix_01<0.4]=0.0
    # sns.heatmap(regime_Matrix_01.T, cmap="YlGnBu", cbar=False)
    #sns.heatmap(regime_Matrix.T, cmap="YlGnBu", cbar=False)
    #plt.imshow(np.expand_dims(regime_IDs, axis=0), aspect='auto', cmap='Pastel1') #, extent=[-1,1,0,len_seq_X]) #, cmap="Blues") 
    plt.plot(seq_X_estimate)
    utl.plot_segmentations(regime_IDs)
    #plt.ylim([mn, mx])
    plt.xlim([0, len_seq_X])
    plt.title(f'Regime ID: argmax P')

    # --- fitting error (full) --- #
    plt.subplot(10,1,9)
    #plt.plot(np.min(rmse_full, axis=1))
    plt.plot(utl.RMSE_each(seq_X, seq_X_estimate), label='estimate')
    plt.plot(utl.RMSE_each(seq_X, seq_X_forecast), label='forecast')
    #plt.legend(loc='upper left')
    plt.xlim([0, len_seq_X])
    #plt.title('Prediction/Forecasting errors')
    #plt.title(f'Prediction/Forecasting errors: {utl.nanmean(utl.RMSE_each(seq_X, seq_X_forecast))}')
    accuracy_rmse = utl.accuracy_metrics(seq_X, seq_X_forecast)['RMSE']
    accuracy_mse  = utl.accuracy_metrics(seq_X, seq_X_forecast)['MSE']
    accuracy_mae  = utl.accuracy_metrics(seq_X, seq_X_forecast)['MAE']
    accuracy_r2   = utl.accuracy_metrics(seq_X, seq_X_forecast)['R2']
    plt.title(f'Forecasting errors: mse:{accuracy_mse:.4f},  mae:{accuracy_mae:.4f}, R2:{accuracy_r2:.4f},  rmse:{accuracy_rmse:.4f}')
    # --- fitting speed (full) --- #
    plt.subplot(10,1,10)
    #plt.semilogy(mscan.speed_update , 'x', label = 'monad_update')
    plt.plot(mscan.speed_scan ,   '+-', label='scan')
    plt.xlim([0, len_seq_X])
    plt.title(f'Speed (scan/update) scan_avg:{np.nanmean(mscan.speed_scan):.4f}, update_avg:{np.nanmean(mscan.speed_update):.4f}')
    #--------------------------------#
    # --- save fig 
    plt.tight_layout()
    plt.savefig(f'{figdir}/results_all.png')
    if(viz is False): plt.close()  
    # --- save seq
    #--------------------------------#
    np.savetxt(f'{figdir}/seq_X_true',     seq_X,          delimiter=",")
    np.savetxt(f'{figdir}/seq_X_forecast', seq_X_forecast, delimiter=",")
    np.savetxt(f'{figdir}/seq_X_estimate', seq_X_estimate, delimiter=",")
    np.savetxt(f'{figdir}/speed_scan',   mscan.speed_scan, delimiter=",")
    np.savetxt(f'{figdir}/speed_update', mscan.speed_update, delimiter=",")
    #--------------------------------#
    # --- save results


    mscan.results_all = {}
    mscan.results_all[f'proposed'] = utl.accuracy_metrics(seq_X, seq_X_forecast)
    mscan.results_all[f'proposed']['speed (scan)'] = np.nanmean(mscan.speed_scan)
    mscan.results_all[f'proposed']['speed (update)'] = np.nanmean(mscan.speed_update)
    utl.plot_compare_matrix(mscan.results_all, fn_output=f'{figdir}/results_all', want_print=viz) 







# #================================================================#
# #
# # create seq_y (optional)
# #
# #================================================================#
# def _create_seq_y_from_W(mstream, swarm_id_list=[], figdir='', viz=False, update=False):
#     if(mstream.ts_stream.y_exists and update is not True): 
#         logging.warning(f'y_exists and update is not True....')
#         return mstream
#     #--------------------------------#
#     seq_y_w = utl.dcopy(mstream.weight_full)
#     #--------------------------------#
#     seq_y_gen   = np.argmax(seq_y_w, axis=1)
#     seq_y_gen_i = np.zeros(np.shape(seq_y_gen))
#     for swarm_id in swarm_id_list:
#         seq_y_gen_i[seq_y_gen==swarm_id] = 1
#     if(len(swarm_id_list)==0): seq_y_gen_i = seq_y_gen
#     #--------------------------------#
#     plt.figure(figsize=(8,2))
#     plt.subplot(411)
#     plt.plot(mstream.ts_stream.seq_X)
#     plt.subplot(412)
#     plt.plot(seq_y_w)
#     plt.subplot(413)
#     plt.plot(seq_y_gen)
#     plt.subplot(414)
#     plt.plot(seq_y_gen_i)
#     logging.warning(f'save: {figdir}/seq_y_from_W.png')
#     plt.savefig(f'{figdir}/seq_y_from_W.png')
#     if(viz is False): plt.close()
#     #--------------------------------#
#     # --- update seq_y
#     mstream.ts_stream.y_exists = True
#     mstream.ts_stream.seq_y = seq_y_gen_i
#     mstream.ts_stream.seq_y_ticks = np.array(range(0,len(seq_y_gen_i)))
#     mstream.ts_stream.col_dims_y  =  ['frag_by_W'] #'generated_by_W'   # labels 
#     mstream.ts_stream.plot_sequence(plot_y=True, fn=f'{figdir}seq_X_y.png')
#     # Save_seq_y_to_CSV(mstream.ts_stream)
#     mstream.ts_stream.Save_CSV(dir_output=f'{figdir}', label=f'seq_by_W.csv')

#     if(viz is False): plt.close()
#     #--------------------------------#
#     return mstream




#================================================================#
#
# Classification
#
#================================================================#
# class MClassifiers():
#      def __init__(self):

#         (self.clf_names, self.classifiers) = Classifier_CORE.create_clf_set()
#         #logging.warning(self.clf_names)
#         self.compare_clf_core     =  {}
#         self.compare_accuracy     =  {}  # accuracy
#         self.compare_speed        =  {}  # speed
#         self.compare_y_pred       =  {}  # y_pred


# def _create_classifier(msws, mstream, figdir): 
#     logging.warning(figdir)
#     (seq_X, seq_F, seq_y) = _create_seq_train_from_mstream(msws, mstream, fitness='rmse', figdir=figdir) #, viz=True)
#     mclf = MClassifiers()
#     msws.mclf = mclf
#     # --- iterate over classifiers
#     for clf_name, clf in zip(mclf.clf_names, mclf.classifiers):
#         logging.warning(f'{clf_name, clf}')
#         clf_core = Classifier_CORE(clf, clf_name)
#         clf_core.classify_train(seq_F, seq_y)
#         clf_core.classify_pred(seq_F, seq_y)
#         #--------------------------------#
#         plt.figure(figsize=(6,4))
#         plt.subplot(511)
#         plt.plot(seq_X)
#         plt.title(f'[{clf_name}]') #(speed_pred: {clf_core.speed_pred:.4f}') 
#         plt.subplot(512)
#         plt.plot(seq_y, '-', label='test (true value)')
#         plt.legend()
#         plt.subplot(513)
#         plt.plot(clf_core.y_test_pred, '-', label='pred')
#         plt.legend()
#         plt.subplot(514)
#         plt.plot(clf_core.y_test_pred_p, label='pred (prebability)')
#         plt.legend()
#         plt.tight_layout()
#         plt.savefig(f'{figdir}/fig_classifier_{clf_name}.png') #%(figdir, clf_name))
#         plt.close()   
#         utl.plot_confusion_matrix(seq_y, clf_core.y_test_pred, viz=False, figfn=f'{figdir}/fig_classifier_{clf_name}_cf.png')
#         #--------------------------------#
#         mclf.compare_clf_core[clf_name] = clf_core
#         mclf.compare_accuracy[clf_name] = clf_core.accuracy_pred
#         mclf.compare_speed[clf_name] = {'speed_fit':clf_core.speed_train, 'speed_pred':clf_core.speed_pred} 
#         mclf.compare_y_pred[clf_name] = clf_core.y_test_pred
#         #--------------------------------#
#     #--------------------------------#
#     logging.warning('compare accuracy')
#     utl.plot_compare_matrix(mclf.compare_accuracy, style='table')
#     logging.warning('compare speed')
#     utl.plot_compare_matrix(mclf.compare_speed, style='table')
#     logging.warning('compare accuracy')
#     utl.plot_compare_matrix(mclf.compare_accuracy, style='bar')
#     logging.warning('compare speed')
#     utl.plot_compare_matrix(mclf.compare_speed, style='bar', logy=True)
#     #--------------------------------#

#     return mstream

# # def _predict_classifier(msws, mstream, figdir):
# #     mclf = msws.mclf
#     (seq_X, seq_F, seq_y) = _create_seq_train_from_mstream(msws, mstream, fitness='rmse', figdir=figdir) #, viz=True)
#     for clf_core in (mclf.compare_clf_core):
#         clf_name = clf_core.classifier_name
#         clf_core.classify_pred(seq_F, seq_y)
#         #--------------------------------#
#         plt.figure(figsize=(6,4))
#         plt.subplot(511)
#         plt.plot(seq_X)
#         plt.title(f'[{clf_name}]') #(speed_pred: {clf_core.speed_pred:.4f}') 
#         plt.subplot(512)
#         plt.plot(seq_y, '-', label='test (true value)')
#         plt.legend()
#         plt.subplot(513)
#         plt.plot(clf_core.y_test_pred, '-', label='pred')
#         plt.legend()
#         plt.subplot(514)
#         plt.plot(clf_core.y_test_pred_p, label='pred (prebability)')
#         plt.legend()
#         plt.tight_layout()
#         plt.savefig(f'{figdir}/fig_classifier_{clf_name}.png') #%(figdir, clf_name))
#         plt.close()   
#         utl.plot_confusion_matrix(seq_y, clf_core.y_test_pred, viz=False, figfn=f'{figdir}/fig_classifier_{clf_name}_cf.png')
#         #--------------------------------#
#         mclf.compare_clf_core[clf_name] = clf_core
#         mclf.compare_accuracy[clf_name] = clf_core.accuracy_pred
#         mclf.compare_speed[clf_name] = {'speed_fit':clf_core.speed_train, 'speed_pred':clf_core.speed_pred} 
#         mclf.compare_y_pred[clf_name] = clf_core.y_test_pred
#         #--------------------------------#

#     return mstream


# def _plot_classification_result(mclf, figdir):
#     for clf_core in mclf.compare_clf_core:
#         #--------------------------------#
#         plt.figure(figsize=(6,4))
#         plt.subplot(511)
#         plt.plot(seq_X)
#         plt.title(f'[{clf_core.classifier_name}]') #(speed_pred: {clf_core.speed_pred:.4f}') 
#         plt.subplot(512)
#         plt.plot(seq_y, '-', label='test (true value)')
#         plt.legend()
#         plt.subplot(513)
#         plt.plot(clf_core.y_test_pred, '-', label='pred')
#         plt.legend()
#         plt.subplot(514)
#         plt.plot(clf_core.y_test_pred_p, label='pred (prebability)')
#         plt.legend()
#         plt.tight_layout()
#         plt.savefig(f'{figdir}/fig_classifier_{clf_name}.png') #%(figdir, clf_name))
#         plt.close()   
#         utl.plot_confusion_matrix(seq_y, clf_core.y_test_pred, viz=False, figfn=f'{figdir}/fig_classifier_{clf_name}_cf.png')
#         #--------------------------------#
#         mclf.compare_clf_core[clf_name] = clf_core
#         mclf.compare_accuracy[clf_name] = clf_core.accuracy_pred
#         mclf.compare_speed[clf_name] = clf_core.speed_pred
#         mclf.compare_y_pred[clf_name] = clf_core.compare_y_pred
#         #--------------------------------#


