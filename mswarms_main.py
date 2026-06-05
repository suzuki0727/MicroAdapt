"""
main.py
- load data
- run mswarms
- run classification
- mswarms_streams (seqX_train / seqX_test)
-------------------------


"""
import mswarms.core.myutils as utl
from mswarms.mswarms_core import MSwarms_CORE
from mswarms.core.time_sequence import TimeSequence

import logging
logger = logging.getLogger(__name__)


#--------------------------------#

DBG = True
NORMALIZE_SEQ = True
#--------------------------------#



class MSwarms():
    """MSwarms (main)

     Examples: 
     ----------
     ```    
        from mswarms.mswarms_main import MSwarms

        # init MSwarms
        mswarms = MSwarms(fn_ini, dir_output)

        # load sequences (train and test)
        ts_train = mswarms.load_time_sequence_from_csv(fn_seq_X_train, fn_seq_y_train)
        ts_test  = mswarms.load_time_sequence_from_csv(fn_seq_X_test, fn_seq_y_test, ts_train=ts_train)

        # training data (offline)
        mswarms.train(ts_train)

        # testing data (online)
        mswarms.predict(ts_test)

        # (optional)
        mswarms.segmentation(th_swarms_rmse, th_swarms_num)
        mswarms.save_animation_train()
        mswarms.save_animation_pred()
     ```


    """

    def __init__(self, fn_ini:str, dir_output:str=''):
        logging.warning('# ======================================= #')
        logging.warning(f'MSwarms (main): fn_ini[{fn_ini}], dir_output[{dir_output}]')
        logging.warning('# ======================================= #')
        self.mswarms_core = MSwarms_CORE(fn_ini, dir_output)


    # --- (TRAIN). train sequence (warming up)
    def train(self, ts_train:TimeSequence, label = '', viz:bool=False, savefig:bool=False) -> None:
        self.mswarms_core.train(ts_train, label, viz, savefig)

    # --- (PREDICT). predict sequence
    def predict(self, ts_test:TimeSequence, label = '', viz:bool=False, savefig:bool=False) -> None:
        self.mswarms_core.predict(ts_test, label, viz, savefig)

    # --- (TRAIN). save animation
    def save_animation_train(self, want_remove_folder=True):
        self.mswarms_core.plot_and_save_scan_animation(self.mswarms_core.mscan_train, figdir=self.mswarms_core.dir_train, want_remove_folder=want_remove_folder)
    # --- (PREDICT). save animation
    def save_animation_pred(self, want_remove_folder=True):
        self.mswarms_core.plot_and_save_scan_animation(self.mswarms_core.mscan_test, figdir=self.mswarms_core.dir_test, want_remove_folder=want_remove_folder)

    # --- (SEGMENTATION). find segments using fitness matrix and their model-units
    def segmentation(self, mscan:MSwarms_CORE.MScan, viz:bool=False, savefig:bool=False):
        self.mswarms_core.segmentation(mscan, viz, savefig)


    # --- load seq_X from csv file, and normalize seq_X (if NORMALIZE_SEQ is True)
    def load_time_sequence_from_csv(self, fn_seq_X:str, fn_seq_y:str=None, ts_train=None, name:str='') -> TimeSequence:
        # ------------------------------------------ #
        ts = TimeSequence()
        ts.load_csv(fn_seq_X, fn_seq_y, name) 
        # ------------------------------------------ #
        if(self.mswarms_core.params.dim_seq_X != ts.dim_seq_X):
            logging.warning(f'param.dim_seq_X != ts.dim_seq_X ({ self.mswarms_core.params.dim_seq_X, ts.dim_seq_X })')
            return None
        # ------------------------------------------ #
        if(NORMALIZE_SEQ): 
            if(ts_train is None): 
                ts.normalize_seq_X(scaler=None)
            else: 
                ts.normalize_seq_X(scaler=ts_train.scaler)
        # ------------------------------------------ #
        return ts


    # --- (SAVE). save workspace
    def save_WS(self, tag:str='') -> str:
        outfn = f'{self.mswarms_core.dir_output}mswarms_{tag}.obj'
        logging.warning('save --- [%s]'%(outfn))
        utl.save_obj(self, outfn)
        return outfn

    



