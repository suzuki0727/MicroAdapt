
import configparser
import logging
import mswarms.core.myutils as utl

logger = logging.getLogger(__name__)

class MSwarm_Parameters():
    # ------------------------------------------ #
    # init settings
    # ------------------------------------------ #
    def __getitem__(self, key):
        return self.__dict__[key]
    def __setitem__(self, key, value):
        self.__dict__[key] = value
    def __str__(self):
        return f'[parameters: {self.data_label}]' 
    def __repr__(self):
        return f'[parameters: {self.data_label}]' 
    # ------------------------------------------ #

    def __init__(self, fn_ini): 
        #--------------------------------#
        logging.warning(f'load parameters.ini: fn_ini[{fn_ini}]')
        config = configparser.SafeConfigParser()
        config.read(fn_ini)
        #--------------------------------#
        # info
        self.data_label:str     = str(config['INFO']['data_label'])
        self.dim_seq_X:int      = int(config['INFO']['dim_seq_X'])
        # model
        self.model_monads:dict  = eval(str(config['PARAMETERS']['model_monads']))
        # parameters
        self.num_monads:int     = int(config['PARAMETERS']['num_monads'])
        self.num_prediction_topk:int     = int(config['PARAMETERS']['num_prediction_topk'])
        self.type_fit:str       = str(config['PARAMETERS']['type_fit']) #'uniform' # default: uniform {'uniform', 'linear'}
        self.use_static_model:bool          = bool(utl.strtobool(config['PARAMETERS']['use_static_model']))
        self.use_lsfit:bool          = bool(utl.strtobool(config['PARAMETERS']['use_lsfit']))
        self.model_monads_static= utl.dcopy(self.model_monads); self.model_monads_static['mode'] = 'STATIC' # 
        #  windows
        self.len_report_window:int       =  int(config['WINDOWS']['len_report_window'])
        self.len_forecast_window_seq_X:int  =  int(config['WINDOWS']['len_forecast_window_seq_X'])
        self.len_forecast_window_seq_y:int  =  int(config['WINDOWS']['len_forecast_window_seq_y'])
        self.len_update_window:int          =  int(config['WINDOWS']['len_update_window'])
        self.len_current_window:int         =  int(config['WINDOWS']['len_current_window'])
        self.len_time_points:int            =  self.len_report_window 
        # segmentation
        self.num_swarms:int     = int(config['SEGMENTATION']['num_swarms'])
        self.growth_rate:float  = float(config['SEGMENTATION']['growth_rate'])
        # multi-scale
        self.len_moving_average_H:list  = eval(config['MULTISCALE']['len_moving_average_H'])
        self.num_levels:list            = eval(config['MULTISCALE']['num_levels'])
        # compute parameters 
        self.compute_params()

        # self.want_mscale_fitting:bool       = bool(utl.strtobool(config['PARAMETERS']['want_mscale_fitting']))


    def compute_params(self):
        #--------------------------------#
        # window settings
        self.len_monads:int             =   self.len_current_window + self.len_forecast_window_seq_X + self.len_report_window
        # if too small monad sets
        if(self.num_prediction_topk > self.num_monads): 
            self.num_prediction_topk    =   self.num_monads
            self.num_swarms             =   self.num_monads
        #--------------------------------#


    # for analysis
    def set_params(self, params_name:str, param:int):
        #--------------------------------#
        if(params_name == 'num_monads'): 
            self.num_monads           =  param
        if(params_name == 'num_prediction_topk'): 
            self.num_prediction_topk  =  param
        if(params_name == 'len_update_window'): 
            self.len_update_window    =  param
        if(params_name == 'len_current_window'): 
            self.len_current_window   =  param
        if(params_name == 'num_levels'): 
            self.num_levels   =  param
        #--------------------------------#
        self.compute_params()
        #--------------------------------#



    def save_params(self, fn_output:str):
        logging.warning(f'save parameters.ini: fn_output[{fn_output}]')
        #--------------------------------#
        config = configparser.SafeConfigParser()
        config.add_section("INFO")
        config.set('INFO', 'data_label', self.data_label)
        config.set('INFO', 'dim_seq_X',  str(self.dim_seq_X))
        config.add_section("PARAMETERS")
        config.set('PARAMETERS', 'model_monads', str(self.model_monads))
        config.set('PARAMETERS', 'num_monads',   str(self.num_monads))
        config.set('PARAMETERS', 'len_monads',   str(self.len_monads))
        config.set('PARAMETERS', 'num_prediction_topk',  str(self.num_prediction_topk))
        config.set('PARAMETERS', 'type_fit',  self.type_fit)
        # config.set('PARAMETERS', 'want_mscale_fitting',  str(self.want_mscale_fitting))
        config.set('PARAMETERS', 'use_static_model',  str(self.use_static_model))
        config.set('PARAMETERS', 'use_lsfit',  str(self.use_lsfit))
        config.add_section("WINDOWS")
        config.set('WINDOWS', 'len_report_window',   str(self.len_report_window))
        config.set('WINDOWS', 'len_current_window',     str(self.len_current_window))
        config.set('WINDOWS', 'len_forecast_window_seq_X',    str(self.len_forecast_window_seq_X))
        config.set('WINDOWS', 'len_forecast_window_seq_y',    str(self.len_forecast_window_seq_y))
        # config.set('WINDOWS', 'len_full_window',    str(self.len_full_window))
        config.set('WINDOWS', 'len_update_window',  str(self.len_update_window))
        config.set('WINDOWS', 'len_time_points',    str(self.len_time_points))
        config.add_section("SEGMENTATION")
        config.set('SEGMENTATION', 'num_swarms',    str(self.num_swarms))
        config.set('SEGMENTATION', 'growth_rate',   str(self.growth_rate))
        config.add_section("MULTISCALE")
        config.set('MULTISCALE', 'len_moving_average_H',  str(self.len_moving_average_H))
        config.set('MULTISCALE', 'num_levels',            str(self.num_levels))
        #--------------------------------#
        with open(fn_output, "w") as config_file:
            config.write(config_file)
        #--------------------------------#

