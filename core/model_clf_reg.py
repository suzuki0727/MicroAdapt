"""
Classifier_CORE (classifier/regressor)
-------------------------



"""
import numpy as np
import matplotlib.pyplot as plt
import mswarms.utils.myutils as utl
# from mswarms.models.fit_LDS   import Fit_LDS
# from mswarms.models.model_lds import Model_LDS
# from mswarms.models.model_lds import model_func
# from mswarms.models.fit_LeastSquare import Fit_LeastSquare
import seaborn as sns


from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
# from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from mswarms.models.classifier_NN import Model_NNClassifier
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor


import logging
logger = logging.getLogger(__name__)
DBG = True


#def get_classifier_set():



class Model_CLF_REG:
    """Model_CLF_REG

     Examples: 
     ----------
     ```
     model = Model_CLF_REG()
     
     ```

    """

    def __getitem__(self, key):
        return self.__dict__[key]
    def __setitem__(self, key, value):
        self.__dict__[key] = value
    def __str__(self):
        return f'[Model_CLF_REG]: {self.model_names} '
    def __repr__(self):
        return f'[Model_CLF_REG]: {self.model_names} '


    def __init__(self, len_forecast_window_seq_y:int, mode_model='clf', idx_selected_list=[0], dir_output:str=''):
        self.mode_model = mode_model
        #--------------------------------#
        self.dir_output = dir_output
        utl.mkdir(self.dir_output)
        #--------------------------------#
        self.seq_X_train      =  None
        self.seq_F_train      =  None
        self.seq_P_train      =  None
        #self.seq_y_train      =  None
        self.seq_yf_train      =  None
        #--------------------------------#
        self.seq_X_test       =  None
        self.seq_F_test       =  None
        self.seq_P_test       =  None
        self.seq_yf_test_true  =  None
        #--------------------------------#
        self.seq_yf_test_pred_set    =  {}
        self.seq_yf_test_pred_p_set  =  {}
        #--------------------------------#
        self.speed_train_set     = {}
        self.speed_test_set      = {}
        self.accuracy_test_set   = {}
        #--------------------------------#
        self.len_forecast_window_seq_y = len_forecast_window_seq_y
        self.idx_selected_list = idx_selected_list
        (self.model_names, self.model_set) = _create_models(mode_model=mode_model)
        logging.warning('# ======================================= #')
        logging.warning(f'len_forecast_window_seq_y: {self.len_forecast_window_seq_y}')
        logging.warning(self.model_names)
        logging.warning('# ======================================= #')
        #--------------------------------#




    def compute_results(self):
        num_models   =  len(self.model_set)
        #--------------------------------#
        speed_train       =   {}
        speed_pred_sum    =   {} 
        rmse_pred_avg     =   {}
        #--------------------------------#
        for model_idx in range(0, num_models):
                speed_train[self.model_names[model_idx]]      = self.speed_train_set[model_idx]
                speed_pred_sum[self.model_names[model_idx]]   = self.speed_test_set[model_idx]
                rmse_pred_avg[self.model_names[model_idx]]    = self.accuracy_test_set[model_idx] #utl.mynanmean(utl.RMSE_each(self.ts_test.seq_X, self.seq_X_forecast_results_test[model_idx]))
        #--------------------------------#
        logging.warning(f'speed (train)')
        utl.plot_compare_matrix(speed_train,    fn_output=f'{self.dir_output}results_speed_train')                
        logging.warning(f'speed (test/avg)')
        utl.plot_compare_matrix(speed_pred_sum, fn_output=f'{self.dir_output}results_speed_pred_sum')
        logging.warning(f'rmse (test)')
        utl.plot_compare_matrix(rmse_pred_avg,  fn_output=f'{self.dir_output}results_rmse_pred_avg')

        


    def train_all(self, seq_X_train, seq_y_train, seq_F_train, seq_P_train):
        num_models = len(self.model_set)
        for model_idx in range(0, num_models):
            self.train_m(seq_X_train, seq_y_train, seq_F_train, seq_P_train, model_idx)

        logging.warning(f'# ================================================ #')
        logging.warning(f'#  model_train: {self.model_names}')
        logging.warning(f'#  speed_train: {self.speed_train_set}')
        logging.warning(f'# ================================================ #')

    def train_m(self, seq_X_train, seq_y_train, seq_F_train, seq_P_train, model_idx):
        #--------------------------------#
        model      = self.model_set[model_idx]
        model_name = self.model_names[model_idx]
        #--------------------------------#
        # create train_input
        (self.seq_X_train, self.seq_yf_train, self.seq_F_train, self.seq_P_train) = self._create_input(seq_X_train, seq_y_train, seq_F_train, seq_P_train, viz=False)
        #--------------------------------#
        speed_st   =  utl.time_st()
        model.fit(self.seq_F_train, self.seq_yf_train)
        speed_train  =  utl.time_ed(speed_st)
        #--------------------------------#
        self.speed_train_set[model_idx] = speed_train
        #--------------------------------#
        logging.warning(f'[{model_name}] --- speed: {self.speed_train_set[model_idx]}')


    def predict_all(self, seq_X_test, seq_y_test_true, seq_F_test, seq_P_test): 
        self.seq_yf_test_pred_set   = {}
        self.seq_yf_test_pred_p_set = {}
        num_models = len(self.model_set)
        for model_idx in range(0, num_models):
            self.predict_m(seq_X_test, seq_y_test_true, seq_F_test, seq_P_test, model_idx)
    



    def predict_m(self, seq_X_test, seq_y_test_true, seq_F_test, seq_P_test, model_idx): 

        #--------------------------------#
        model      = self.model_set[model_idx]
        model_name = self.model_names[model_idx]
        #--------------------------------#
        (self.seq_X_test, self.seq_yf_test_true, self.seq_F_test, self.seq_P_test) = self._create_input(seq_X_test, seq_y_test_true, seq_F_test, seq_P_test, viz=False)
        (seq_yf_test_pred, seq_yf_test_pred_p, speed_pred, accuracy_pred) = self.predict_aux(model, self.seq_F_test, self.seq_yf_test_true)
        #--------------------------------#
        plt.figure(figsize=(6,6))
        plt.subplot(611)
        plt.plot(self.seq_X_test)
        plt.title(f'[{model_name}] (speed_pred: {speed_pred:.4f})') 
        plt.subplot(612)
        plt.plot(self.seq_P_test)
        plt.title(f'[in] Regime Matrix (seq_P)') 
        plt.subplot(613)
        plt.plot(self.seq_F_test)
        plt.title(f'[in] Fitness Matrix (seq_F)') 
        plt.subplot(614)
        plt.plot(self.seq_yf_test_true, '-') 
        plt.title('[out:true] seq_yf_true')
        plt.subplot(615)
        plt.plot(seq_yf_test_pred, '-') 
        plt.title('[out:predict] seq_yf_pred')
        plt.subplot(616)
        plt.plot(seq_yf_test_pred_p) 
        #plt.plot(seq_yf_test_pred_p[:,1]) 
        plt.title('seq_yf_pred (probability)')
        plt.tight_layout()
        plt.savefig(f'{self.dir_output}/fig_classifier_{model_name}.png') 
        plt.close()
        #--------------------------------#
        utl.plot_confusion_matrix(self.seq_yf_test_true, seq_yf_test_pred, mode_model=self.mode_model, viz=False, figfn=f'{self.dir_output}/fig_classifier_{model_name}_cf.png')
        #--------------------------------#
        self.accuracy_test_set[model_idx]      =  accuracy_pred
        self.speed_test_set[model_idx]         =  speed_pred
        self.seq_yf_test_pred_set[model_idx]   =  seq_yf_test_pred
        self.seq_yf_test_pred_p_set[model_idx] =  seq_yf_test_pred_p
        #--------------------------------#


    def predict_aux(self, model, seq_F_test, seq_yf_test_true=None):
        speed_st      =   utl.time_st()
        #--------------------------------#
        seq_yf_test_pred   =   model.predict(seq_F_test)
        try:  
            seq_yf_test_pred_p  =   model.predict_proba(seq_F_test)
        except: 
            seq_yf_test_pred_p  =   seq_yf_test_pred
        #--------------------------------#
        speed_pred    =   utl.time_ed(speed_st)
        accuracy_pred =   utl.accuracy_metrics(seq_yf_test_true,  seq_yf_test_pred, mode_model = self.mode_model)
        #--------------------------------#
        return (seq_yf_test_pred, seq_yf_test_pred_p, speed_pred, accuracy_pred)




    def _create_Fv(self, seq_F, idx_selected_list):
        (len_seq_F, dim_seq_F) = np.shape(seq_F)
        logging.warning(f'dim: {dim_seq_F}, len: {len_seq_F}, idx_selected_list: {idx_selected_list}')
        len_seq_Fv = len(seq_F) # - np.max(idx_selected_list)
        seq_Fv = []
        for idx in idx_selected_list:
            #logging.warning(f'idx: {idx}, len_seq_Fv: {len_seq_Fv}')
            if(idx == 0):
                seq_F_sub = seq_F[0:len_seq_Fv,:]
                seq_Fv    =seq_F_sub
            else:
                a = np.zeros((idx, dim_seq_F))
                b = seq_F[0:-idx,:]
                seq_F_sub = np.concatenate([a,b], axis=0)  
                #logging.warning(f'shape: {np.shape(a), np.shape(b)} -> {np.shape(seq_F_sub)}')
                seq_Fv = np.concatenate([seq_Fv, seq_F_sub], axis=1)
            #logging.warning(f'idx: seq_Fv:{np.shape(seq_Fv)}  seq_F_sub:{np.shape(seq_F_sub)}')
        return seq_Fv

    def _create_input(self, seq_X_org, seq_y_org, seq_F_org, seq_P_org, viz = False ):
        #--------------------------------#
        logging.warning(f'idx_selected_list: {self.idx_selected_list}')
        #--------------------------------#
        (len_seq_X,_)   =   np.shape(seq_X_org)
        t_st = 0;  
        #t_st = np.max(self.idx_selected_list)
        t_ed = len_seq_X - self.len_forecast_window_seq_y
        #--------------------------------#
        seq_F_org  = self._create_Fv(seq_F_org, self.idx_selected_list)
        #--------------------------------#
        seq_X_in         =   seq_X_org[t_st:t_ed,:]
        seq_y_in         =   seq_y_org[t_st:t_ed]
        seq_yf_in        =   seq_y_org[t_st+self.len_forecast_window_seq_y:t_ed+self.len_forecast_window_seq_y]
        seq_F_in         =   seq_F_org[t_st:t_ed,:]
        seq_P_in         =   seq_P_org[t_st:t_ed,:]
        #--------------------------------#
        #seq_F_in  = self._create_Fv(seq_F_in, self.idx_selected_list)
        #--------------------------------#
        seq_X_in[np.isnan(seq_X_in)]   = 0
        seq_y_in[np.isnan(seq_y_in)]   = 0
        seq_yf_in[np.isnan(seq_yf_in)] = 0
        seq_F_in[np.isnan(seq_F_in)]   = 0
        seq_P_in[np.isnan(seq_P_in)]   = 0
        seq_y_in  = np.ravel(seq_y_in)
        seq_yf_in = np.ravel(seq_yf_in)
        #--------------------------------#
        #--------------------------------#
        # plt.figure(figsize=(8,4))
        # plt.subplot(411)
        # plt.plot(range(t_st, t_ed), seq_X_in)
        # plt.xlim([0, len_seq_X])
        # plt.title('seq_X: Original sequence')
        # plt.subplot(412)
        # #sns.heatmap(seq_F_in.T,   cmap="RdBu_r", cbar=False)
        # sns.heatmap(seq_F_in.T, cmap="YlGnBu", cbar=False)
        # plt.title(f'seq_F: Fitness matrix')
        # plt.subplot(413)
        # plt.plot(seq_y_in)
        # plt.xlim([0, len_seq_X])
        # plt.title('seq_y (t): Frag/Assignment')
        # plt.subplot(414)
        # plt.plot(seq_yf_in)
        # plt.xlim([0, len_seq_X])
        # plt.title(f'seq_y(t+len_forecast_window (={self.len_forecast_window_seq_y})): Frag/Assignment')
        # plt.tight_layout()
        # plt.savefig(f'{self.dir_output}classifier_seq_train.png')
        # if(viz is not True): plt.close() 
        # ---------------------------------------- #
        (len_seq_F, dim_seq_F) = np.shape(seq_F_in)
        (len_seq_y) = len(seq_y_in)
        logging.warning(f'seq_F: {len_seq_F, dim_seq_F}, seq_y: {len_seq_y}, len_forecast_window: {self.len_forecast_window_seq_y}')
        return (seq_X_in, seq_yf_in, seq_F_in, seq_P_in) 



    # def estimate(self):
    #     model_lds        =  self.model_lds
    #     seq_X_ticks      =  self.seq_X_ticks
    #     seq_X_train      =  self.seq_X_train
    #     fit_LDS          =  Fit_LDS(model_lds, seq_X_ticks, seq_X_train, figfn='')
    #     self.model_lds   =  fit_LDS.fit_em(TRIALS=4, viz=False)
    #     self.rmse        =  fit_LDS.rmse
    #     self.speed       =  fit_LDS.speed
    #     if(DBG): logging.warning(self) 

    # def update(self, seq_X_ticks_new, seq_X_train_new, method='LS', BOUNDS=np.inf):
    #     model_lds        =  self.model_lds
    #     self.seq_X_ticks  =  seq_X_ticks_new 
    #     self.seq_X_train  =  seq_X_train_new 
    #     fit_LSQ          =  Fit_LeastSquare(model_lds, model_func, seq_X_ticks_new, seq_X_train_new, method=method, BOUNDS=BOUNDS)
    #     self.model_lds   =  fit_LSQ.minimize()
    #     self.rmse        =  fit_LSQ.rmse
    #     self.rsqr        =  fit_LSQ.rsqr
    #     self.speed       =  fit_LSQ.speed
    #     if(DBG): logging.warning(self) 

    # def plot_seq_X_train_pred(self, figsize=(4,2), figfn='', viz=True): #, seq_X_ticks, seq_X_pred):
    #     seq_X_ticks = self.seq_X_ticks
    #     seq_X_train = self.seq_X_train
    #     self.model_lds.plot_seq_X_train_pred(seq_X_ticks, seq_X_train, figsize=figsize, figfn=figfn, viz=viz)

    # def generate_seq_X_pred(self, n_times_pred):
    #     (_, Obs) = self.model_lds.generate(n_times_pred)
    #     seq_X_pred = Obs
    #     return seq_X_pred


    # def plot_seq_X_train_pred_forecast(self, t_s, t_e, tf_s, tf_e, 
    #                                     mn, mx, 
    #                                     seq_X_ticks_s, seq_X_train_s, 
    #                                     seq_X_ticks_sf, seq_X_train_sf):
    #     # --- predicted values
    #     seq_X_pred  =  self.generate_seq_X_pred(n_times_pred=len(seq_X_train_sf))
    #     # --- original sequence seq_X_sf
    #     plt.plot(seq_X_ticks_sf, seq_X_train_sf, '-', linewidth=5, alpha=0.1)
    #     utl.resetCol()
    #     # --- current window seq_X_s
    #     plt.plot(seq_X_ticks_s, seq_X_train_s, '-', linewidth=5, alpha=0.3)
    #     utl.resetCol()
    #     # --- predicted seq_X_pred
    #     plt.plot(seq_X_ticks_sf, seq_X_pred, '-')
    #     utl.resetCol()
    #     # --- time points
    #     utl.plot_lines([t_s, t_e], mn, mx, 0.5, 'k')    
    #     utl.plot_lines([tf_s, tf_e], mn, mx, 0.5, 'r')    
    #     plt.ylim([mn, mx])
    #     #plt.title('[R%s] %.3f'%(self.id, self.rmse)) #, color='red')
    #     #plt.title('[R%s] %.3f (cid:%d)'%(self.id, self.rmse, self.assigned_swarm_id)) #, color='red')
    #     #plt.title('[R%s] (cid:%d)'%(self.id, self.assigned_swarm_id)) 
    #     plt.title(f'[{self.id}] cid:{self.assigned_swarm_id}, {self.rmse:.2f}') #%(self.id, self.rmse, self.assigned_swarm_id)) #, color='red')






# # --- Load ini file
# def Load_ini(fn_ini):


# mode = {'clf' or 'reg'}
def _create_models(mode_model='clf', model_idx=None):

    logging.warning(f'create classifier/regressor: [{mode_model}], model_idx={model_idx}')

    clf_names=[]
    classifiers=[]

    #--------------------------------#
    if(mode_model is 'clf'):
        C = 10
        # model_names = [
        #     "clf_Logistic (basic)",
        #     "clf_Logistic (L1)",
        #     "clf_Logistic (L2-M)",
        #     "clf_Logistic (L2-OvR)",
        #     "clf_Ridge Classifier",
        #     "clf_ExtraTrees",
        #     "clf_Neural Net",
        # ]
        # model_set = [
        #     LogisticRegression(solver='liblinear'), 
        #     LogisticRegression(C=C, penalty="l1", solver="saga", multi_class="multinomial"),
        #     LogisticRegression(C=C, penalty="l2", solver="saga", multi_class="multinomial"),
        #     LogisticRegression(C=C, penalty="l2", solver="saga", multi_class="ovr"),
        #     RidgeClassifier(), #alpha=1.0)
        #     ExtraTreesClassifier(),
        #     MLPClassifier(hidden_layer_sizes=(100, 100, 100), alpha=1, max_iter=1000),
        # ]

        model_names = [
            "clf_AdaBoost",
            "clf_ExtraTrees",
            "clf_Decision Tree",
            "clf_Random Forest",
            "clf_Logistic Regression",
            #"clf_Ridge Classifier",
            "clf_Nearest Neighbors",
            "clf_Linear SVM",
            "clf_RBF SVM",
            #"clf_Gaussian Process", # too slow
            "clf_Naive Bayes",
            "clf_QDA",
            "clfMLPClassifier",
            "clf_NN_FC",
        ]

        model_set = [
            AdaBoostClassifier(),
            ExtraTreesClassifier(),
            DecisionTreeClassifier(max_depth=5),
            RandomForestClassifier(max_depth=5, n_estimators=10, max_features='sqrt'),
            LogisticRegression(solver='liblinear'), 
            #LogisticRegression(), #solver='liblinear'), 
            #RidgeClassifier(), #alpha=1.0)
            KNeighborsClassifier(3),
            SVC(kernel="linear", C=1, probability=True),
            SVC(kernel="rbf",    C=1, probability=True),
            #GaussianProcessClassifier(1.0 * RBF(1.0)),
            GaussianNB(),
            QuadraticDiscriminantAnalysis(),
            MLPClassifier(alpha=1, max_iter=1000),
            Model_NNClassifier(epoch=1000, hidden_layer1=128, hidden_layer2=64),
        ]

    #--------------------------------#
    if(mode_model is 'reg'):
        model_names = [
            "reg_LinearRegression",
            "clf_ExtraTrees",
            "clf_RandomForest",
            "reg_Ridge",
            "reg_Lasso",
            "reg_MLPClassifier",
        ]
        model_set = [
            LinearRegression(),
            ExtraTreesRegressor(),
            RandomForestRegressor(),
            Ridge(alpha=.5),
            Lasso(), #alpha=.1),
            MLPRegressor(alpha=1, max_iter=1000),
        ]
    #--------------------------------#

    if(model_idx is not None):
        model_names = model_names[model_idx]
        model_set = model_set[model_idx]
    return (model_names, model_set)




