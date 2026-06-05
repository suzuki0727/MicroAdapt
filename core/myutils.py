"""
Additional util functions (e.g., I/O, print)
-------------------------



"""

import copy
import glob
import logging
import os
import pickle
import shutil
import sys
import time
from datetime import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from matplotlib import cm
from PIL import Image
#from tqdm import tqdm
import pandas as pd
#import ffmpy
import math
# png to mp4
import glob
import cv2
import re
#

import seaborn as sns
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score



logger = logging.getLogger(__name__)

#-----------------#
# init settings   #
#-----------------#
ZERO=1.e-10
INF= 1.e+10
DELTA=1.e-4
NAN=np.nan
YES=1; NO=0;
MAX_GUESS_ITER = 10000
#------------------#


#def checkpoint():
#    logging.warning(">>> CHECK POINT <<<")
#--------------------------------------------------------------------#
# usage:  
# time_st = utl.time_st()
# speed   = utl.time_ed(time_st)   
#    
def time_st():
    return time.perf_counter() 
def time_ed(time_st:float):
    return (time.perf_counter() - time_st)



def get_time_str():
    tdatetime = dt.now()
    tstr = tdatetime.strftime('%Y%m%d%H%M%S') #('%Y-%m-%d_%H%M%S')
    return tstr
#--------------------------------------------------------------------#

def get_date_str():
    tdatetime = dt.now()
    tstr = tdatetime.strftime('%Y-%m-%d')
    return tstr
#--------------------------------------------------------------------#

# def dotting(dot='.'):
#     sys.stdout.write(dot)
#     sys.stdout.flush()



def dcopy(X):
    Y=copy.deepcopy(X)
    return Y



import matplotlib.colors as mcolors

def plot_bar(X_vec, color=mcolors.TABLEAU_COLORS): #i.e., ['blue', 'orange', 'green', 'red])
    plt.bar(range(0,len(X_vec)), X_vec, color=color) 





#--------------------------------------------------------------------#

def accuracy_metrics(y_true, y_pred, mode_model='reg'):
    #--------------------------------#
    if(np.size(y_true) == np.sum(np.isnan(y_true))): return np.nan
    if(np.size(y_pred) == np.sum(np.isnan(y_pred))): return np.nan
    #--------------------------------#
    # remove nan values
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    idx_not_nan = np.logical_and( (~np.isnan(y_true)) , ~np.isnan(y_pred) )
    y_true = y_true[idx_not_nan]  
    y_pred = y_pred[idx_not_nan] 
    #--------------------------------#
    res_accuracy = {}
    if(mode_model is 'clf'):
        res_accuracy = {
            "Accuracy":  accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, average='macro'), 
            "Recall":    recall_score(y_true, y_pred, average='macro'), 
            "F-measure": f1_score(y_true, y_pred, average='macro'), 
            }
    if(mode_model is 'reg'):
        mse = mean_squared_error(y_true, y_pred)
        res_accuracy = {
            #"myRMSE": mynanmean(RMSE_each(y_true, y_pred)),
            #"myRMSE": RMSE(y_true, y_pred),
            "MSE":    mse,
            "MAE":    mean_absolute_error(y_true, y_pred),
            "RMSE":   np.sqrt(mse),
            "R2":     r2_score(y_true, y_pred), 
            #"MAPE":   mean_absolute_percentage_error(y_true, y_pred)
        }
    #--------------------------------#
    return res_accuracy
# others: 
# from sklearn.metrics import classification_report
# classification_report(y_test, y_test_pred, output_dict=True)

def accuracy(y_true, y_pred, type='MSE'):
    val = np.nan
    if(type=='MSE'):
        val =  mean_squared_error(y_true, y_pred)
    elif(type=='MAE'):
        val =  mean_absolute_error(y_true, y_pred)
    elif(type=='RMSE'):
        val =  np.sqrt(mean_squared_error(y_true, y_pred))
    return val




def plot_compare_matrix(compare_dic, fn_output='', want_print=False):
    df_compare = pd.DataFrame.from_dict(compare_dic, orient="index").T
    pd.set_option("display.precision",4)
    if(fn_output is not ''):
        fn_csv=f'{fn_output}_df.csv'
        logging.warning(f'save to : {fn_csv}')
        df_compare.to_csv(fn_csv, index=True)
        if(want_print):
            display(df_compare.style.highlight_min(color="lightblue", axis=1).highlight_max(color="yellow", axis=1))
            print(f'# ================================================ #')
            print(df_compare)
            print(f'# ================================================ #')
# def plot_compare_matrix(compare_dic, style='table', logy=False, fn_output='', want_print=False):
#     df_compare = pd.DataFrame.from_dict(compare_dic, orient="index").T
#     pd.set_option("display.precision",4)
#     if(style=='table'):
#         display(df_compare.style.highlight_min(color="lightblue", axis=1).highlight_max(color="yellow", axis=1))
#     if(style=='bar'):
#         df_compare.T.plot.bar(figsize=(8,2), logy=logy)
#     if(style=='scatter'):
#         df_compare.T.plot.scatter(figsize=(8,2))
#     if(fn_output is not ''):
#         #fn_fig=f'{fn_output}_df.png'
#         fn_csv=f'{fn_output}_df.csv'
#         #logging.warning(f'save to : {fn_fig, fn_csv}')
#         logging.warning(f'save to : {fn_csv}')
#         df_compare.to_csv(fn_csv, index=True)
#         if(want_print):
#             print(f'# ================================================ #')
#             print(df_compare)
#             print(f'# ================================================ #')
#         #dfi.export(df_compare, fn_fig)



# e.g.,
# x_lbl=y_lbl=['Rg1', 'Rg2', 'Rg3', 'Rg4']
# utl.plot_confusion_matrix(y_test, y_test_pred) 
# utl.plot_confusion_matrix(y_test, y_test_pred, percentage=True,  x_labels=x_lbl, y_labels=y_lbl)
# utl.plot_confusion_matrix(y_test, y_test_pred, percentage=False, x_labels=x_lbl, y_labels=y_lbl)
def plot_confusion_matrix(y_true, y_pred, mode_model='clf', percentage=False, x_labels=[], y_labels=[], figsize=(3,2), viz=False, figfn=''):
    if(mode_model is 'reg'):
        plt.figure(figsize=figsize)
        #plt.subplot(211)
        plt.plot(y_true)
        #plt.subplot(212)
        plt.plot(y_pred)
        if(figfn != ''): plt.savefig(figfn)
        if(viz): plt.show() 
        else: plt.close()

        return

    cf_matrix =  confusion_matrix(y_true, y_pred)
    accuracy  =  accuracy_score(y_true, y_pred)
    f1        =  f1_score(y_true, y_pred, average='macro')
    # figure size
    plt.figure(figsize=figsize)
    if(percentage): 
        ax = sns.heatmap(cf_matrix/np.sum(cf_matrix), annot=True, fmt='.1%', cmap='Blues')
    else: 
        ax = sns.heatmap(cf_matrix, annot=True, fmt='.0f', cmap='Blues')
    ax.set_title(f'Confusion Matrix (acc:{accuracy:.2f}, f1:{f1:.2f})');
    ax.set_xlabel('Predicted Category')
    ax.set_ylabel('Actual Category ');
    # ## Ticket labels 
    if(x_labels !=[] and y_labels != []):
        ax.xaxis.set_ticklabels(x_labels)
        ax.yaxis.set_ticklabels(y_labels)
    # ## Display the visualization of the Confusion Matrix.
    if(figfn != ''): plt.savefig(figfn)
    if(viz): plt.show() 
    else: plt.close()



def plot_matrix(A):
    """plot matrix (A)
    - e.g., A = np.random.randint(0, 10, size=(20, 20))
    """
    
    cm = sns.light_palette("blue", as_cmap=True)
    df=pd.DataFrame(A)
    x=df.style.background_gradient(cmap=cm)
    display(x)
    x
    return x



def print_Mat(X):
    if(np.ndim(X)==1): 
        # array
        a=len(X)
        for i in range(0,a):
            #print u"%.4e" % X[i],
            print("%.4e" % X[i])
        print("")
    elif(np.ndim(X)==2):
        # matrix
        (a,b)=np.shape(X)
        for i in range(0,a):
            for j in range(0,b):
                #print u"%.4e" % X[i][j],
                print("%.4e" % X[i][j])
            print("")
    else:
        print("NaN") 




def plot_segmentations(regime_IDs):
    num_swarms= max(regime_IDs) + 1

    import matplotlib.colors as mcolors
    colors=list(mcolors.TABLEAU_COLORS.keys())
    #colors=list(mcolors.XKCD_COLORS.keys())

    #st_ed_set_s=[]
    for idx_swarm in range(0, num_swarms):
        #st_ed_set_s.append(_create_sted_set(regime_IDs, idx_swarm))
        st_ed_set  = _create_sted_set(regime_IDs, idx_swarm)
        #print(st_ed_set)
        for st_ed in st_ed_set:
            t_st = st_ed['t_st'] 
            t_ed = st_ed['t_ed'] 
            
            plt.axvspan(t_st, t_ed, color=colors[int(idx_swarm % len(colors))], alpha=0.2) 
            # plt.axvspan(t_st-2, t_ed+2, color=colors[int(idx_swarm % len(colors))], alpha=0.1) #color=mcolors.TABLEAU_COLORS[idx_swarm]) #colors[idx_swarm])


def _create_sted_set(regime_IDs, idx_swarm:int):
    sted_sets = []
    t_st=-1; t_ed=-1
    #for i in range(num_swarms):
    for t in range(0, len(regime_IDs)):
        if(t_st == -1 and regime_IDs[t]==idx_swarm):
            t_st = t
            #print(f't_st: {t_st}, {t_ed}')
        if(t_st != -1  and (regime_IDs[t]!=idx_swarm or t==len(regime_IDs)-1) ): 
            t_ed = t
            sted_sets.append({'t_st': t_st, 't_ed': t_ed})
            #print(f't_ed: {t_st}, {t_ed}')
            t_st=-1; t_ed=-1
    #print(sted_sets)
    return sted_sets



#--------------------------------------------------------------------#

def myerror(msg=None):
    if(msg is not None): logging.error(msg)
    sys.exit()

#--------------------------------------------------------------------#


def mkdir(dir_name):
    """mkdir (make directory)

    Parameters
    ----------
    dir_name : String
        directory name
    """
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)

def make_gif_from_folder(folder, out_file_path, remove_folder=True):
    """make gif file from png file set
        e.g., make_gif_from_folder(dir_ss, fn_fig, remove_folder=False)

    Parameters
    ----------
    folder : String
        e.g., ./fig/xxx0001.png etc.
    out_file_path : String
        e.g., output.gif
    remove_folder : bool, optional
        remove directory (i.g., png set), by default True
    """
    files = os.path.join(folder, '*.png')
    img, *imgs = [Image.open(f) for f in sorted(glob.glob(files))]
    img.save(fp=out_file_path, format='GIF', append_images=imgs,
             save_all=True, duration=200, loop=0)
    ## gif -> mp4
    #ff = ffmpy.FFmpeg(inputs={out_file_path: None}, outputs={f'{out_file_path}.mp4': None})
    #ff.run()
    if(remove_folder): shutil.rmtree(folder, ignore_errors=True)



def atoi(text):
    return int(text) if text.isdigit() else text
def natural_keys(text):
    return [ atoi(c) for c in re.split(r'(\d+)', text) ]
def make_mp4_from_png(dir_pngs, fn_mp4, remove_folder=False):
    img_array = []
    for filename in sorted(glob.glob(f'{dir_pngs}*.png'), key=natural_keys):
        img = cv2.imread(filename)
        height, width, layers = img.shape
        size = (width, height)
        img_array.append(img)
    out = cv2.VideoWriter(fn_mp4, cv2.VideoWriter_fourcc(*'mp4v'), 5.0, size)
    for i in range(len(img_array)):
        out.write(img_array[i])
    out.release()



#--------------------------------------------------------------------#

def resetCol(): 
    try: 
        plt.gca().set_prop_cycle(None)
    except:
        try: plt.gca().set_color_cycle(None)
        except: logging.error("cannot: cycle")


def plot_lines(Lines, mn, mx, wd, c):
    for i in Lines:
        plt.plot([i,i],[mn,mx], '-', lw=wd, color=c)



plt.rcParams['figure.figsize'] = [12, 6] # default = [6.0, 4.0]
plt.rcParams['figure.dpi']     = 100     # default = 72.0
plt.rcParams['font.size']      = 7.5     # default = 10.0

cmap = cm.colors.LinearSegmentedColormap.from_list('Custom',
                                                   [(0, '#2f9599'),
                                                    (0.45, '#eee'),
                                                    (1, '#8800ff')], N=256)



#--------------------------------------------------------------------#





def zero2nan(X):
    X[X==0]=np.nan
    return X

def nan2zero(X):
    X[np.isnan(X)]=0;
    return X

# # X: org, E: est
# def RMSER(X,E):
#     errR = RMSE(X,E)/(ZERO + RMSE(X,[]))
#     return errR

def RMSE(A,B=[]):
    if(isinstance(B, list) and len(B)==0): B=0.0*A;
    diff=A.flatten() - B.flatten()
    #np.size(B) == np.sum(np.isnan(B))
    return np.sqrt(mynanmean(pow(diff, 2)))

# def RMSER_each(A,B):
#     err=np.zeros(len(A))
#     if(B==[]): B=0.0*A;
#     for i in range(0,len(A)):
#         err[i]=RMSER(A[i],B[i])
#     return err

def RMSE_each(A,B):
    err=np.zeros(len(A))
    if(isinstance(B, list) and len(B)==0): B=0.0*A;
    for i in range(0,len(A)):
        err[i]=RMSE(A[i],B[i])
    return err
    #return np.sqrt((pow(diff, 2)))



# from sklearn.metrics import r2_score
# r2_score
def my_R2(X_true,X_pred):
    X_true = X_true.flatten()
    X_pred = X_pred.flatten()
    avg_true = np.nanmean(X_true)
    a = np.nansum( pow(X_true - X_pred,   2) )
    b = np.nansum( pow(X_true - avg_true, 2) )
    r2 = 1.0 - (a/b)
    return r2 if r2>0 else 0

def my_R2_each(A,B):
    err=np.zeros(len(A))
    if(isinstance(B, list) and len(B)==0): B=0.0*A;
    for i in range(0,len(A)):
        err[i]=my_R2(A[i],B[i])
    return err



def mynanmean(X):
    if(np.size(X) == np.sum(np.isnan(X))): 
        return np.nan
    else: 
        return np.nanmean(X)

def myreshape(X):
    if(np.ndim(X)==1):  
        n=len(X); d=1;
        X=X.reshape((n,d))
    return X

#--------------------------------------------------------------------#


# duplicate 
def rand_ints_dup(low, high, size=1):
  return [np.random.randint(low, high) for i in range(size)]

# non-duplicate
def rand_ints_nodup(low, high, size=1):
    if(high < size): logging.warning('high < size'); return []
    ns = []
    while len(ns) < size:
        n = np.random.randint(low, high)
        if not n in ns: ns.append(n)
    return ns




# #--------------------------------------------------------------------#
# #-----------------------------#
# # input: X[n][d]    d-dim seq of length n
# #        wd:        window-size
# # output: Y[n][d]   smooth seq
# #-----------------------------#
# def smoothExp(X, wd):
#     # (1) set parameter alpha
#     if(wd>=1): # if wd<=1, then alpha=2/(windowsize+1)
#         alpha=2.0/(wd+1.0)
#     else: 
#         alpha=wd
#     # (2) check size: X (n x d)
#     (n,d)=np.shape(X)
#     # (3) exponential smoothing
#     s=np.zeros((n,d))
#     s[0,:]=X[0,:]
#     for i in range(0,d):
#         for t in range(0+1,n):
#             s[t,i]=alpha*X[t,i] + (1-alpha)*s[t-1,i]
#             if(np.isnan(X[t,i])):
#                 s[t,i]= alpha*s[t-1,i] + (1-alpha)*s[t-1,i]
#     Y=s
#     return Y



# #-----------------------------#
# # input: X[n][d]    d-dim seq of length n
# #        wd:        window-size
# # output: Y[n][d]   smooth seq
# #-----------------------------#

def smoothMA(X, wd):
    return smoothMAo(X,wd)
    #return make_smooth_MA_online(X,wd)

# MA-online
def smoothMAo(X, wd):
    wd = int(wd)
    if(wd==1):
        return X
    # X[n][d]
    (n,d)=np.shape(X)
    Y = np.zeros((n,d))
    for i in range(0,d):
        #Y[:,i] = np.convolve(X[:,i], np.ones(wd)/wd, mode='same')
        Y[:,i] = valid_convolve(X[:,i], wd)
    return Y


def valid_convolve(xx, wdsize):
    b = np.ones(wdsize)/wdsize
    xx_mean = np.convolve(xx, b, mode="same")
    n_conv = math.ceil(wdsize/2)
    xx_mean[0] *= wdsize/n_conv
    for i in range(1, n_conv):
        xx_mean[i] *= wdsize/(i+n_conv)
        xx_mean[-i] *= wdsize/(i + n_conv - (wdsize % 2)) 
    return xx_mean


#-----------------------------#
# input: X[n][d]    d-dim seq of length n
#        wd:        window-size
# output: Y[int(n/wd)][d]   smooth seq
#-----------------------------#
# aggregate
def smootherAGG(X, wd):
    wd = int(wd)
    if(wd==1):
        return X
    # X[n][d]
    (n,d)=np.shape(X)
    n2=int(n/wd)
    Y = np.zeros((n2,d))
    for i in range(0,d):
        for j in range(0,n2):
            sum=0
            for w in range(0,wd):
               sum+=X[j*wd+w][i] 
            Y[j][i]=sum
    return Y
#-----------------------------#
# input: X[n][d]    d-dim seq of length n
#        wd:        window-size
# output: Y[int(n/wd)][d]   smooth seq (average)
#-----------------------------#
# average
def smootherAVG(X, wd):
    wd = int(wd)
    if(wd==1):
        return X
    # X[n][d]
    (n,d)=np.shape(X)
    n2=int(n/wd)
    Y = np.zeros((n2,d))
    for i in range(0,d):
        for j in range(0,n2):
            sum=0
            for w in range(0,wd):
               sum+=X[j*wd+w][i] 
            Y[j][i]=sum/wd
    return Y
        

####################
# find min & max of the sequence X  --- min & max (+/-) xx%
####################
def compute_minmax_R(seq_X:np.ndarray, th_max_R:float):
    vals=seq_X.flatten()
    mn=float(np.min(vals))
    mx=float(np.max(vals))
    height=mx-mn
    th_min_monad=mn - height*th_max_R
    th_max_monad=mx + height*th_max_R    
    #logging.warning(f'mn:{mn:.4f}, mx:{mx:.4f}, mx-mn/height:{height:.4f}, mn_th:{th_min_monad:.4f}, mx_th:{th_max_monad:.4f}')
    return (th_min_monad, th_max_monad)

           

def compute_minmax(seq_X:np.ndarray):
    mn_seq_X=float(np.nanmin(seq_X.flatten()))
    mx_seq_X=float(np.nanmax(seq_X.flatten()))
    return (mn_seq_X, mx_seq_X)

def compute_minmax_H(seq_X_H:list):
    num_level = len(seq_X_H)
    mn_seq_X_H = []; mx_seq_X_H = []
    for i in range(num_level):
        mn_seq_X_H.append(np.nanmin(seq_X_H[i].flatten()))
        mx_seq_X_H.append(np.nanmax(seq_X_H[i].flatten()))
    return (mn_seq_X_H, mx_seq_X_H)


####################
# resampling, moving average etc.
####################
def make_seq_longthen_wd(seq_X:np.ndarray, len_time_points:int):
    if(len_time_points == 1): return seq_X # do not need to longthen seq
    seq_X_long = []
    # longthen
    (len_seq_X, dim_seq_X) = np.shape(seq_X)
    for t in range(0, len_seq_X, 1):
        for j in range(0, len_time_points):
            seq_X_long.append(seq_X[t,:]) 
    seq_X_long = np.array(seq_X_long)
    # moving average
    seq_X_long = smoothMAo(seq_X_long, len_time_points)
    #seq_X_long = make_smooth_MA(seq_X_long, len_time_points)
    return seq_X_long

def make_seq_shorten_wd(seq_X:np.ndarray, len_time_points:int):
    if(len_time_points == 1): return seq_X # do not need to shorten seq
    #seq_X_short = []
    (len_seq_X, dim_seq_X) = np.shape(seq_X)
    len_seq_X_short = int(np.ceil(len_seq_X/len_time_points)) # + 1
    seq_X_short = np.zeros((len_seq_X_short, dim_seq_X))
    #(len_seq_X, dim_seq_X) = np.shape(seq_X)
    # for t in range(0, len_seq_X, len_time_points):
    #     seq_X_short.append(np.nanmean(seq_X[ t : (t+len_time_points) , :], axis=0))
    # seq_X_short = np.array(seq_X_short)
    for t_idx, t in enumerate( range(0, len_seq_X, len_time_points) ) :
        seq_X_short[t_idx] = np.nanmean(seq_X[ t : (t+len_time_points) , :], axis=0)
    return seq_X_short



def add_int_to_list(a:list, value:int):
    return list(map(lambda x:x+value, a))

def dev_int_to_list(a:list, value:float):
    return list(map(lambda x:int(x/value), a))


# def make_smooth_MA(seq_X:np.ndarray, len_time_points:int):
#     (len_seq_X, dim_seq_X) = np.shape(seq_X)
#     wd=int(len_time_points/2)
#     seq_X_ma = [] 
#     for t in range(0, len_seq_X, 1):
#         t_st = max(0, t-wd)
#         t_ed = min(len_seq_X, t+wd)
#         seq_X_sub = seq_X[t_st:t_ed,:]
#         seq_X_sub_ma = np.nanmean(seq_X_sub, axis=0)
#         seq_X_ma.append(seq_X_sub_ma)
#     return np.array(seq_X_ma)

# def make_smooth_MA_online(seq_X:np.ndarray, len_time_points:int):
#     (len_seq_X, dim_seq_X) = np.shape(seq_X)
#     #wd=int(len_time_points/2)
#     seq_X_ma = [] 
#     # t = 0
#     seq_X_ma.append(seq_X[0]) 
#     # t > 0
#     for t in range(1, len_seq_X, 1):
#         t_st = max(0, t-len_time_points)
#         t_ed = t #min(len_seq_X, t+len_time_points)
#         seq_X_sub = seq_X[t_st:t_ed,:]
#         seq_X_sub_ma = np.nanmean(seq_X_sub, axis=0)
#         seq_X_ma.append(seq_X_sub_ma)
#     return np.array(seq_X_ma)


####################
# misc 
####################
def func_Weight(n:int, wtype):
    #n=float(n)
    if(wtype=='uniform'):
        # uniform
        return 1.0*np.ones((n))
    elif(wtype=='linear'):
        # linear 
        return 1.0*np.arange(0,n)
    # elif(wtype=='linear_inv'):
    #     # linear  (inverse)
    #     return 1.0*np.arange(n,0,-1)
    elif(wtype=='exp'):
        # exponential
        T=n/2.0; ticks=np.arange(0,n)
        val=np.exp(ticks/T)
        #val=(val)/sum(val)*n
        return val
   

# object IO  ( xxx.obj)
def load_obj(fn):
    f = open("%s"%(fn),'rb')
    obj = pickle.load(f)
    f.close()
    return obj
def save_obj(obj, fn):
    f=open("%s"%(fn), "wb")
    pickle.dump(obj, f)
    f.close()




def ndarray2dfnf(seq_X:np.ndarray):
    df_seq_X  = pd.DataFrame(seq_X) #, columns=self.col_dims_X)
    df_seq_X  = pd.melt(df_seq_X, var_name='unique_id', value_name='y')
    df_seq_X['ds'] = pd.Timestamp('2000-01-01T12') #'2020-01-01panda'
    return df_seq_X

# def dfnf2ndarray(df:pd.DataFrame):
#     return seq_X


def strtobool (val):
    """Convert a string representation of truth to true (1) or false (0).
    True values are 'y', 'yes', 't', 'true', 'on', and '1'; false values
    are 'n', 'no', 'f', 'false', 'off', and '0'.  Raises ValueError if
    'val' is anything else.
    """
    val = val.lower()
    if val in ('y', 'yes', 't', 'true', 'on', '1'):
        return 1
    elif val in ('n', 'no', 'f', 'false', 'off', '0'):
        return 0
    else:
        raise ValueError("invalid truth value %r" % (val,))
