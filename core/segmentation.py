"""
Model_Swarms
-------------------------



"""
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
import mswarms.core.myutils as utl

import logging
logger = logging.getLogger(__name__)

MULTIPROCESSING = True
# --- swarm clustering
H_CROSS_FIT= utl.INF #utl.INF # settings: {1,2, ... or INF}, default: 1
USE_RANDOM_SEED = False # False # {True: use farthest pair | False: use random pair}



MAXITER=20
MAXFEV=0.001


class Segmentation:
    """Segmentation

     Examples: 
     ----------
     ```
     seg = Segmentation()
     
     ```

    """


    def __getitem__(self, key):
        return self.__dict__[key]
    def __setitem__(self, key, value):
        self.__dict__[key] = value
    def __str__(self):
        return f'[segmentation] ' 
    def __repr__(self):
        return f'[segmentation] ' 



    #================================================================#
    #
    # segmentation (create Swarms)
    #
    #================================================================#

    def find_swarms(self, monad_set_H:dict, num_swarms:int):
        (queen_id_set, assign_Matrix) = _find_swarms_and_queens_km(monad_set_H, num_swarms) 
        # (queen_id_set, assign_Matrix, num_swarms) = _find_swarms_and_queens_td(monad_set_H) 
        return (queen_id_set, assign_Matrix)


    def compute_swarm_Matrix(self, fitness_Matrix:np.ndarray, assign_Matrix:np.ndarray):
        swarm_Matrix = _compute_swarm_Matrix(fitness_Matrix, assign_Matrix)
        return swarm_Matrix
        

    def compute_regime_Matrix_incremental(self, regime_Matrix_ini:np.ndarray, swarm_Matrix:np.ndarray, regime_Matrix:np.ndarray, growth_rate:float):
        regime_Matrix = _compute_regime_Matrix_incremental(regime_Matrix_ini, swarm_Matrix, regime_Matrix, growth_rate)
        return regime_Matrix

    def compute_regime_Matrix_full(self, swarm_Matrix:np.ndarray, regime_Matrix:np.ndarray, growth_rate:float):
        regime_Matrix = _compute_regime_Matrix_full(swarm_Matrix, regime_Matrix, growth_rate)
        return regime_Matrix





#--------------------------------#
# (A) _find_swarms_and_queens_km (k-medoid-clustering)
#--------------------------------#
def _find_swarms_and_queens_km(monad_set_H:dict, num_swarms): 
    # (a) compute cross_fitness_Matrix using monad_set
    cross_fitness_Matrix = _compute_cross_fitness_Matrix(monad_set_H) 
    # (b)find cluster using cross_fitness_Matrix
    (queen_id_set, monad_assign, swarm_assign) = _find_cluster_km(cross_fitness_Matrix, num_swarms)
    # (c) compute assign_Matrix
    assign_Matrix =  _create_assign_Matrix(monad_assign, num_swarms)
    return (queen_id_set, assign_Matrix)



def _compute_cross_fitness_Matrix(monad_set_H:dict):
    #--------------------------------#
    # given:  monad_set_H
    # output: cross_fitness_Matrix [num_monads x num_monads]
    #--------------------------------#
    num_monads       =  len(monad_set_H) # = msws.params.num_monads
    num_levels       =  min(H_CROSS_FIT, len(monad_set_H[0])) # level is H_CROSS_FIT or monad_height
    #--------------------------------#
    cross_fitness_Matrix:np.ndarray  =  np.zeros( (num_monads, num_monads) ) 
    #--------------------------------#
    # I. compute fitness for each monad
    #--------------------------------#
    monad_set_H_tmp    =   utl.dcopy(monad_set_H)  # monad_fullset : all sample models (c_samples) 
    #--------------------------------#
    logging.warning(f'[I] compute cross_fitness using LS for each monad pair  --- ({num_monads}^2)')
    #--------------------------------#
    if(MULTIPROCESSING is False): 
        for i in tqdm(range(0, num_monads)):
            for j in range(0, num_monads): 
                for h in range(0, num_levels):
                    trange_seq_X_j     =    utl.dcopy(monad_set_H_tmp[j][h].trange_seq_X)
                    seq_X_train_j      =    utl.dcopy(monad_set_H_tmp[j][h].seq_X_train)
                    monad_ij           =    utl.dcopy(monad_set_H_tmp[i][h]) 
                    monad_ij.update(trange_seq_X_j, seq_X_train_j, method='LS')
                    cross_fitness_Matrix[i][j]    +=    monad_ij.rmse
    #--------------------------------#
    if(MULTIPROCESSING is True): 
        queue = {} 
        for i in tqdm(range(0, num_monads)):
            queue[i] = mp.Queue()
            process  = mp.Process(target=_compute_cross_fitness_multi_processing, 
                                    args=(queue[i], monad_set_H_tmp, cross_fitness_Matrix[i], num_monads, num_levels, i))
            process.start()
        #--------------------------------#
        logging.warning("--- Multiprocessing --- gathering cross_fitness matrix")
        for i in tqdm(range(0, num_monads)):
            cross_fitness_Matrix[i] = queue[i].get()
    #--------------------------------#
    # print(cross_fitness_Matrix)
    return cross_fitness_Matrix
def _compute_cross_fitness_multi_processing(queue, monad_set_H_tmp, cross_fitness_Matrix_i, num_monads, num_levels, i):
    for j in range(0, num_monads): 
        for h in range(0, num_levels):
            trange_seq_X_j     =    monad_set_H_tmp[j][h].trange_seq_X
            seq_X_train_j      =    monad_set_H_tmp[j][h].seq_X_train 
            monad_ij           =    utl.dcopy(monad_set_H_tmp[i][h]) 
            monad_ij.update(trange_seq_X_j, seq_X_train_j, method='LS')
            cross_fitness_Matrix_i[j]    +=    monad_ij.rmse
    queue.put(cross_fitness_Matrix_i)

def _create_assign_Matrix(monad_assign, num_swarms):
    num_monads = len(monad_assign)  #FYI, here, num_swarms = np.max(monad_assign) + 1
    assign_Matrix    =  np.zeros((num_monads, num_swarms))  
    for i in range(0, num_monads):
        assign_Matrix[i][int(monad_assign[i])] += 1.0
    return assign_Matrix




def _find_cluster_km(cross_fitness_Matrix:np.ndarray, num_swarms:int, 
                     maxiter:int=MAXITER, maxfev:float=MAXFEV, 
                     queen_id_set_seed=[]):
    (num_monads, _) = np.shape(cross_fitness_Matrix) # cross_fitness_Matrix[num_monads x num_monads]
    #--------------------------------#
    # find queen monads: k-medoid clustering 
    #      given: cross_fitness_Matrix (num_monads^2)
    #             num_swarms (# of clusters)
    #             (optional) seed: randomseed vs. queen_id_set 
    #--------------------------------#
    # logging.warning(f'num_monads: {num_monads}, queen_id_set_seed: {queen_id_set_seed}')
    if(num_monads < num_swarms): logging.warning(f'num_monads: {num_monads} < num_swarms: {num_swarms}'); utl.myerror()
    #--------------------------------#
    # (0). choose init queen id set (medoids)
    if(queen_id_set_seed == []):
        if(USE_RANDOM_SEED): queen_id_set = utl.rand_ints_nodup(0, num_monads, size=num_swarms) # medoid id set (n_swarms), e.g., =[4, 18, 29, 10]
        else:                queen_id_set = _find_furthest_set(cross_fitness_Matrix, num_swarms)
    else:
        queen_id_set = queen_id_set_seed
    #logging.warning(f'init queen (seeds) {queen_id_set}')
    #--------------------------------#
    total_fitness    =   utl.INF; total_fitness_prev = -1
    #--------------------------------#
    for iter in range(0, maxiter):
        if(np.abs(total_fitness - total_fitness_prev) <= maxfev): break
        #--------------------------------#
        total_fitness_prev  =  total_fitness
        # (1). compute assignments
        (monad_assign, swarm_assign, _) = _compute_assignments(queen_id_set, cross_fitness_Matrix)
        # (2). choose new queens
        total_fitness = 0
        #--------------------------------#
        for j in range(0, num_swarms):
            swarm_assign_j    =   swarm_assign[j]
            fitness_sum_each  =   utl.INF * np.ones((num_monads))
            for i in swarm_assign_j:
                fitness_sum_ii  =  0
                for ii in swarm_assign_j:
                    fitness_sum_ii   +=  cross_fitness_Matrix[i][ii]
                fitness_sum_each[i]  =  fitness_sum_ii
            new_queen_id         =  np.argmin(fitness_sum_each)
            new_queen_fitness_j  =  fitness_sum_each[new_queen_id]
            total_fitness += new_queen_fitness_j
            # logging.warning('new_queen[swarm_%d]= monad_%d, cost=%f'%(j, new_queen_id, total_fitness))
            queen_id_set[j] = new_queen_id
        #--------------------------------#
        # logging.warning(f'--- Swarm clustering (iter = {iter}), queens: {queen_id_set}, total_fitness: {total_fitness:.4f}')
        #--------------------------------#
    logging.warning(f'it finds {num_swarms} queens: {queen_id_set}, total_fitness: {total_fitness:.4f}')
    return (queen_id_set, monad_assign, swarm_assign)


def _compute_assignments(queen_id_set, cross_fitness_Matrix):
    # given: queen_id_set and cross_fitness_Matrix
    # output: assignments/footprints for each monad/swarm
    # monad_assign: queen_id of each monad, e.g., monad_assign = [0,0,0,1,1,1,2,2,...]
    # swarm_assign: monad_id of each assigned swarm, e.g., swarm_assign = {0:[0,1,2], 1:[3,4,5], 2:[6]}
    total_fitness = 0
    (num_monads, _) = np.shape(cross_fitness_Matrix)
    num_swarms = len(queen_id_set)
    #--------------------------------#
    fitness_i        =  utl.INF * np.ones((num_swarms))
    monad_assign     =  -1 * np.ones((num_monads), dtype=int)
    swarm_assign     =  {}
    for i in range(0, num_swarms): swarm_assign[i]=[]
    #--------------------------------#
    # 1. assign all monads to swarms
    for i in range(0, num_monads):
        for j in range(0, num_swarms):
            queen_j        =  queen_id_set[j]
            fitness_i[j]   =  cross_fitness_Matrix[queen_j][i]
        assigned_j      =  np.argmin(fitness_i)
        monad_assign[i] =  assigned_j
        swarm_assign[assigned_j].append(i)
        total_fitness  +=  fitness_i[assigned_j]
    #--------------------------------#
    return (monad_assign, swarm_assign, total_fitness)


def _add_to_list(a, my_list, len_max):
    is_occupied = False
    if(a not in my_list and len(my_list) < len_max): my_list.append(a)
    if(len(my_list)>= len_max): is_occupied = True
    return is_occupied
def _find_furthest_set(cross_fitness_Matrix, num_swarms):
    A = utl.dcopy(cross_fitness_Matrix)
    queen_id_set = []; iter = 0
    #--------------------------------#
    while(len(queen_id_set)<=num_swarms or iter < utl.MAX_GUESS_ITER):
        iter += 1
        (i, j) = np.unravel_index(A.argmax(), A.shape)
        # logging.warning(f'{i,j}, val: {A[i,j]}')
        if(_add_to_list(i, queen_id_set, num_swarms)): break
        if(_add_to_list(j, queen_id_set, num_swarms)): break
        A[i,j] = 0
        #--------------------------------#
        for i in queen_id_set:
            j = np.argmax(A[i,])
            if(_add_to_list(j, queen_id_set, num_swarms)): break
            A[i,j] = 0
        #--------------------------------#
    #--------------------------------#
    return queen_id_set    



def _compute_regime_Matrix_incremental(regime_Matrix_ini:np.ndarray, swarm_Matrix:np.ndarray, regime_Matrix:np.ndarray, growth_rate:float):
    (len_seq, num_swarms) = np.shape(swarm_Matrix)
    # init conditions
    if(np.sum(np.isnan(regime_Matrix_ini))>0):
         regime_Matrix_ini = (1.0/num_swarms) * np.ones((np.shape(regime_Matrix_ini)))
    swarm_Matrix[np.isnan(swarm_Matrix)] = 0
    # compute regime_Matrix (t = 0)
    for i in range(0, num_swarms):
        regime_Matrix[0,i] = regime_Matrix_ini[i]
    # compute regime_Matrix (t > 0)
    for t in range(0,len_seq-1):
        for i in range(0, num_swarms):
            csum=0.0
            for j in range(0, num_swarms):
                csum += (swarm_Matrix[t,j]) * regime_Matrix[t,j]
            dP = growth_rate * (regime_Matrix[t,i]) *  (swarm_Matrix[t,i] - regime_Matrix[t,i]) 
            regime_Matrix[t+1,i] = regime_Matrix[t,i] + dP
    return regime_Matrix

def _compute_regime_Matrix_full(swarm_Matrix:np.ndarray, regime_Matrix:np.ndarray, growth_rate:float):
    (len_seq, num_swarms) = np.shape(swarm_Matrix)
    swarm_Matrix[np.isnan(swarm_Matrix)] = 0
    P_Matrix = np.zeros((len_seq, num_swarms))
    for i in range(0, num_swarms):
        P_Matrix[0,i] = 1.0/num_swarms
    for t in range(0,len_seq-1):
        for i in range(0, num_swarms):
            csum=0.0
            for j in range(0, num_swarms):
                csum += (swarm_Matrix[t,j]) * P_Matrix[t,j]
            dP = growth_rate * (P_Matrix[t,i]) *  (swarm_Matrix[t,i] - P_Matrix[t,i]) 
            P_Matrix[t+1,i] = P_Matrix[t,i] + dP
    regime_Matrix = P_Matrix
    return regime_Matrix



def _compute_swarm_Matrix(fitness_Matrix:np.ndarray, assign_Matrix:np.ndarray):
    # compute swarm_Matrix using fitness_Matrix & assign_Matrix
    # i.e., swarm_C = fitness_C * assign_Matrix (Z = F x A)
    # - compute swarm_Matrix (len_seq_X x num_swarms) 
    # - fitness_Matrix (len_seq_X x num_monads) 
    # - assign_Matrix (num_monads x num_swarms)
    swarm_Matrix = np.dot(fitness_Matrix, assign_Matrix) + utl.ZERO
    swarm_Matrix[swarm_Matrix>1.0]=1.0 # normalize
    return swarm_Matrix










# #--------------------------------#
# #
# # UNUSED
# #
# #--------------------------------#
# SEGMENTATION_DEPTH = 3
# SEGMENTATION_REMOVE_OVERLAP = False #  remove overlapping monad in finding queens
# SEGMENTATION_REMOVE_SIZE = 2


# #--------------------------------#
# # (B) _find_swarms_and_queens_td (topdown-splitting algorithm) - UNUSED
# #--------------------------------#
# def _find_swarms_and_queens_td(monad_set_H:dict): 
#     # (a) compute cross_fitness_Matrix using monad_set
#     cross_fitness_Matrix = _compute_cross_fitness_Matrix(monad_set_H) 
#     # (b)find cluster using cross_fitness_Matrix
#     (queen_id_set, monad_assign, swarm_assign) = _find_cluster_td(monad_set_H, cross_fitness_Matrix)
#     # (c) compute assign_Matrix
#     num_swarms = len(queen_id_set) # i.e., = np.max(monad_assign) + 1 
#     assign_Matrix =  _create_assign_Matrix(monad_assign, num_swarms)
#     return (queen_id_set, assign_Matrix, num_swarms)



# #--------------------------------#
# # [B]. find queen monads: clustering - greedy algorithm (UNUSED)
# #--------------------------------#
# def _find_cluster_td(monad_set_H:dict, cross_fitness_Matrix:np.ndarray): 
#     # (num_monads, _) = np.shape(cross_fitness_Matrix) # cross_fitness_Matrix[num_monads x num_monads]
#     #--------------------------------#
#     # (1) find first (one) queen (num_swarms=1)
#     #--------------------------------#
#     (queen_id_set_cb, _, _) = _find_cluster_km(cross_fitness_Matrix, num_swarms=1)
#     (monad_assign_cb, swarm_assign_cb, total_fitness_cb) = _compute_assignments(queen_id_set_cb, cross_fitness_Matrix)
#     #--------------------------------#
#     # (2) find queens (split queen for each iteration, greedy algorithm)
#     #--------------------------------#
#     iter = 0
#     for iter in range(0, SEGMENTATION_DEPTH):
#         #--------------------------------#
#         # split clusters (for each queen candidate in queen_id_set_cb)
#         #--------------------------------#
#         queen_id_set_tmp = []
#         for i_queen in range(len(queen_id_set_cb)):
#             (queen_id_set) = _split_cluster_i_queen(cross_fitness_Matrix, queen_id_set_cb, i_queen)
#             queen_id_set_tmp.extend(queen_id_set) 
#             logging.warning(f'=== split swarm and find two new queens ({i_queen})=== :  {queen_id_set_cb[i_queen]} => {queen_id_set}')
#         queen_id_set_cb = queen_id_set_tmp
#         #--------------------------------#
#         # Option (a) cluster-cleansing (remove too small cluster)
#         #--------------------------------#
#         #--------------------------------#
#         if(SEGMENTATION_REMOVE_SIZE >= 1):
#             (monad_assign_cb, swarm_assign_cb, total_fitness_cb) = _compute_assignments(queen_id_set_cb, cross_fitness_Matrix)
#             queen_id_set_tmp_a = []; num_swarms_cb = len(queen_id_set_cb)
#             for i_queen in range(num_swarms_cb):
#                 num_assigned_monads = len(swarm_assign_cb[i_queen])
#                 if(num_assigned_monads >= SEGMENTATION_REMOVE_SIZE): queen_id_set_tmp_a.append(queen_id_set_cb[i_queen])
#             queen_id_set_cb = queen_id_set_tmp_a
#         #--------------------------------#
#         # Option (b) cluster-cleansing (remove overlaped queens)
#         #--------------------------------#
#         if(SEGMENTATION_REMOVE_OVERLAP):
#             (monad_assign_cb, swarm_assign_cb, total_fitness_cb) = _compute_assignments(queen_id_set_cb, cross_fitness_Matrix)
#             num_swarms_cb = len(queen_id_set_cb)
#             for iter_ovl in range(0, num_swarms_cb):
#                 (most_overlapped_queen_id, len_overlap) = _check_max_len_overlap(monad_set_H, queen_id_set_cb)
#                 if(len_overlap > 0): queen_id_set_cb.remove(most_overlapped_queen_id)
#         #--------------------------------#
#         logging.warning(f'======== iter ======== : {iter}, [num_swarms: {len(queen_id_set_cb)}], queen_id_set_cb: {queen_id_set_cb} total_cost: ({total_fitness_cb})')
#     #--------------------------------#
#     # (3) sort queen id set, and compute assignments
#     #--------------------------------#
#     queen_id_set_cb.sort() # sort queen_id_set_cb
#     # (queen_id_set_cb, _, _) = _find_cluster_km(cross_fitness_Matrix, num_swarms=len(queen_id_set_cb), queen_id_set_seed=queen_id_set_cb)
#     (monad_assign_cb, swarm_assign_cb, total_fitness_cb) = _compute_assignments(queen_id_set_cb, cross_fitness_Matrix)
#     logging.warning(f'it finds queens: {queen_id_set_cb}')  
#     for swarms in swarm_assign_cb: logging.warning(f'{swarms} ({queen_id_set_cb[swarms]}) : {swarm_assign_cb[swarms]}')
#     #--------------------------------#
#     # (4) return queen_id_set and its assignment
#     #--------------------------------#
#     return (queen_id_set_cb, monad_assign_cb, swarm_assign_cb)

# def _split_cluster_i_queen(cross_fitness_Matrix:np.ndarray, queen_id_set:list, i_queen:int): #monad_subset_list:list):
#     (monad_assign_cb, swarm_assign_cb, total_fitness_cb) = _compute_assignments(queen_id_set, cross_fitness_Matrix)
#     monad_subset_for_i_queen = swarm_assign_cb[i_queen]
#     # split cluster into two new clusters, and return their queens
#     (num_monad, _) = np.shape(cross_fitness_Matrix)
#     monad_list_not_exists=[]
#     cross_fitness_Matrix_small = utl.dcopy(cross_fitness_Matrix)
#     # (a) create monad not exist list
#     for idx_monad in range(0, num_monad):
#         if( (idx_monad in monad_subset_for_i_queen) is not True):
#             monad_list_not_exists.append(idx_monad)
#     # logging.warning(f'monad_list: {monad_subset_list}')
#     # logging.warning(f'monad_list_not_exists: {monad_list_not_exists}')
#     # (b) create subset of cross_fitness 
#     cross_fitness_Matrix_small = np.delete(cross_fitness_Matrix_small, monad_list_not_exists, axis=0)
#     cross_fitness_Matrix_small = np.delete(cross_fitness_Matrix_small, monad_list_not_exists, axis=1)
#     # if too small subset, then, do not split 
#     (num_monad_small, _) = np.shape(cross_fitness_Matrix_small)
#     if(num_monad_small <= 2): return queen_id_set # if, current subset is too small, just return 
#     # (c) find two queens using subset
#     (queen_id_set_small, _, _) = _find_cluster_km(cross_fitness_Matrix_small, num_swarms=2)
#     # (d) reconstruct queen_id_set using queen_id_set_small
#     queen_id_set = []
#     for queen_id in queen_id_set_small:
#         queen_id_set.append(monad_subset_for_i_queen[queen_id])
#     # logging.warning(f'split into queen_id_set (reconstructed) : {queen_id_set}')
#     # (e) return two new queens
#     return queen_id_set 

# def _overlapped_length(range_a:range, range_b:range):
#     # given two ranges, return overlap-length
#     # (1) check size (small/large)
#     if(range_a[0] <= range_b[0]):
#         range_small = range_a; range_large=range_b
#     else:
#         range_small = range_b; range_large=range_a
#     # (2) check start-end positions
#     small_st = range_small[0]; small_ed = range_small[-1]+1
#     large_st = range_large[0]; large_ed = range_large[-1]+1
#     #print(f'--- small:{small_st}:{small_ed}, large:{large_st}:{large_ed}')
#     if(small_ed < large_st):
#         len_overlap = 0 # if not-overlapped, len_overlap = 0
#     else:
#         len_overlap = small_ed - large_st # overlapped length
#     return len_overlap 

# def _check_max_len_overlap(monad_set_H:dict, Stack_queen_id_set:list):
#     level = 0 # check monad at 1st level
#     overlapped_set = []
#     for queen_id_i in Stack_queen_id_set:
#         len_overlap_sum = 0
#         for queen_id_j in Stack_queen_id_set:
#             if(queen_id_i == queen_id_j or monad_set_H[queen_id_i][level].name != monad_set_H[queen_id_j][level].name): continue # ignore same monad, or, different named monad
#             len_overlap = _overlapped_length(monad_set_H[queen_id_i][level].trange_seq_X, monad_set_H[queen_id_j][level].trange_seq_X)
#             len_overlap_sum += len_overlap
#             #logging.warning(f'{monad_set[queen_id_i].trange_seq_X, monad_set[queen_id_j].trange_seq_X}, overlap: {len_overlap}')
#         overlapped_set.append(len_overlap_sum)
#         #logging.warning(f'--- {queen_id_i}, ({monad_set[queen_id_i].name}){monad_set[queen_id_i].trange_seq_X}, overlap: {len_overlap_sum} (len_monad:{len(monad_set[queen_id_i].trange_seq_X)})')
#     i_remove_queen   =  np.argmax(overlapped_set) # i_remove_queen: queen of most overlapped swarm
#     len_overlap      =  overlapped_set[i_remove_queen]
#     most_overlapped_queen_id  =  Stack_queen_id_set[i_remove_queen]
#     return (most_overlapped_queen_id, len_overlap)

