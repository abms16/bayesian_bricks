import copy
import math

import numpy as np
import pandas as pd

from tqdm import trange
from collections import defaultdict
from util import instantiate_sets_by_part_color, to_parts_list

TOTAL_INVENTORY_SETS = len(pd.read_csv("./data/inventories.csv"))

SETS_BY_PART_COLOR = instantiate_sets_by_part_color()
SET_COV = 0.5

def setParts(df):
    df_dict = df.to_dict()

    setTracker = {}

    for i in trange(len(df_dict["set_num"])):
        set_num = df_dict["set_num"][i]
        part_num = df_dict["part_num"][i]
        color_id = df_dict["color_id"][i]
        quantity = df_dict["quantity"][i]
        is_spare = df_dict["is_spare"][i]

        if is_spare:
            continue

        
        if set_num not in setTracker.keys():
            setTracker[set_num] = {}

        setTracker[set_num][(part_num, color_id)] = quantity

    return setTracker

def init_set_tracker():
    df = pd.read_csv("./data/parts_inv_sets.csv", index_col = 0)
    allSets = setParts(df)
    return allSets


SET_TRACKER = init_set_tracker()




# MAIN BELIEF FUNCTION

def belief(detected_list, num_sets, setTracker = SET_TRACKER):
    parts_list = to_parts_list(detected_list)
    
    set_percentages = setPercentage(setTracker, parts_list)
    crop_supports = pieceRarity(detected_list)

    scores = pd.DataFrame(set_percentages)
    scores["crop_support"] = 0

    for sid in crop_supports.keys():
        scores.loc[sid, "crop_support"] = crop_supports[sid]

    scores["scores"] = (SET_COV * scores["percent"]) + ((1 - SET_COV) * scores["crop_support"])
    scores = scores.sort_values("scores")
    
    return list(scores.iloc[0:num_sets,0]), list(scores.iloc[0:num_sets, 3])

# HELPER FUNCTIONS
# gets all parts, color_id for all sets



# how much of each set you have

def setPercentage(setTracker, parts_list):
    setTracker_dict = copy.deepcopy(setTracker)

    setPercentages = {"sets": [], "percent" : []}

    for set_ in setTracker_dict.keys():
        setPercentages["sets"].append(set_)
        total_parts = np.sum(list(setTracker_dict[set_].values()))

        for part in parts_list:
            if any(part[i] is None for i in range(len(part))):
                continue
            if part not in setTracker_dict[set_].keys():
                continue

            if setTracker_dict[set_][part] >= parts_list[part]:
                setTracker_dict[set_][part] -= parts_list[part]
                
            else:
                setTracker_dict[set_][part] = 0

        

        parts_left = np.sum(list(setTracker_dict[set_].values()))
        percentage = (total_parts - parts_left) / total_parts

        setPercentages["percent"].append(percentage)

    return setPercentages

def pieceRarity(detected_list):
    if not detected_list:
        return dict()
    for piece in detected_list:
        alternatives_with_sets=[]

        if type(piece) == tuple:
            part,color = piece
            matched = (set().union(*(v for (p,_),v in SETS_BY_PART_COLOR.items() if p==part))
                                if color is None else SETS_BY_PART_COLOR.get((part,int(color)),set()))

            if not matched: continue 
            
            rarity=math.log((TOTAL_INVENTORY_SETS+1)/(len(matched)+1))
            alternatives_with_sets.append((max(rarity,0.05),matched))

        else:
            for alt in piece:
                part,color=alt['key']
                matched = (set().union(*(v for (p,_),v in SETS_BY_PART_COLOR.items() if p==part))
                                    if color is None else SETS_BY_PART_COLOR.get((part,int(color)),set()))

                if not matched: continue 
                
                rarity=math.log((TOTAL_INVENTORY_SETS+1)/(len(matched)+1))
                alternatives_with_sets.append((alt['weight']*max(rarity,0.05),matched))

        total_weight=sum(weight for weight,_ in alternatives_with_sets)

        if total_weight:
            crop_support=defaultdict(float)
            for weight,matched in alternatives_with_sets:
                contribution=weight/total_weight
                for sid in matched:
                    crop_support[sid]+=contribution


    return dict(crop_support)



