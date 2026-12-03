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

# MAIN BELIEF FUNCTION

def belief(sets_by_part_color, allSets, detected_list):
    parts_list = to_parts_list(detected_list)
    
    set_percentages = setPercentage(allSets, parts_list)
    crop_supports = pieceRarity(sets_by_part_color, detected_list)

    scores = pd.DataFrame(set_percentages)
    scores["crop_support"] = 0

    for sid in crop_supports.keys():
        scores.loc[sid, "crop_support"] = crop_supports[sid]

    scores["scores"] = (SET_COV * scores["percent"]) + ((1 - SET_COV) * scores["crop_support"])
    scores = scores.sort_values("scores")
    
    return scores.iloc[0,0]

# HELPER FUNCTIONS
# gets all unique sets
def uniqueSets(df):
    return df["set_num"].unique()

# gets all parts, color_id for all sets
def setParts(df):
    df_dict = df.to_dict()

    allSets = {}

    for i in trange(len(df_dict["set_num"])):
        set_num = df_dict["set_num"][i]
        part_num = df_dict["part_num"][i]
        color_id = df_dict["color_id"][i]
        quantity = df_dict["quantity"][i]
        is_spare = df_dict["is_spare"][i]

        if is_spare:
            continue

        
        if set_num not in allSets.keys():
            allSets[set_num] = {}

        allSets[set_num][(part_num, color_id)] = quantity

    return allSets


# how much of each set you have

def setPercentage(allSets, parts_list):
    allSets_dict = copy.deepcopy(allSets)

    setPercentages = {"sets": [], "percent" : []}

    for set_ in allSets_dict.keys():
        setPercentages["sets"].append(set_)
        total_parts = np.sum(list(allSets_dict[set_].values()))

        for part in parts_list:
            if any(part[i] is None for i in range(len(part))):
                continue
            if part not in allSets_dict[set_].keys():
                continue

            if allSets_dict[set_][part] >= parts_list[part]:
                allSets_dict[set_][part] -= parts_list[part]
                
            else:
                allSets_dict[set_][part] = 0

        

        parts_left = np.sum(list(allSets_dict[set_].values()))
        percentage = (total_parts - parts_left) / total_parts

        setPercentages["percent"].append(percentage)

    return setPercentages

def pieceRarity(sets_by_part_color, detected_list):
    for piece in detected_list:
        alternatives_with_sets=[]
        for alt in piece:
            part,color=alt['key']
            matched = (set().union(*(v for (p,_),v in sets_by_part_color.items() if p==part))
                                if color is None else sets_by_part_color.get((part,int(color)),set()))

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


