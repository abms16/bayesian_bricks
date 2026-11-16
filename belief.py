import copy

import pandas as pd
import numpy as np

from tqdm import trange

# MAIN BELIEF FUNCTION

def belief(df, parts_list):
    allSets = df["set_num"].unique()
    percentages = []
    n = 100
    for i in trange(n):
        set_ = allSets[i]
        percentages.append(setPercentage(df, set_, parts_list))

    set_df = pd.DataFrame({"set_num": allSets[0:n], "percentage": percentages}).sort_values("percentage", ascending = False)

    set_num, percent = set_df.iloc[0]
    return set_num, percent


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
    percentages = {"sets": [], "percent" : []}

    for set_ in allSets_dict.keys():
        percentages["sets"].append(set_)
        total_parts = np.sum(list(allSets_dict[set_].values()))

        for part in parts_list:
            if part not in allSets_dict[set_].keys():
                continue
            
            if allSets_dict[set_][part] >= parts_list[part]:
                allSets_dict[set_][part] -= parts_list[part]
            else:
                allSets_dict[set_][part] = 0

        

        parts_left = np.sum(list(allSets_dict[set_].values()))
        percentage = (total_parts - parts_left) / total_parts

        percentages["percent"].append(percentage)

    return percentages

