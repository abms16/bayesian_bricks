import pandas as pd
import numpy as np

MIN_PIECE_CONF = 0.5

def instantiate_sets_by_part_color():
    sets_by_part_color = pd.read_csv("./data/parts_inv_sets.csv")
    sets_by_part_color = sets_by_part_color.drop(["inventory_id", "quantity", "is_spare", "img_url"], axis = 1)
    sets_by_part_color_dict = {}
    part_nums = list(sets_by_part_color["part_num"])
    color_ids = list(sets_by_part_color["color_id"])
    set_nums = list(sets_by_part_color["set_num"])

    for i in range(len(sets_by_part_color)):
        part_num = part_nums[i]
        color_id = color_ids[i]
        set_num = set_nums[i]

        key = (part_num, color_id)
        if key not in sets_by_part_color_dict.keys():
            sets_by_part_color_dict[key] = set()
        sets_by_part_color_dict[key].add(set_num)

    return sets_by_part_color_dict

def to_parts_list(detections):
    # converting to parts list
    parts_list = {}

    for i in range(len(detections)):
        weights = []
        keys = []
        print(detections[i])
        for j in range(len(detections[i])):
            weights.append(detections[i][j]["weight"])
            keys.append(detections[i][j]["key"])

        top_weight = np.max(weights)

        if top_weight < MIN_PIECE_CONF:
            continue

        top_weight_idx = np.argmax(weights)
        key = keys[top_weight_idx]
        parts_list[key] = top_weight

    return parts_list

# gets all unique sets
def uniqueSets(df):
    return df["set_num"].unique()
