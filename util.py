import pandas as pd
import numpy as np

import partscan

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

        if type(detections) == tuple:
            if detections[i] not in parts_list:
                parts_list[detections[i]] = 0
            parts_list[detections[i]] += 1
            continue

        for j in range(len(detections[i])):
            weights.append(detections[i][j]["weight"])
            keys.append(detections[i][j]["key"])

        top_weight = np.max(weights)

        # if top_weight < MIN_PIECE_CONF:
        #     continue

        top_weight_idx = np.argmax(weights)
        key = keys[top_weight_idx]

        if key not in parts_list.keys():
            parts_list[key] = 0
        parts_list[key] += top_weight

    return parts_list

def get_pieces(detections):
    # converting to parts list
    parts_list = []

    for i in range(len(detections)):

        for j in range(len(detections[i])):
            
            parts_list.append(detections[i][j]["key"])


    return tuple(parts_list)


# gets all unique sets
def uniqueSets(df):
    return df["set_num"].unique()

def scan_to_detections(scan_output,max_parts=3,max_colors=1,min_color_confidence=0.50):
    detections=[]
    for crop_index,piece in enumerate(scan_output.get('detected_pieces',[]),start=1):
        rec=piece.get('recognition',{})
        mapped=[]
        for candidate in rec.get('part_candidates',[]):
            part_num=candidate.get('rebrickable_part_num')
            if not part_num and candidate.get('brickognize_id'):
                part_num=partscan._rebrickable_part_num(str(candidate['brickognize_id']))
            if part_num:
                mapped.append((str(part_num),float(candidate.get('confidence') or 0),candidate.get('name')))
        mapped=sorted(mapped,key=lambda x:x[1],reverse=True)[:max_parts]
        colors=[(int(x['rebrickable_color_id']),float(x.get('confidence') or 0),x.get('name'))
                for x in rec.get('color_candidates',[])
                if x.get('rebrickable_color_id') is not None
                and float(x.get('confidence') or 0)>=min_color_confidence]
        colors=sorted(colors,key=lambda x:x[1],reverse=True)[:max_colors]
        if not colors: colors=[(None,1.0,'unknown')]
        alternatives=[]
        for part,pc,name in mapped:
            for color,cc,color_name in colors:
                alternatives.append({'key':(part,color),'weight':pc*cc,'part_name':name,'color_name':color_name})
        z=sum(a['weight'] for a in alternatives)
        if z:
            for a in alternatives: a['weight']/=z
        elif alternatives:
            for a in alternatives: a['weight']=1/len(alternatives)
        if alternatives:
            detections.append(alternatives)
    return detections