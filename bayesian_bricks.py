import pomcp_util
import partscan


import pandas as pd

from pomcp import POMCP
from util import scan_to_detections

import belief 
import random

STOP_CONF = 0.85


def observed_pieces(detections):
    """One (part, color) per physical piece: its most likely match."""
    return tuple(sorted((max(d, key=lambda a: a["weight"])["key"] for d in detections), key=str))


def propose(current, seen, leaders, num_sets, per_source=200):
    """New candidates: sets matching this image or all images, also swapped into leaders."""
    pool = []
    for detections in (current, seen):
        likely, _ = belief.belief(detections, per_source)
        pool += [s for s in likely if s in pomcp_util.inventory_by_set]
    pool = list(dict.fromkeys(pool))
    if num_sets == 1:
        return [(s,) for s in pool]
    extra = [tuple(random.sample(pool, num_sets)) for _ in range(300)]
    # Keep a leading combination but replace one of its sets with a newcomer
    for state in leaders[:20]:
        for slot in range(num_sets):
            for new in random.sample(pool, min(15, len(pool))):
                if new not in state:
                    extra.append(state[:slot] + (new,) + state[slot + 1:])
    return extra


def main():
    try:
        num_sets = int(input("How many sets are we searching for? (Please input an integer) "))
    except:
        print("That's not an integer, dumbass :P")
        return

    actions = pd.read_csv("./data/A.csv")
    action_inputs = list(actions["action"])

    
    sets = []

    pomcp = POMCP(A = action_inputs, 
                  I = pomcp_util.I,
                  G = pomcp_util.G,
                  num_sets= num_sets)
    h = ()
    seen = []  # detections from every image so far
    next_action = 'a_random_sample'  # assumed for the first photo
    while len(sets) < num_sets:
        # upload image, conv to detection
        image_path = input("Please upload your next image and drag the link: ")

        if not image_path:
            image_path = "/Users/angelasifuentes/Downloads/Final Project/Test Images/small.jpg"

        try:
            result=partscan.find_parts_from_image(image_path)

        except Exception as exc:
            breakpoint()
            print(f'Scan failed for {image_path}: {exc}')
            continue

        image_observations=scan_to_detections(result)
        
        print(f'{image_path}: {len(result.get("detected_pieces",[]))} raw detections, {len(image_observations)} mapped observations')

        if not image_observations:
            print('No mapped part observations. Check image decoding, scan output, and part-ID mappings.')
            continue
        
        seen += image_observations
        extra = propose(image_observations, seen, pomcp.candidates.get(h, []), num_sets)
        h = pomcp.update_belief(h, next_action, observed_pieces(image_observations),
                                pomcp_util.log_likelihood, extra=extra)

        # Confidence combines every image so far, not just this one
        top = pomcp.set_confidence(h, pomcp_util.log_likelihood)[:num_sets]
        sets_i_think_i_have = [set_id for set_id, _ in top]
        for set_id, c in top:
            print(set_id, round(c, 3))
        sets = [set_id for set_id, c in top if c > STOP_CONF]

        if len(sets) >= num_sets:
            print(f"Found: {sets}")
            break

        # get pomcp to tell me what to do
        next_action = pomcp.search(h)
        if next_action == "a_stop":
            print(f"Best guess: {sets_i_think_i_have}")
            break

        print(f"Operation successful, dumbass. Take this action [{next_action}] and upload another image.")
    


    


if __name__ == "__main__":
    main()
