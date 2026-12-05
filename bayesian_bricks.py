import pomcp_util
import partscan


import pandas as pd

from pomcp import POMCP
from util import scan_to_detections, get_pieces

import belief 

STOP_CONF = 0.85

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
    counter = 0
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

        if counter != 0:
            h = pomcp.update_belief(h, next_action, get_pieces(image_observations))
   
        if not image_observations:
            print('No mapped part observations. Check image decoding, scan output, and part-ID mappings.')
            continue
        
        # get pomcp to tell me what to do
        next_action = pomcp.search(h)

        sets_i_think_i_have, conf = belief.belief(image_observations, num_sets)

        for i in range(len(sets_i_think_i_have)):
            if conf[i] > STOP_CONF:
                sets.append(sets_i_think_i_have[i])

        print(f"Operation successful, dumbass. Take this action [{next_action}] and upload another image.")
        counter += 1
    


    


if __name__ == "__main__":
    main()
