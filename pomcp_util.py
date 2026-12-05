import pandas as pd
import numpy as np

from util import uniqueSets
from PolicyRolloutandObsMod import state_conditioned_observation_model,  update_collection_belief

# return state from initial uniform distribution
def I(num_sets):
    df = pd.read_csv("./data/parts_inv_sets.csv")
    sets = list(uniqueSets(df))

    return np.random.choice(sets, num_sets, replace = False)

def reward(confidence):
    reward = 0
    for i in range(len(confidence)):
        if confidence[i] > 0.8:
            reward += 100

    return reward


def G(state, action, numSets):
    if action == "a_stop":
        return None, None, 0

    o = state_conditioned_observation_model(state, action)
    sp, confidence = update_collection_belief(o, numSets)
    r = reward(confidence)

    return sp, o, r