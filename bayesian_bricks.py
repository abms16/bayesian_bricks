import random
from itertools import combinations
from math import comb

import pomcp_util
import partscan
from pomcp import POMCP
from PolicyRolloutandObsMod import ACTIONS, ACTION_NAMES, category_by_part
from util import scan_to_detections

import pandas as pd

import belief 

STOP_CONF = 0.6
MAX_LOOPS = 10
EXTRA_SHOWN = 5  # runner-up sets printed after the requested ones


def describe_action(action):
    """Return a readable action label using the action catalog."""
    matches = ACTIONS.loc[ACTIONS["action"] == action]
    if matches.empty:
        return action

    details = matches.iloc[0]
    action_type = details["action_type"]
    if action_type in ("color", "category"):
        return (f"{action_type.title()} sample: {details['name']} "
                f"(ID {int(details['id'])}, rank {int(details['rank'])})")
    return str(details["name"])


def make_action_evidence(requested_action, detections):
    """Weight each crop's hypotheses by whether they fit the requested action."""
    matches = ACTIONS.loc[ACTIONS["action"] == requested_action]
    details = matches.iloc[0] if not matches.empty else None
    action_type = details["action_type"] if details is not None else None
    target_id = int(details["id"]) if action_type in ("color", "category") else None
    evidence = []
    expected_matches = 0.0

    for detection in detections:
        if not detection:
            evidence.append(())
            continue
        weights = [max(float(candidate.get("weight") or 0), 0.0)
                   for candidate in detection]
        total_weight = sum(weights)
        if not total_weight:
            weights = [1 / len(detection)] * len(detection)
        else:
            weights = [weight / total_weight for weight in weights]

        crop_evidence = []
        for candidate, weight in zip(detection, weights):
            part, color = candidate["key"]
            matches_action = False
            if action_type == "random_sample":
                source_action = "a_random_sample"
            elif action_type == "color":
                matches_action = color == target_id
                source_action = requested_action if matches_action else None
            elif action_type == "category":
                try:
                    part_category = int(category_by_part.get(part, -1))
                except (TypeError, ValueError):
                    part_category = -1
                matches_action = part_category == target_id
                source_action = requested_action if matches_action else None
            else:
                matches_action = False
                source_action = None

            if matches_action:
                expected_matches += weight
            crop_evidence.append((part, color, weight, source_action))
        evidence.append(tuple(crop_evidence))

    return tuple(evidence), expected_matches


def propose(current, seen, leaders, num_sets, per_source=600):
    """Propose distinct states for any requested number of sets."""
    if num_sets < 1:
        raise ValueError("num_sets must be positive.")

    likely_seen, _ = belief.belief(seen, per_source)
    likely_current, _ = belief.belief(current, per_source)
    pool = list(dict.fromkeys(
        s for s in likely_seen + likely_current if s in pomcp_util.inventory_by_set
    ))
    if len(pool) < num_sets:
        return []
    if num_sets == 1:
        return [(s,) for s in pool]

    states = []
    seen_states = set()

    def add_state(state):
        state = tuple(sorted(state))
        if len(set(state)) == num_sets and state not in seen_states:
            seen_states.add(state)
            states.append(state)

    structured_size = min(len(pool), max(60, num_sets))
    while comb(structured_size, num_sets) > 2_000 and structured_size > num_sets:
        structured_size -= 1
    for state in combinations(pool[:structured_size], num_sets):
        add_state(state)

    for anchor in pool[:min(5, len(pool))]:
        others = [candidate for candidate in pool if candidate != anchor]
        partner_count = comb(len(others), num_sets - 1)
        if partner_count <= per_source:
            partner_sets = combinations(others, num_sets - 1)
        else:
            partner_sets = (
                random.sample(others, num_sets - 1) for _ in range(60)
            )
        for partners in partner_sets:
            add_state((anchor, *partners))

    for _ in range(300):
        add_state(random.sample(pool, num_sets))

    for state in leaders[:20]:
        for slot in range(num_sets):
            for new in random.sample(pool, min(15, len(pool))):
                if new not in state:
                    add_state(state[:slot] + (new,) + state[slot + 1:])
    return states


def print_results(ranked, num_sets, sets_csv, print_alt = True):
    """Print the num_sets leading sets, a divider, then the runners-up."""
    def line(set_id, c):
        print(f"Set ID, Name: {set_id}, {sets_csv.loc[set_id, "name"]} | Heuristic Confidence {round(c, 3)} | ", sets_csv.loc[set_id, "img_url"])

    print(f"Top Candidates for {num_sets} sets:")
    for set_id, c in ranked[:num_sets]:
        line(set_id, c)
    print("----")
    if print_alt:
        print("Next Best Alternates:")
        for set_id, c in ranked[num_sets:num_sets + EXTRA_SHOWN]:
            line(set_id, c)
        print("----")


def main():
    sets_csv = pd.read_csv("./data/sets.csv", index_col = 0)
    while True:
        try:
            num_sets = int(input("How many sets are we searching for? Note that more sets may require more pictures to upload before completion. "))
        except ValueError:
            print("Enter a positive integer.")
            continue
        if num_sets > 0:
            if num_sets > len(pomcp_util.SETS):
                print(f"Only {len(pomcp_util.SETS)} sets are available.")
                continue
            break
        print("Enter a positive integer.")

    sets = []

    pomcp = POMCP(A=ACTION_NAMES,
                  I = pomcp_util.I,
                  G = pomcp_util.G,
                  num_sets= num_sets)
    h = ()
    seen = []  # detections from every image so far
    next_action = 'a_random_sample'  # assumed for the first photo
    counter = 1
    while len(sets) < num_sets:
        print(f"Image {counter} of {MAX_LOOPS} ~~~~~~~~~~~~~~~~~~~~~~~~~")
        print(f"Grab a handful of [{describe_action(next_action)}] pieces. If you can't find enough, fill in with any other pieces.")

        # upload image, conv to detection
        image_path = input("Enter the image path (or drag the image into this prompt): ")
        if not image_path.strip():
            print("No image path provided; try again.")
            continue

        try:
            result=partscan.find_parts_from_image(image_path)

        except Exception as exc:
            print(f'Scan failed for {image_path}: {exc}')
            continue

        image_observations=scan_to_detections(result)
        
        print(f'{image_path}: {len(result.get("detected_pieces",[]))} raw detections, {len(image_observations)} mapped observations')

        if not image_observations:
            print('No mapped part observations. Check image decoding, scan output, and part-ID mappings.')
            continue

        evidence, expected_matches = make_action_evidence(next_action, image_observations)
        if next_action != "a_random_sample":
            print(
                f"Estimated requested-feature matches: {expected_matches:.1f}/"
                f"{len(image_observations)} mapped piece crops."
            )
        
        seen += image_observations
        extra = propose(image_observations, seen, pomcp.candidates.get(h, []), num_sets)
        h = pomcp.update_belief(h, pomcp_util.MIXED_EVIDENCE_ACTION, evidence,
                                pomcp_util.log_likelihood, extra=extra)

        

        # Confidence combines every image so far, not just this one
        ranked = pomcp.set_confidence(h, pomcp_util.log_likelihood)
        print_results(ranked, num_sets, sets_csv)
        top = ranked[:num_sets]  # runners-up never count toward stopping
        sets = [set_id for set_id, c in top if c > STOP_CONF]

        if len(sets) >= num_sets:
            print(f"Bayesian Bricks Converged >:). Sets Found: {sets}")
            break

        if counter >= MAX_LOOPS:
            print("Maximum Files Uploaded. This is what we found.")
            print(f"Final Recommendation:")
            print_results(ranked, num_sets, sets_csv, print_alt = False)
            break
        counter += 1

        # get pomcp to tell me what to do
        next_action = pomcp.search(h)
        if next_action == "a_stop":
            next_action = 'a_random_sample'
            print("Planner recommends stopping; continuing with a random sample.")
            continue


if __name__ == "__main__":
    main()
