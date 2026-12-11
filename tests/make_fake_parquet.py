"""
Builds a SMALL FAKE parquet with the same shape as PANORAMA PAR4PC.
Only for checking the code runs. Never report numbers from this data.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

TOPICS = [
    ("water bottle", "a bottle that measures liquid intake with a flow sensor and vibrates to remind the user to drink"),
    ("battery cooling", "a battery pack cooled by liquid channels between cells with a pump controlled by temperature sensors"),
    ("drone delivery", "an unmanned aerial vehicle that lowers a parcel by a tether and releases it at the delivery point"),
    ("smart lock", "a door lock that opens when a paired phone is detected via bluetooth near the door"),
    ("solar tracker", "a solar panel mount that rotates using a motor to follow the sun based on light sensors"),
    ("hearing aid", "an ear device that filters background noise using a directional microphone array"),
    ("plant watering", "a soil moisture sensor that triggers a valve to water plants automatically"),
    ("bike light", "a bicycle lamp powered by a hub dynamo that stays lit when the bike stops using a capacitor"),
    ("coffee machine", "a brewer that grinds beans and adjusts water temperature based on bean type read from a code"),
    ("parking sensor", "an ultrasonic sensor on a car bumper that beeps faster as an obstacle gets closer"),
]
FILLER = ["housing", "controller", "module", "signal", "user", "device", "unit", "surface", "member", "circuit"]


def doc(topic, desc, variant):
    words = desc.split()
    random.shuffle(FILLER)
    text = " ".join(words) + " " + " ".join(FILLER[:4]) + f" variant {variant}"
    return {"title": f"{topic.title()} system {variant}", "abstract": text,
            "claims": [f"1. A system comprising {text}."], "patent_id": f"US{random.randint(10**7, 10**8)}"}


def main(out):
    random.seed(0)
    rows = []
    for app in range(30):
        topic, desc = TOPICS[app % len(TOPICS)]
        options, gold = {}, []
        for i, letter in enumerate("ABCDEFGH"):
            if i < 2:
                options[letter] = doc(topic, desc, f"{app}-{i}")
                gold.append(letter)
            else:
                t2, d2 = random.choice([t for t in TOPICS if t[0] != topic])
                options[letter] = doc(t2, d2, f"{app}-{i}")
        rows.append({
            "application_number": f"16{app:06d}",
            "claim_number": 1,
            "context": json.dumps({"title": f"Improved {topic}", "abstract": desc,
                                   "claims": [f"1. An apparatus comprising {desc}."]}),
            "options": json.dumps(options),
            "gold_answers": json.dumps(gold),
            "silver_answers": json.dumps([]),
            "negative_answers": json.dumps([l for l in "CDEFGH"]),
        })
    pd.DataFrame(rows).to_parquet(out)
    print(f"Fake parquet written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fake_par4pc.parquet")
