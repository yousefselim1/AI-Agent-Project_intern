# irt_model.py
# Minimal IRT-like tracker (2PL simplified). This is a placeholder; for production
# use proper IRT libraries and real student response data.

import math
from typing import Dict

class SimpleIRT:
    def __init__(self):
        # store item parameters: {item_id: {"a":discrimination,"b":difficulty, "correct":int, "total":int}}
        self.items = {}

    def add_item(self, item_id, a=1.0, b=0.0):
        self.items[item_id] = {"a":a,"b":b,"correct":0,"total":0}

    def record_response(self, item_id, correct: bool):
        rec = self.items[item_id]
        rec["total"] += 1
        if correct:
            rec["correct"] += 1
        # update 'b' difficulty by simple logistic fit (very naive)
        p = (rec["correct"]+1) / (rec["total"]+2)
        # map p to difficulty b via inverse logistic: b = -ln(p/(1-p))/a
        a = rec["a"]
        rec["b"] = -math.log(p/(1-p + 1e-9))/a
        self.items[item_id] = rec

    def predict_item_difficulty(self, item_id):
        return self.items[item_id].get("b", 0.0)
