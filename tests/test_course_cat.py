import unittest
import json
from pathlib import Path
import numpy as np
from src.course_calibration import calibrate

class TestCourse(unittest.TestCase):
    def setUp(self):
        self.items=json.loads((Path(__file__).resolve().parents[1]/"data/course_items_hs26.json").read_text())
    def test_bank(self):
        self.assertEqual(len(self.items),50)
        self.assertEqual(len({i["item_id"] for i in self.items}),50)
        for v in range(1,11):
            self.assertEqual(sum(i["lecture"]==v for i in self.items),5)
        for i in self.items:
            self.assertEqual(set(i["options"]),set("ABCD"))
            self.assertIn(i["correct_key"],i["options"])
    def test_no_data(self):
        self.assertIsNone(calibrate(self.items,[])["parameters"])
    def test_simulated_calibration(self):
        rng=np.random.default_rng(2026)
        items=self.items[:5]
        true=np.array([-2.,-1.,0.,1.,2.])
        rows=[]
        for j in range(600):
            theta=rng.normal()
            for k,i in enumerate(items):
                p=1/(1+np.exp(-(theta-true[k])))
                rows.append({"player_id":str(j),"attempt_id":str(j),"mode":"ranked","item_id":i["item_id"],"correct":int(rng.random()<p)})
        fit=calibrate(items,rows)
        self.assertIsNotNone(fit["parameters"],fit["message"])
        beta=np.array([fit["parameters"][i["item_id"]] for i in items])
        self.assertLess(np.max(np.abs(beta-true)),.45)
        self.assertTrue(np.all(np.diff(beta)>0))
if __name__=="__main__":
    unittest.main()
