import unittest
from evaluator import evaluate

class EvaluatorTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(evaluate({'intent':'overview'}, {'intent':'overview','status':'complete','answer':'Example','sources':[{'id':'s1'}],'claims':[{'verified':True,'source_ids':['s1']}]}), [])
    def test_unknown_citation(self):
        self.assertIn('unknown citation ID', evaluate({'intent':'overview'}, {'intent':'overview','status':'complete','answer':'Example','claims':[{'verified':True,'source_ids':['s1']}]}))
    def test_partial(self):
        self.assertIn('missing limitations', evaluate({'intent':'overview'}, {'intent':'overview','status':'partial','answer':'Example'}))
