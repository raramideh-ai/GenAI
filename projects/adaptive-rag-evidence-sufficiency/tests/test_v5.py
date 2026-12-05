import unittest
from src.agents import parse_query,parse_decision,AgentRunner
from validation.validate_sampling import guard
from validation.validate_statistics import rescore,holm
class V5(unittest.TestCase):
    def test_bare_query(self):
        self.assertEqual(parse_query('Who was the mayor?'),('Who was the mayor?','bare_question'))
        self.assertEqual(parse_query('QUERY: mayor biography'),('mayor biography','labeled'))
        self.assertIsNone(parse_query('ANSWER: Paris')[0])
    def test_contradiction(self):
        self.assertFalse(parse_decision('SUFFICIENT: NO\nACTION: ANSWER\nANSWER: Paris','sufficiency')[2])
        self.assertFalse(parse_decision('ACTION: NOT ANSWER\nANSWER: Paris','baseline')[2])
    def test_text_leakage(self):
        a={'id':'a','data':{'final_question':'Who is X?'}}; b={'id':'b','data':{'final_question':' WHO  IS X? '}}
        with self.assertRaises(ValueError): guard([a],[b])
    def test_scores(self):
        self.assertEqual(rescore('The USA',['United States','USA']),(1.,1.))
        self.assertEqual(holm({'a':.01,'b':.03,'c':.04}),{'a':.03,'b':.06,'c':.06})
    def test_matched_uses_bare_query(self):
        class R:
            def retrieve(self,q,k): return [{'doc_id':0 if q=='Original?' else 1,'doc':q}]
        class L:
            def ask(self,p): return {'text':'New question?' if 'Independently generate' in p else 'ACTION: ANSWER\nANSWER: x','input_tokens':1,'output_tokens':1,'seconds':0}
        r=AgentRunner(R(),L()).run({'data':{'final_question':'Original?','final_answer':'x'}},'retrieval_matched',2)
        self.assertEqual(r['parse_failures'],0); self.assertEqual(r['trace'][1]['query'],'New question?'); self.assertEqual(r['trace'][1]['new_docs_added'],1)
