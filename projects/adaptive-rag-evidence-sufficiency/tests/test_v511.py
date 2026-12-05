import unittest
from src.agents import parse_forced_answer, AgentRunner

class ForcedAnswerTests(unittest.TestCase):
    def test_formats(self):
        for raw, expected in [('ANSWER: Paris',('Paris','labeled')),('Germany',('Germany','bare_answer')),('November 27, 1924',('November 27, 1924','bare_answer')),('ANSWER: Insufficient evidence',('Insufficient evidence','insufficient_evidence')),('',('','empty'))]:
            with self.subTest(raw=raw): self.assertEqual(parse_forced_answer(raw),expected)
    def test_ambiguous_preserved(self):
        for raw in ['Based on the provided evidence, it is Germany.', 'ANSWER: Paris\nANSWER: Rome', 'ANSWER: <short answer>', 'ANSWER: Paris because it is the capital.', 'ANSWER:']:
            with self.subTest(raw=raw): self.assertEqual(parse_forced_answer(raw),(raw,'ambiguous'))
    def test_shared_fallback(self):
        class R:
            def retrieve(self,q,k): return [{'doc_id':0,'doc':'evidence'}]
        class L:
            def __init__(self,raw): self.raw=raw; self.n=0
            def ask(self,p):
                self.n+=1
                return dict(text=self.raw if self.n==2 else 'ACTION: SEARCH\nQUERY: more',input_tokens=1,output_tokens=1,seconds=0)
        for arm in ('baseline','sufficiency','retrieval_matched'):
            for raw, count in [('Paris',0),('Based on the evidence, Paris.',1)]:
                r=AgentRunner(R(),L(raw),max_retrievals=1).run({'data':{'final_question':'Q?','final_answer':'x'}},arm,1 if arm=='retrieval_matched' else None)
                self.assertEqual(r['prediction'],raw); self.assertEqual(r['parse_failures'],count); self.assertEqual(r['parse_failure_types']['forced_answer'],count); self.assertEqual(r['llm_calls'],2); self.assertEqual(r['retrieval_calls'],1)
