import unittest
from src.agents import AgentRunner, parse_decision
from src.data import build_splits, make_corpus
from src.evaluation import score_prediction
from analyze_results import bootstrap_mean_difference, mcnemar_exact

class FakeDataset(list):
    def shuffle(self,seed):
        # Fixed deterministic shuffle for test; real production uses HF Dataset.shuffle.
        import random
        items=list(self);random.Random(seed).shuffle(items)
        return FakeDataset(items)

class Retriever:
    def retrieve(self,q,k):
        return [{'doc_id':0,'doc':'Paris is the capital of France.','score':0.9}]

class LLM:
    def __init__(self):self.prompts=[]
    def ask(self,prompt):
        self.prompts.append(prompt)
        if 'Independently generate' in prompt:
            text='QUERY: capital France'
        elif 'FIRST decide explicitly' in prompt:
            text='SUFFICIENT: YES\nACTION: ANSWER\nANSWER: Paris'
        else:
            text='ACTION: ANSWER\nANSWER: Paris'
        return {'text':text,'input_tokens':8,'output_tokens':7,'seconds':0.1}

class Tests(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse_decision('SUFFICIENT: NO\nQUERY: who?', 'sufficiency'),('SEARCH','who?',True))
        self.assertFalse(parse_decision('invalid','baseline')[2])
    def test_agent_budgets(self):
        item={'data':{'final_question':'Capital?', 'final_answer':'Paris','hop_1':{'doc':'Paris is the capital of France.'}}}
        llm=LLM(); runner=AgentRunner(Retriever(),llm)
        baseline=runner.run(item,'baseline')
        suff=runner.run(item,'sufficiency')
        matched=runner.run(item,'retrieval_matched',matched_budget=3)
        self.assertEqual((baseline['retrieval_calls'],suff['retrieval_calls'],matched['retrieval_calls']),(1,1,3))
        self.assertEqual(matched['llm_calls'],3)
        self.assertEqual(score_prediction(baseline['prediction'],item['data'])['em'],1.0)
    def test_stats(self):
        stats=bootstrap_mean_difference([.5,.6,.7],[.4,.5,.6],reps=500)
        self.assertAlmostEqual(stats['mean_difference'],.1)
        self.assertEqual(mcnemar_exact([1,1,0],[1,0,1])['p_value'],1.)
    def test_splits_no_leak(self):
        # Need 80 and 35 items according to historical maximum; creates remaining unseen.
        def make(hop,count):
            return FakeDataset([{'final_question':f'{hop}-{i}','final_answer':str(i)} for i in range(count)])
        d,t=build_splits({2:make(2,90),3:make(3,40)})
        self.assertEqual((len(d),len(t)),(115,15))
        self.assertFalse({x['id'] for x in d}&{x['id'] for x in t})

if __name__=='__main__':unittest.main()

class AnalysisTests(unittest.TestCase):
    def test_complete_paired_analysis(self):
        import tempfile, json
        from pathlib import Path
        from analyze_results import analyze
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'results.jsonl'
            with p.open('w') as f:
                for i in range(3):
                    for name in ('baseline','sufficiency','retrieval_matched'):
                        row={'id':f'q{i}', 'condition':name, 'em':float(name!='baseline'),
                             'f1':0.4 + (0.1 if name!='baseline' else 0),
                             'retrieval_calls':3 if name!='baseline' else 1,
                             'llm_calls':3,'input_tokens':20,'output_tokens':10,
                             'llm_seconds':2.0,'retrieval_seconds':0.1,'wall_seconds':3.0,'parse_failures':0, 'hop_level':2}
                        f.write(json.dumps(row)+'\n')
            result=analyze(p)
            self.assertEqual(result['n'],3)
            self.assertAlmostEqual(result['comparisons']['sufficiency_minus_baseline']['f1']['mean_difference'],.1)
