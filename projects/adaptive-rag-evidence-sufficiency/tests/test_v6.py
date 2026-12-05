import unittest,yaml
from pathlib import Path
from src.data import DEVELOPMENT_COUNTS
class V6(unittest.TestCase):
 def test_allocation(self):
  self.assertEqual(DEVELOPMENT_COUNTS,{2:80,3:35,4:0})
  for p in Path('config').glob('*.yaml'):
   d=yaml.safe_load(p.read_text())
   if d.get('split')=='historical':
    self.assertNotIn(4,d['hops']);self.assertNotIn(4,d['counts'])
 def test_protocol(self):
  old=yaml.safe_load(Path('config/final_v511.yaml').read_text());new=yaml.safe_load(Path('config/final_v6.yaml').read_text())
  for k in old.keys()-{'name','hops','v5_corrective'}:self.assertEqual(old[k],new[k],k)
  self.assertEqual(new['hops'],[2,3,4]);self.assertTrue(new['v6_final'])
