"""Independent, wholly synthetic D18 selection checks; no membership access."""
import copy,unittest
import campaign_tools as c
class SelectionChecks(unittest.TestCase):
 def receipt(self):
  return {'campaign_registry_sha256':c.REGISTRY_SHA,'E68_results_opened':False,'candidate_scores':[
   {'config':{'task':'calibration','method':'ewc','method_params':{'coefficient':v}},'development_score':score,'config_sha256':sha}
   for v,score,sha in [(0.01,2,'b'),(0.1,1,'z'),(1,1,'a'),(10,3,'c')]]}
 def test_top_two_use_development_score_then_declared_SHA_tie(self):
  self.assertEqual([r['config_sha256'] for r in c.top2_calibration(self.receipt(),'ewc')],['a','z'])
 def test_E68_access_cannot_select_development_settings(self):
  r=self.receipt();r['E68_results_opened']=True
  with self.assertRaises(ValueError):c.top2_calibration(r,'ewc')
 def test_incomplete_grid_refused(self):
  r=self.receipt();r['candidate_scores'].pop()
  with self.assertRaises(ValueError):c.top2_calibration(r,'ewc')
 def test_registered_FT_grid_is_four_fixed_candidates(self):
  rows=c.ft_grid('calibration');self.assertEqual(len(rows),4)
  self.assertEqual({(r['training']['lr'],r['training']['epochs']) for r in rows},{(1e-4,25),(1e-4,100),(1e-3,25),(1e-3,100)})
if __name__=='__main__':unittest.main()
