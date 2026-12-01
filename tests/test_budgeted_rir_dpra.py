"""Public schedule invariants, final cap and interrupted-run equivalence."""
import copy,json,random,unittest
from utils.budgeted_rir_dpra import BudgetedRIRDPRA,make_schedule,plan_budget,VARIANT

COUNTS=[(1788093,178809),(1788093,89405),(1788093,59603),
        (4622806,462281),(4622806,231140),(4622806,154094)]

def settings():
    return dict(variant=VARIANT,extra_round_policy='continue_halving',virtual_start=15000,
        virtual_end=25700,pruning_start_iter=15200,pruning_stop_iter=23201,
        relative_zero_iter=15700,relative_pruning_end=7500,pruning_interval=500,
        pruning_interval_maximum=1500,beta=.99,final_max_prune_ratio=.4)

def trajectory(source,target,losses,resume=False):
    cfg=settings();s=BudgetedRIRDPRA(cfg,target,.02);s.initialize(15200,source)
    current=source;events=[];checks=[]
    for i,it in enumerate(range(15700,23201,500)):
        loss=losses(i,s);d=s.decide(it,current,loss);checks.append(d)
        if d['trigger']:
            before=current;current=d['round_target'];s.complete(it,current,loss)
            events.append((it-15700,before,current,d))
        if resume:
            state=json.loads(json.dumps(s.state_dict()));new=BudgetedRIRDPRA(cfg,target,.02)
            new.load_state_dict(state);s=new
    return s,current,events,checks


class BudgetedScheduleTests(unittest.TestCase):
    def test_geometric_prefix_and_terminal_actual_cap(self):
        for source,target in COUNTS:
            with self.subTest(source=source,target=target):
                p=plan_budget(source,target,.02,.4);b=p['first_five'];budget=source-target
                self.assertEqual(b[1:],[v//2 for v in b[:-1]])
                before=source-sum(b);temporary=target-int(target*.02)
                self.assertGreater(before,target)
                self.assertLessEqual(5*(before-temporary),2*before)
                base_before=source-sum(budget//2**i for i in range(1,6))
                if 5*(base_before-temporary)<=2*base_before:
                    self.assertEqual(p['advanced_to_first_five'],0)
                else:
                    self.assertGreater(p['advanced_to_first_five'],0)
                    previous=p['effective_geometric_budget']-1
                    previous_before=source-sum(previous//2**i for i in range(1,6))
                    self.assertGreater(5*(previous_before-temporary),2*previous_before)

    def test_no_recovery_has_exact_six_events_and_2500_final_updates(self):
        for source,target in COUNTS:
            s,current,events,checks=trajectory(source,target,lambda i,s:1.)
            self.assertEqual([e[0] for e in events],[0,1500,3000,4500,6000,7500])
            self.assertEqual(current,target);self.assertEqual(s.end-s.last_prune,2500)
            self.assertEqual(s.end-s.start,10700)
            self.assertTrue(s.finished);self.assertFalse(s.is_check(23700))
            self.assertEqual([e[1]-e[2] for e in events[:5]],s.plan['first_five'])
            self.assertTrue(all(e[3]['forced'] for e in events))
            self.assertEqual([d['relative_iteration'] for d in checks],list(range(0,7501,500)))

    def test_early_recovery_can_exceed_five_but_never_finish_early(self):
        for source,target in COUNTS:
            s,current,events,_=trajectory(source,target,lambda i,s:1. if i==0 else s.loss_stamp*.5)
            self.assertEqual(len(events),16);self.assertEqual(current,target)
            self.assertTrue(all(e[2]>target for e in events[:-1]))
            self.assertTrue(all(e[1]>e[2] for e in events))
            self.assertEqual([e[1]-e[2] for e in events[:5]],s.plan['first_five'])
            before=events[-1][1];temporary=target-int(target*.02)
            self.assertLessEqual(5*(before-temporary),2*before)

    def test_resume_is_identical_for_mixed_recovery_paths(self):
        for source,target in COUNTS:
            rng=random.Random(97);m=[rng.choice([.9,1.,1.1]) for _ in range(16)]
            losses=lambda i,s:m[i]*s.loss_stamp
            a=trajectory(source,target,losses,False);b=trajectory(source,target,losses,True)
            self.assertEqual(a[1:],b[1:]);self.assertEqual(a[0].state_dict(),b[0].state_dict())
            times=[e[0] for e in a[2]]
            self.assertEqual(times[0],0);self.assertEqual(times[-1],7500)
            self.assertTrue(all(500<=v-u<=1500 for u,v in zip(times,times[1:])))

    def test_first_check_clock_and_completion_are_strict(self):
        s=BudgetedRIRDPRA(settings(),178809,.02)
        self.assertFalse(s.is_check(15200));self.assertTrue(s.is_check(15700))
        with self.assertRaises(ValueError):s.initialize(15700,1788093)
        s.initialize(15200,1788093)
        with self.assertRaises(ValueError):s.decide(16200,1788093,1.)
        with self.assertRaises(FloatingPointError):s.decide(15700,1788093,float('nan'))
        d=s.decide(15700,1788093,1.)
        with self.assertRaises(ValueError):s.complete(15700,d['round_target']+1,1.)
        s.complete(15700,d['round_target'],1.)
        with self.assertRaises(ValueError):s.decide(16700,d['round_target'],1.)

    def test_changed_resume_policy_and_corrupt_plan_are_rejected(self):
        s=BudgetedRIRDPRA(settings(),178809,.02);s.initialize(15200,1788093)
        state=s.state_dict();state['plan']['first_five'][0]+=1
        with self.assertRaises(ValueError):BudgetedRIRDPRA(settings(),178809,.02).load_state_dict(state)
        cfg=settings();cfg['beta']=.98
        with self.assertRaises(ValueError):BudgetedRIRDPRA(cfg,178809,.02).load_state_dict(s.state_dict())

    def test_legacy_factory_preserves_v330_scheduler(self):
        from utils.rir_dpra_schedule import RIRDPRA
        old=dict(virtual_start=15000,virtual_end=25199,pruning_start_iter=15200,
            pruning_stop_iter=25200,pruning_interval=500,pruning_interval_maximum=1500,beta=.99)
        c=dict(rir_dpra=old,budget_reallocation=dict(enabled=True,reserve_ratio=.02))
        s=make_schedule(c,178809);self.assertIs(type(s),RIRDPRA)
        s.initialize(15200,1788093);ref=RIRDPRA(old,178809);ref.initialize(15200,1788093)
        self.assertEqual(s.state_dict(),ref.state_dict())
        c['rir_dpra']['variant']='typo'
        with self.assertRaises(ValueError):make_schedule(c,178809)


if __name__=='__main__':unittest.main()
