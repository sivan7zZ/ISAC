"""RIR on an explicit relative clock and geometric DPRA with a capped final cut.

Historical configs are dispatched to the unmodified v3.3.0 scheduler. Budgets
refer to net count reduction; the terminal cap also covers the temporary count
before the existing budget-refill operation.
"""
import copy
import math
from fractions import Fraction

VARIANT='halving_capped_v1'


def plan_budget(source,target,refill_ratio=.02,max_final_ratio=.4):
    source,target=int(source),int(target)
    refill_ratio=float(refill_ratio);cap=Fraction(str(max_final_ratio))
    if not 0<target<source or not 0<=refill_ratio<1 or not 0<cap<1:
        raise ValueError('Invalid source, target, refill or terminal cap')
    reserve=int(target*refill_ratio);temporary=target-reserve
    keep=1-cap;max_before=temporary*keep.denominator//keep.numerator
    if max_before<=target:
        raise ValueError('No positive final cut fits the requested cap/refill')
    budget=source-target
    def prefix(value):return sum(value//(2**i) for i in range(1,6))
    required=max(0,source-max_before)
    lo=budget;hi=budget
    while prefix(hi)<required:hi*=2
    while lo<hi:
        mid=(lo+hi)//2
        if prefix(mid)>=required:hi=mid
        else:lo=mid+1
    first=[lo//(2**i) for i in range(1,6)]
    if min(first)<=0 or sum(first)>=budget:
        raise ValueError('Insufficient integer budget for five cuts plus a final cut')
    before=source-sum(first)
    assert (before-temporary)*cap.denominator<=before*cap.numerator
    return dict(source_count=source,target=target,base_delete_budget=budget,
        effective_geometric_budget=lo,base_first_five=[budget//(2**i) for i in range(1,6)],
        first_five=first,advanced_to_first_five=prefix(lo)-prefix(budget),
        minimum_prefix_deletions=required,max_terminal_before=max_before,
        planned_terminal_before=before,terminal_refill=reserve,
        terminal_temporary_target=temporary,refill_ratio=refill_ratio,
        max_final_ratio=float(cap),cap_numerator=cap.numerator,cap_denominator=cap.denominator,
        allocation='Smallest integer geometric budget whose first five floor-halves satisfy the final gross cap; surplus is advanced proportionally to geometric weights.',
        terminal_cap_scope='Both net reduction and compression before refill, including merge reductions')


class BudgetedRIRDPRA:
    def __init__(self,config,target,refill_ratio):
        self.config=dict(config);self.target=int(target);self.refill_ratio=float(refill_ratio)
        self.start=int(config['virtual_start']);self.end=int(config['virtual_end'])
        self.pruning_start=int(config['pruning_start_iter'])
        self.interval=int(config['pruning_interval']);self.maximum=int(config['pruning_interval_maximum'])
        self.zero=int(config['relative_zero_iter']);self.final_relative=int(config['relative_pruning_end'])
        self.final_iteration=self.zero+self.final_relative;self.pruning_stop=self.final_iteration+1
        self.beta=float(config['beta']);self.cap=float(config['final_max_prune_ratio'])
        if config.get('variant')!=VARIANT or config.get('extra_round_policy')!='continue_halving':
            raise ValueError('Unsupported capped RIR/DPRA policy')
        if not (self.start<self.pruning_start<self.zero<self.final_iteration<self.end):
            raise ValueError('Invalid absolute/relative schedule range')
        if not (self.interval==500 and self.maximum==1500 and self.final_relative==7500
                and self.zero-self.pruning_start==self.interval
                and self.end-self.zero==10000 and self.end-self.final_iteration==2500
                and config['pruning_stop_iter']==self.pruning_stop and 0<self.beta<=1):
            raise ValueError('Schedule must preserve the declared 500/1500/7500/10000 clock')
        self.plan=None;self.loss_stamp=1.;self.iteration_no_prune=0
        self.pruning_count=0;self.ratio=0.;self.last_prune=None
        self.last_check=None;self.current=None;self.pending=None;self.finished=False

    def initialize(self,iteration,current):
        if iteration!=self.pruning_start or self.plan is not None:
            raise ValueError('Initialize once at pruning_start_iter')
        self.plan=plan_budget(current,self.target,self.refill_ratio,self.cap)
        self.current=int(current)
        # Enough real rows for all possible early checks, plus the terminal cut.
        if self.plan['planned_terminal_before']-self.target<self.final_relative//self.interval:
            raise ValueError('Insufficient rows for positive optional cuts and terminal reserve')

    def is_check(self,iteration):
        return (not self.finished and self.zero<=iteration<=self.final_iteration
                and (iteration-self.zero)%self.interval==0)

    def decide(self,iteration,current,loss):
        if (not self.is_check(iteration) or self.plan is None or self.pending is not None
                or (self.last_check is not None and iteration<=self.last_check)
                or int(current)!=self.current):
            raise ValueError('Invalid RIR check, count or unfinished event')
        expected=self.zero if self.last_check is None else self.last_check+self.interval
        if iteration!=expected:raise ValueError('RIR checks must run every 500 iterations')
        if not math.isfinite(loss):raise FloatingPointError('Nonfinite reconstruction loss')
        relative=iteration-self.zero;initial=relative==0;terminal=relative==self.final_relative
        waiting=0 if initial else iteration-self.last_prune
        if not initial and waiting>self.maximum:
            raise ValueError('A required RIR check was skipped')
        forced=initial or terminal or waiting>=self.maximum
        recovered=float(loss)<self.beta*self.loss_stamp
        trigger=bool(forced or recovered)
        planned=None;budget=0;future_reserve=0
        if trigger:
            if terminal:
                if self.pruning_count<5:raise ValueError('Terminal cut requires at least five earlier cuts')
                budget=current-self.target
                temporary=self.target-self.plan['terminal_refill']
                if ((current-temporary)*self.plan['cap_denominator']>
                        current*self.plan['cap_numerator']):
                    raise ValueError('Final actual compression would exceed its cap')
            else:
                planned=self.plan['effective_geometric_budget']//(2**(self.pruning_count+1))
                # Do not reach the target before 7500. Retain one row for each
                # remaining possible check and the final mandatory cut.
                future_reserve=(self.final_relative-relative)//self.interval
                budget=min(max(1,planned),current-self.target-future_reserve)
                if budget<=0 or (self.pruning_count<5 and budget!=planned):
                    raise ValueError('Insufficient budget to preserve declared first-five halves')
            if budget<=0:raise ValueError('A triggered cut must have a positive budget')
        target=int(current-budget)
        self.last_check=iteration;self.iteration_no_prune=waiting;self.ratio=budget/current if trigger else 0.
        result=dict(iteration=iteration,relative_iteration=relative,current_loss=float(loss),
            loss_stamp=self.loss_stamp,threshold=self.beta*self.loss_stamp,forced=forced,
            recovered=recovered,trigger=trigger,initial=initial,terminal=terminal,
            pruning_count=self.pruning_count,round_index=self.pruning_count+1,
            pruning_ratio=self.ratio,waiting_iterations=waiting,round_target=target,
            planned_geometric_deletions=planned,applied_net_deletions=int(budget),
            reserved_for_remaining_checks=future_reserve,policy=VARIANT)
        if trigger:self.pending=copy.deepcopy(result)
        return result

    def complete(self,iteration,after,pre_prune_loss):
        p=self.pending
        if p is None or p['iteration']!=iteration or int(after)!=p['round_target']:
            raise ValueError('Completed event differs from the decided exact budget')
        if not math.isfinite(pre_prune_loss) or float(pre_prune_loss)!=p['current_loss']:
            raise ValueError('Event reconstruction loss changed')
        self.loss_stamp=float(pre_prune_loss);self.iteration_no_prune=0
        self.last_prune=iteration;self.current=int(after);self.pruning_count+=1
        self.finished=p['terminal'];self.pending=None

    def state_dict(self):
        return copy.deepcopy(dict(version=VARIANT,config=self.config,target=self.target,
            refill_ratio=self.refill_ratio,plan=self.plan,loss_stamp=self.loss_stamp,
            iteration_no_prune=self.iteration_no_prune,pruning_count=self.pruning_count,
            ratio=self.ratio,last_prune=self.last_prune,last_check=self.last_check,
            current=self.current,pending=self.pending,finished=self.finished))

    def load_state_dict(self,state):
        if (state['version']!=VARIANT or state['config']!=self.config or state['target']!=self.target
                or state['refill_ratio']!=self.refill_ratio):
            raise ValueError('Resume schedule policy/config differs')
        if state['plan'] is not None:
            expected=plan_budget(state['plan']['source_count'],self.target,self.refill_ratio,self.cap)
            if state['plan']!=expected:raise ValueError('Resume budget plan differs')
        for k in ('plan','loss_stamp','iteration_no_prune','pruning_count','ratio','last_prune',
                  'last_check','current','pending','finished'):
            setattr(self,k,copy.deepcopy(state[k]))


def make_schedule(config,target):
    settings=config['rir_dpra'];variant=settings.get('variant')
    if variant is None:
        from utils.rir_dpra_schedule import RIRDPRA
        return RIRDPRA(settings,target)
    if variant!=VARIANT:raise ValueError('Unknown RIR/DPRA variant: '+str(variant))
    refill=float(config['budget_reallocation']['reserve_ratio']) if config['budget_reallocation']['enabled'] else 0.
    return BudgetedRIRDPRA(settings,target,refill)
