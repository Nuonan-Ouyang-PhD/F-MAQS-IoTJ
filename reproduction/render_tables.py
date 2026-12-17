"""Print numeric LaTeX table rows to standard output from the sealed derived records."""
import sys
import csv
import json
from pathlib import Path
from collections import Counter
from statistics import mean
base=Path(__file__).resolve().parents[1]
def rows(name,group='evidence'):
    with (base/group/(name+'.csv')).open() as f:return list(csv.DictReader(f))
boards={'pi4b':'Pi4B 4 GB','pi4b8g':'Pi4B 8 GB','pi5':'Pi5 4 GB'}
cases={'benign':'Normal','merlin':'Merlin','mirai-infection':'Mirai infection'}
methods={'fixed_low_cost':'Fixed low-cost','fixed_high_quality':'Fixed high-quality','rule_shield':'Rule + shield','local_rl_no_algorithm_shield':'Local RL (no mask)','local_rl_shield':'Local RL + shield','matched_fedavg_shield':'Matched FedAvg','fmaqs_shield':'F-MAQS'}
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
if sys.argv[1:] not in ([], ["--matched"]):
    raise SystemExit("Usage: python3 -B reproduction/render_tables.py [--matched]")
lines=[]
def line(*x):lines.append(' & '.join(str(y) for y in x)+r' \\')
def start(name):
    lines.append('\\newcommand{\\'+name+'}{%')
def end():lines.append('}')
def fmt(v,prec=4):
    s=f'{float(v):.{prec}f}'
    return s if float(s) else f'{0:.{prec}f}'
def cells(sa):
    if len(sa)==1:return f'{sa[0]:,}'
    return f'{min(sa):,}--{max(sa):,}'

if sys.argv[1:]:
    selected = {(row["board"],row["case"],row["outcome"]):row
                for row in rows("paired_contrasts") if row["comparator"] == "matched_fedavg_shield"}
    assert len(selected)==18
    def estimates(row, digits):
        def number(k):
            return f"{float(row[k]):.{digits}f}"
        return [number("mean_difference"), f"[{number('ci_low')}, {number('ci_high')}]", f"{float(row['p_holm']):.3f}"]
    for board,label in boards.items():
        for case,name in cases.items():
            energy=selected[board,case,"whole_board_dc_j"]
            sim=selected[board,case,"modeled_fpr" if case=="benign" else "modeled_f1"]
            assert int(sim["n"])==9
            line(label, name, energy["n"], *estimates(energy,2), *estimates(sim,4))
    lines.append(r"\bottomrule")
    print("\n".join(lines))
    sys.exit(0)

start('DetectorData')
for i,t in enumerate(rows('detector_counts')):
    if i and i%4==0:lines.append(r'\addlinespace[3pt]')
    tp,fn,fp,tn=[int(t[k]) for k in ['tp','fn','fp','tn']]
    assert tp+fn+fp+tn==int(t['eligible'])-int(t['unknown'])
    p=fmt(tp/(tp+fp)) if tp+fn else '---'
    r=fmt(tp/(tp+fn)) if tp+fn else '---'
    f=fmt(2*tp/(2*tp+fp+fn)) if tp+fn else '---'
    line(cases[t['case']] if not i%4 else '',t['detector'],*(f'{v:,}' for v in (tp,fn,fp,tn)),p,r,f,fmt(100*fp/(fp+tn),3))
end()
start('ContractData')
info=json.loads((base/'evidence/hardware_and_action_costs.json').read_text())
for b,label in boards.items():
    c=info['contracts']['benign'][b]
    assert all(info['contracts'][case][b]['frozen_estimated_cost_j']==c['frozen_estimated_cost_j'] for case in cases)
    line(label,*(fmt(x,3) for x in c['frozen_estimated_cost_j']),*(fmt(x,3) for x in c['p99_predicted_latency_ms']))
end()
cons=rows('paired_contrasts')
count=0
for bi,b in enumerate(boards):
    for mode in ('Energy','Quality'):
        start(mode+['Four','Eight','Five'][bi])
        for ci,c in enumerate(cases):
            if ci:lines.append(r'\addlinespace[4pt]')
            for mi,m in enumerate(list(methods)[:-1]):
                selected=[r for r in cons if r['board']==b and r['comparator']==m and r['case']==c and (r['outcome']=='whole_board_dc_j')==(mode=='Energy')]
                assert len(selected)==1
                x=selected[0]
                assert len(x['paired_seeds'].split())==int(x['n'])
                k=3 if mode=='Energy' else 5
                h=fmt(x['p_holm'])
                if float(x['p_holm']) < 0.05:h=r'\textbf{'+h+'}'
                line(cases[c] if not mi else '',methods[m],x['n']+'/9','$'+fmt(x['mean_difference'],k)+'$','$['+fmt(x['ci_low'],k)+', '+fmt(x['ci_high'],k)+']$',fmt(x['p_sign_flip']),h)
                count+=1
        end()
assert count==len(cons)==108
start('MissingData')
reasons={'VALIDATED_TEMPERATURE_RANGE_GATE':'Temperature range','PRE_REGISTERED_UDP_RECEIVE_FAILURE':'UDP receipt','PRE_REGISTERED_POWER_COVERAGE_FAILURE':'Power coverage','TCP_CONTROL_REPLY_TIMEOUT':'TCP timeout'}
for r in rows('physical_missingness'):
    line(boards[r['board']],r['slot'],cases[r['case']],methods[r['method']],r['seed'],reasons[r['reason']],'Excluded' if r['status']=='EXCLUDED' else 'Discontinued')
end()
acct=rows('training_accounting')
start('TrainingData')
for m,s,label in [('fmaqs_shield','resource_fair','F-MAQS'),('fmaqs_shield','resource_no_history','F-MAQS, no history'),('fmaqs_shield','uniform','F-MAQS, uniform'),('matched_fedavg_shield','resource_fair','Matched FedAvg'),('local_rl_no_algorithm_shield','resource_fair','Local RL (no mask)'),('local_rl_shield','resource_fair','Local RL + shield')]:
    ts=[r for r in acct if r['method']==m and r['selector']==s]
    assert len(ts)==9
    vals=[cells(sorted(set(int(r[k]) for r in ts))) for k in ['uplink_bytes','downlink_weight_bytes','endpoint_tcp_send_bytes','endpoint_tcp_receive_bytes']]
    line(label,*vals,fmt(mean(float(r['pi5_training_replay_j']) for r in ts),2))
end()
sim=rows('simulation_trials')
for case,code in zip(cases,['Normal','Merlin','Mirai']):
    start('Sim'+code)
    settings=[(m,'resource_fair',label) for m,label in methods.items()]+[('fmaqs_shield','resource_no_history','F-MAQS, no history'),('fmaqs_shield','uniform','F-MAQS, uniform')]
    for bi,b in enumerate(boards):
        if bi:lines.append(r'\addlinespace[3pt]')
        for i,(m,s,label) in enumerate(settings):
            selected=[r for r in sim if r['board']==b and r['case']==case and r['method']==m and r['selector']==s]
            assert len(selected)==9 and len(set(r['seed'] for r in selected))==9
            pos=[];rec=[];rate=[]
            for r in selected:
                tp,fn,fp,tn=(int(r[k]) for k in ('tp','fn','fp','tn'))
                if case!='benign':
                    pos.append(tp/(tp+fp));rec.append(tp/(tp+fn));v=2*tp/(2*tp+fp+fn)
                else:v=fp/(fp+tn)
                assert abs(v-float(r['value']))<1e-12
                rate.append(v)
            metrics=[f'{mean(int(r[k]) for r in selected):,.1f}' for k in ['tp','fn','fp','tn']]
            if case=='benign': vals=metrics[2:]+[fmt(100*mean(rate),4)]
            else: vals=metrics+[fmt(mean(pos)),fmt(mean(rec)),fmt(mean(rate))]
            if i==7:lines.append(r'\addlinespace[1.5pt]')
            line(boards[b] if not i else '',label,*vals)
    end()
phys=rows('physical_scored_block_detection','supplement')
ledger=rows('physical_trials')
valid={(r['board'],r['slot'],r['method'],r['seed'],r['case']) for r in ledger if r['status']=='VALID'}
chosen=[r for r in phys if r['processing_board']==r['meter_position']]
assert {(r['meter_position'],r['slot'],r['method'],r['seed'],r['case']) for r in chosen}==valid and len(chosen)==552
start('PhysicalData')
for i,b in enumerate(boards):
    if i:lines.append(r'\addlinespace[3pt]')
    for j,c in enumerate(cases):
        vals=[]
        for m in ('fmaqs_shield','fixed_low_cost','matched_fedavg_shield'):
            ts=[r for r in chosen if r['meter_position']==b and r['case']==c and r['method']==m]
            assert len(ts)==len({r['seed'] for r in ts})
            rates=[]
            for r in ts:
                tp,fn,fp,tn=(int(r[k]) for k in ('tp','fn','fp','tn'))
                val=fp/(fp+tn) if c=='benign' else 2*tp/(2*tp+fp+fn)
                assert abs(val-float(r['fpr' if c=='benign' else 'f1']))<1e-12
                rates.append(val)
            vals.extend([fmt(mean(rates),5),len(ts)])
        line(boards[b] if not j else '', cases[c], 'FPR' if not j else 'F1',*vals)
end()
sys.stdout.write('\n'.join(lines)+'\n')
