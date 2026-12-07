"""Compute frozen case-conditional paired effects and six-contrast Holm families."""
from collections import Counter
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'
RUNS = ROOT / 'runs'
EXTERNAL = Path('/Volumes/RESEARCH_DATA/30_ACTIVE/FMAQS_REBUILD_20261102_PILOT/runs')
REFERENCE = 'fmaqs_shield'
AUTHOR_ABORT_STATUS = 'ABORTED_AUTHOR_DECISION'
T95 = {n:t for n,t in enumerate(
    (12.706205,4.302653,3.182446,2.776445,2.570582,2.446912,2.364624,2.306004),2)}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def contrast(seeds, proposed, comparator):
    valid = [s for s in seeds if s in proposed and s in comparator]
    differences = [proposed[s]-comparator[s] for s in valid]
    n = len(valid)
    observed = statistics.mean(differences) if n else None
    p = None
    width = None
    if n:
        permutations = (abs(sum(x*sign for x,sign in zip(differences, signs))/n)
                        for signs in product((-1,1),repeat=n))
        p = sum(x>=abs(observed)-1e-12 for x in permutations)/2**n
    if n >= 2:
        width = T95[n]*statistics.stdev(differences)/n**.5
    return dict(paired_seeds=valid, valid_n=n, planned_n=len(seeds),
                incomplete=[dict(seed=s,reference_available=s in proposed,comparator_available=s in comparator)
                            for s in seeds if s not in valid],
                paired_differences=differences, mean_difference=observed,
                ci95=None if width is None else [observed-width,observed+width],
                exact_sign_flip_p=p, interval_halfwidth=width,
                comparator_mean=statistics.mean(comparator[s] for s in valid) if n else None)


def holm(rows):
    """Keep all six hypotheses in the family, reserving slots for missing pairs."""
    output = [dict(row,holm_adjusted_p=None) for row in rows]
    running = 0.
    order = sorted(range(len(rows)),key=lambda i:1. if rows[i]['exact_sign_flip_p'] is None else rows[i]['exact_sign_flip_p'])
    for rank,i in enumerate(order):
        p = rows[i]['exact_sign_flip_p']
        running = max(running,min(1.,(len(rows)-rank)*(1. if p is None else p)))
        if p is not None:
            output[i]['holm_adjusted_p'] = running
    return output


def family(board,case,outcome,source,seeds,methods,values,**extra):
    rows = [dict(comparator=method,**contrast(seeds,values.get(REFERENCE,{}),values.get(method,{})))
            for method in methods if method!=REFERENCE]
    if len(rows)!=6:
        raise ValueError('Frozen family requires six contrasts')
    if outcome=='whole_board_dc_j':
        for row in rows:
            half,base = row['interval_halfwidth'],row['comparator_mean']
            row['ci95_relative_halfwidth'] = half/base if half is not None and base else None
    return dict(board=board,case=case,outcome=outcome,source=source,
                reference=REFERENCE,contrasts=holm(rows),**extra)


def verify_slot29_abort(archive, board, episodes):
    """Check the one permitted missing endpoint against the sealed incident."""
    amendment = 'evidence/compact_pi5_slot29_amendment.json'
    approval = 'evidence/compact_pi5_slot29_approval.json'
    slots = [i for i, row in enumerate(episodes, 1) if row['status']=='ABORTED_ORIGINAL_PROTOCOL']
    if not slots and amendment not in archive.namelist():
        return
    if board!='pi5' or slots!=[29]:
        raise ValueError('Amendment only covers Pi5 slot 29')
    row = episodes[28]
    key = ('pi5', 102, 'fixed_low_cost', 'merlin')
    fields = ('metered_board', 'seed', 'method', 'case')
    if (tuple(row[field] for field in fields)!=key or row['slot']!=29 or
            row['original_status']!='PAUSED' or row['reason']!='TCP_CONTROL_REPLY_TIMEOUT' or
            row.get('episode_energy_j') is not None):
        raise ValueError('Unexpected amended slot identity, disposition or energy')
    if sum(tuple(e[field] for field in fields)==key for e in episodes)!=1:
        raise ValueError('Duplicate slot 29 identity')
    for member, field in ((amendment,'amendment_sha256'), (approval,'approval_sha256')):
        if hashlib.sha256(archive.read(member)).hexdigest()!=row[field]:
            raise ValueError(f'Amendment evidence digest mismatch: {member}')
    original = json.loads(archive.read(f'runs/{row["run"]}/episode_outcome.json'))
    if (original['status']!='PAUSED' or original['reason']!=row['original_reason'] or
            tuple(original[f] for f in fields)!=key or original.get('episode_energy_j') is not None):
        raise ValueError('Original slot 29 outcome differs')


def verify_temperature_aborts(archive, board, episodes):
    known = {
        'pi5': {
            173:(109,'fixed_low_cost','merlin','compact_pi5_slot173_approval.json'),
            174:(109,'fixed_low_cost','mirai-infection','compact_pi5_slot174_approval.json'),
        },
        'pi4b': {
            2:(101,'local_rl_no_algorithm_shield','merlin','compact_pi4b_slot02_approval.json'),
            3:(101,'local_rl_no_algorithm_shield','mirai-infection','compact_pi4b_slot03_disposition.json'),
            84:(104,'fixed_low_cost','mirai-infection','compact_pi4b_slot84_approval.json'),
        },
    }
    allowed = known.get(board,{})
    approvals = {slot:f'evidence/{spec[3]}' for slot,spec in allowed.items()}
    archived = [slot for slot, member in approvals.items() if member in archive.namelist()]
    slots = [i for i,row in enumerate(episodes, 1) if row['status']==AUTHOR_ABORT_STATUS]
    if not slots and not archived:
        return
    if slots != archived:
        raise ValueError('Temperature-abort rows do not match the sealed author decisions')
    for slot in slots:
        row = episodes[slot-1]
        approval = archive.read(approvals[slot])
        decision = json.loads(approval)
        original_bytes = archive.read(f'runs/{row["run"]}/episode_outcome.json')
        original = json.loads(original_bytes)
        fields = ('metered_board','seed','method','case')
        key = (board,*allowed[slot][:3])
        approval_key=f'APPROVE_{board.upper()}_SLOT{slot}_ABORT_NO_RERUN_AND_RESUME_{slot+1}'
        if board=='pi4b' and slot==3:
            approval_key='APPROVE_PI4B_SLOT3_ABORT_NO_RERUN_ONLY'
            resume=json.loads(archive.read('evidence/compact_pi4b_slot04_resume_approval.json'))
            plan_sha=hashlib.sha256(archive.read('evidence/COMPACT_FORMAL_RECOVERY_APPROVAL.md')).hexdigest()
            if (decision['resume_authorized'] is not False or resume['decision']!='APPROVE_PI4B_RESUME_SLOT4'
                    or resume['board']!='pi4b' or resume['resume_after']!=3 or resume['next_slot']!=4
                    or resume['next_key']!=[101,'fixed_low_cost','benign'] or resume['run']!=row['run']
                    or resume['slot3_disposition_sha256']!=hashlib.sha256(approval).hexdigest()
                    or resume['prefix_ledger_sha256']!=decision['prefix_ledger_sha256']
                    or resume['protocol_sha256']!=decision['protocol_sha256']
                    or resume['recovery_plan_sha256']!=plan_sha):
                raise ValueError('4GB slot 3 disposition and slot 4 continuation authority differ')
        if board=='pi4b' and slot==84:
            paused=archive.read('evidence/compact_pi4b_slot84_pause_verification.json')
            pause=json.loads(paused)
            if (decision['pause_verification_sha256']!=hashlib.sha256(paused).hexdigest()
                    or decision['failed_board']!='pi4b8g' or decision['validated_temperature_range_c']!=[34,47]
                    or decision['partial_valid_samples']!=2491 or decision['next_slot']!=85
                    or decision['next_key']!=[105,'matched_fedavg_shield','benign']
                    or pause['run']!=row['run'] or pause['slot']!=84
                    or pause['ledger_sha256']!=decision['prefix_ledger_sha256']
                    or pause['raw_outcome_sha256']!=decision['raw_outcome_sha256']
                    or pause['episode_energy_j'] is not None):
                raise ValueError('4GB slot 84 pause verification and author disposition differ')
        if (tuple(row[f] for f in fields) != key or tuple(original[f] for f in fields) != key or
                sum(tuple(e[f] for f in fields)==key for e in episodes) != 1 or
                row['slot'] != slot or decision['slot'] != slot or decision['run'] != row['run'] or
                decision['decision'] != approval_key or
                decision['disposition'] != AUTHOR_ABORT_STATUS or decision['rerun'] is not False or
                row['reason'] != 'VALIDATED_TEMPERATURE_RANGE_GATE' or row['reason'] != decision['reason'] or
                row['original_status'] != 'PAUSED' or original['status'] != 'PAUSED' or
                row['original_reason'] != original['reason'] or
                any(record.get(field) is not None for record in (row,decision,original)
                    for field in ('episode_energy_j','temperature_at_stop_c','temperature_boundary_crossed')) or
                hashlib.sha256(approval).hexdigest() != row['approval_sha256'] or
                hashlib.sha256(original_bytes).hexdigest() != decision['raw_outcome_sha256']):
            raise ValueError(f'{board} slot {slot} disposition differs from the original evidence or author decision')


def physical(board, policy):
    name = f'compact_resource_{board}_complete.json'
    marker = RUNS / name
    if not marker.is_file():
        return [],dict(status='PENDING_POSITION_SEAL')
    record = read(marker)
    if record['status']!='SEALED_RECOMPUTED' or record!=read(EXTERNAL/name):
        raise ValueError(f'Unverified position marker {board}')
    archive, backup = Path(record['archive']), Path(record['backup'])
    if sha(archive)!=record['sha256'] or sha(backup)!=record['sha256']:
        raise ValueError(f'Unverified position archives {board}')
    summary = Path(record['summary'])
    with ZipFile(archive) as z:
        member = summary.relative_to(ROOT).as_posix()
        summary_bytes = z.read(member)
        if summary_bytes!=summary.read_bytes():
            raise ValueError(f'Position recomputation summary differs from archive {board}')
        doc = json.loads(summary_bytes)
        verify_slot29_abort(z,board,doc['episodes'])
        verify_temperature_aborts(z,board,doc['episodes'])
    if doc['planned']!=189 or len(doc['episodes'])!=189 or doc['metered_board']!=board:
        raise ValueError(f'Unexpected position coverage {board}')
    seeds,methods=policy['training_seeds'],policy['core_methods']
    rows=[]
    for case in policy['physical']['cases']:
        grouped={}
        excluded=[]
        aborted=[]
        author_aborted=[]
        for e in doc['episodes']:
            if e['case']!=case:
                continue
            if e['status']=='EXCLUDED':
                excluded.append({k:e[k] for k in ('seed','method','run','reason')})
            elif e['status']=='ABORTED_ORIGINAL_PROTOCOL':
                aborted.append({k:e[k] for k in ('seed','method','run','reason','slot','original_status',
                                                  'original_reason','amendment_sha256','approval_sha256')})
            elif e['status']==AUTHOR_ABORT_STATUS:
                author_aborted.append({k:e[k] for k in ('seed','method','run','reason','slot','original_status',
                        'original_reason','approval_sha256','temperature_at_stop_c','temperature_boundary_crossed')})
            elif e['status']=='VALID':
                values=grouped.setdefault(e['method'],{})
                if e['seed'] in values:
                    raise ValueError(f'Duplicate episode {e["run"]}')
                values[e['seed']]=e['episode_energy_j']
            else:
                raise ValueError(f'Unresolved episode {e["run"]}')
        rows.append(family(board,case,'whole_board_dc_j','Dual-sealed raw physical recomputation',
                           seeds,methods,grouped,excluded_attempts=excluded,aborted_under_original_protocol=aborted,
                           aborted_by_author_decision=author_aborted,
                           raw_position_archive_sha256=record['sha256'],summary_sha256=sha(summary)))
    return rows,dict(status='COMPLETE',counts=dict(Counter(x['status'] for x in doc['episodes'])))


def estimation_summary(families):
    """Describe estimability without requiring replacements or changing tests."""
    contrasts=[row for group in families for row in group['contrasts']]
    return dict(families=len(families),contrasts=len(contrasts),
                contrasts_with_no_pairs=sum(row['valid_n']==0 for row in contrasts),
                contrasts_with_one_pair=sum(row['valid_n']==1 for row in contrasts),
                contrasts_with_ci=sum(row['ci95'] is not None for row in contrasts),
                contrasts_with_all_planned_pairs=sum(row['valid_n']==row['planned_n'] for row in contrasts))


def modeled(policy):
    folder = RUNS/'formal_compact_offline'
    if not (folder/'dual_copy_sha256.json').is_file():
        return [],dict(status='PENDING_OFFLINE_SEAL')
    twin=EXTERNAL/'formal_compact_offline.in_progress'
    index=read(folder/'dual_copy_sha256.json')
    if index!=read(twin/'dual_copy_sha256.json'):
        raise ValueError('Offline copy inventory differs')
    for filename in ('completion.json','full_case_policy_simulation.jsonl','full_offline_static_detection.json'):
        if sha(folder/filename)!=index[filename] or sha(twin/filename)!=index[filename]:
            raise ValueError(f'Offline evidence is unverified: {filename}')
    if read(folder/'completion.json')['status']!='OFFLINE_AND_MODELED_OUTPUT_COMPLETE':
        raise ValueError('Offline execution is not complete')
    eligible={p['campaign']:p['eligible_scored_views'] for p in
              read(EVIDENCE/'gotham_approved_case_enrollment.json')['parents']}
    # run_compact_offline.py writes all seven core methods plus these two
    # selector controls for every board/case/seed. Controls are not hypotheses
    # in the primary six-contrast families, but their ledger rows must exist.
    core={(board,case,seed,method,'resource_fair')
          for board in policy['physical_board_order'] for case in policy['physical']['cases']
          for seed in policy['training_seeds'] for method in policy['core_methods']}
    controls={(board,case,seed,REFERENCE,selector)
              for board in policy['physical_board_order'] for case in policy['physical']['cases']
              for seed in policy['training_seeds'] for selector in ('resource_no_history','uniform')}
    expected=core|controls
    seen=set()
    nonestimable=[]
    groups={}
    for line in (folder/'full_case_policy_simulation.jsonl').open():
        row=json.loads(line)
        slot=(row['board_resource_proxy'],row['case'],row['seed'],row['method'],row['selector'])
        if slot not in expected:
            raise ValueError(f'Unexpected simulated arm {slot}')
        if slot in seen:
            raise ValueError(f'Duplicate simulated arm {slot}')
        # Register identity before deciding whether the endpoint is estimable.
        seen.add(slot)
        key=(row['board_resource_proxy'],row['case'])
        outcome='fpr' if row['case']=='benign' else 'f1'
        s=row['score']
        observed_eligible=s['eligible']
        expected_eligible=eligible[row['case']]
        if (type(observed_eligible) is not int or
                not 0<=observed_eligible<=expected_eligible):
            raise ValueError(f'Invalid simulated eligible count {slot}')
        value=s[outcome]
        if value is not None and (isinstance(value,bool) or
                not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1):
            raise ValueError(f'Invalid simulated endpoint {slot}: {outcome}')
        reasons=[]
        if observed_eligible!=expected_eligible:
            reasons.append('INCOMPLETE_FULL_VIEW')
        if value is None:
            reasons.append('UNDEFINED_ENDPOINT')
        if reasons:
            nonestimable.append(dict(board=key[0],case=key[1],seed=row['seed'],
                method=row['method'],selector=row['selector'],outcome=outcome,
                primary_family=slot in core,reasons=reasons,
                expected_eligible=expected_eligible,observed_eligible=observed_eligible,
                admitted_windows=row.get('admitted_windows'),refused_windows=row.get('refused_windows')))
        elif slot in core:
            groups.setdefault(key,{}).setdefault(row['method'],{})[row['seed']]=value
    missing=expected-seen
    if missing:
        raise ValueError(f'Missing simulated arms: core={len(core-seen)}, '
                         f'selector_controls={len(controls-seen)}; examples={sorted(missing)[:5]}')
    result=[]
    for board in policy['physical_board_order']:
        for case in policy['physical']['cases']:
            result.append(family(board,case,'modeled_fpr' if case=='benign' else 'modeled_f1',
                'Whole-view simulated policy, conditional on the named acquisition',
                policy['training_seeds'],policy['core_methods'],groups.get((board,case),{}),
                simulation_ledger_sha256=index['full_case_policy_simulation.jsonl'],
                unavailable_primary_arms=[row for row in nonestimable if row['primary_family'] and
                                          (row['board'],row['case'])==(board,case)]))
    return result,dict(status='COMPLETE',
                       input_roster_complete=True,expected_rows=len(expected),observed_rows=len(seen),
                       expected_core_rows=len(core),observed_core_rows=len(core&seen),
                       expected_selector_control_rows=len(controls),observed_selector_control_rows=len(controls&seen),
                       nonestimable_runs=nonestimable,estimation=estimation_summary(result),
                       completion_scope='Every registered simulated arm is present exactly once; '
                                        'COMPLETE does not assert that every endpoint or contrast is estimable.',
                       static_detection_sha256=index['full_offline_static_detection.json'],
                       simulation_ledger_sha256=index['full_case_policy_simulation.jsonl'])


def main(output):
    path=EVIDENCE/'formal_compact_protocol.json'
    policy=read(path)
    stats=[]
    statuses={}
    for b in policy['physical_board_order']:
        rows,status=physical(b,policy)
        stats.extend(rows)
        statuses[b]=status
    rows,offline=modeled(policy)
    stats.extend(rows)
    result=dict(status='COMPLETE' if offline['status']=='COMPLETE' and
                all(s['status']=='COMPLETE' for s in statuses.values()) else 'IN_PROGRESS',
                per_position=statuses,offline=offline,families=stats,
                estimation=estimation_summary(stats),
                completion_scope='Input processing complete, with exclusions and actual pair counts retained; '
                                 'no requirement that every contrast has a confidence interval or nine pairs.',
                protocol_sha256=sha(path),script_sha256=sha(Path(__file__)),
                family_definition='Six F-MAQS contrasts for each case, primary outcome and board or modeled board contract.',
                sampling_unit='Matched seed block conditional on named acquisition. No population inference across acquisitions.')
    with output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(result['status'],len(stats),'processed Holm families')


if __name__=='__main__':
    main(Path(sys.argv[1]))
