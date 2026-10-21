"""Clarify resumed-run wall-time/commit lineage; never alter policy or metrics."""
import json
from pathlib import Path
import torch
from training.repair import train_only_netgate as g


def main():
    doc=g.DOC;root=g.ROOT;m=g.m
    complete=json.loads((root/'COMPLETE.json').read_text())
    opening=json.loads((root/'TRAIN_OPEN.json').read_text())
    registry=json.loads((root/'GATE_REGISTRY_LOCK.json').read_text())
    step_seconds=0.;fit_seconds=[]
    for fit in registry['fits']:
        history=json.loads((root/f'fit_seed{fit["seed"]}'/'HISTORY.json').read_text())
        step_seconds+=sum(x['seconds'] for x in history)
        fit_seconds.append(dict(seed=fit['seed'],recorded_fit_invocation_seconds=fit['seconds'],
            scope='resumed steps11..20 plus re-query checks' if fit['seed']==33 else 'full fit invocation'))
    old=Path('artifacts/options_train_only_netgate_20261017/run');old_steps=0.;counts={}
    for seed in [11,22]:
        files=sorted((old/f'fit_seed{seed}').glob('step*.pt'))
        if files:
            cp=torch.load(files[-1],weights_only=False,map_location='cpu')
            counts[str(seed)]=cp['step'];old_steps+=sum(x['seconds'] for x in cp['history'])
    receipt=dict(resumed_invocation_seconds=complete['seconds'],recorded_selected_attempt_all_seed_step_seconds=step_seconds,
        per_fit_invocation=fit_seconds,discarded_technical_attempt_recorded_step_seconds=old_steps,
        discarded_technical_attempt_last_steps=counts,total_active_wall_across_interruptions='UNKNOWN_NOT_CONTINUOUSLY_MEASURED',
        original_train_open_git_sha=opening['git_sha'],resume_git_sha=complete['git_sha'],
        initial_preregistration_git_sha='0f4fc626e0b98c3a365ee21ac33483c9574ecce2',
        serialization_repair_git_sha='ce73f31efd1f3eefbccabf80f327fda1c4c5b4df',
        note='Do not add overlapping invocation and step times. The reported COMPLETE timer belongs to the final resumed invocation, not all work since October17.')
    m.write(doc/'RUNTIME_LINEAGE.json',receipt)
    report=doc/'REPORT.md';original=report.read_text(encoding='utf-8')
    m.write(doc/'REPORT_GENERATED_BEFORE_RESUME_CLARIFICATION.md',original)
    corrected=original.replace(f'Source/spec/config commit {complete["git_sha"]};',
        f'Initial preregistration/code commit0f4fc626e0b98c3a365ee21ac33483c9574ecce2; native-type repair lock {opening["git_sha"]}; resumed execution commit {complete["git_sha"]};')
    oldtext=f'Runner reported runtime {complete["seconds"]:.3f}s, including all fits, joint parity, one evaluation, bootstrap and input checks; per-fit/step runtimes retained.'
    newtext=f'Final resumed invocation runtime {complete["seconds"]:.3f}s includes input checks, the unfinished seed33 steps, seeds44/55, remaining joint parity, the sole evaluation and bootstrap. Seeds11/22 were reused from completed fits. Recorded step-level time over all5 seeds is {step_seconds:.3f}s; it overlaps invocation timers and must not be added to them. Total active wall time across interruptions was not continuously measured and is UNKNOWN. The preserved, discarded serialization attempt recorded {old_steps:.3f}s of step work separately. RUNTIME_LINEAGE.json gives each timer scope and commit lineage.'
    assert oldtext in corrected;corrected=corrected.replace(oldtext,newtext)
    corrected+='\n\nSaved optimizer resume verification is in RESUME_VERIFICATION.json: one recorded TRAIN update per seed is restored and reproduced exactly; this is not another evaluation or checkpoint selection. Overlapping steps of the metadata-repair restart are also checked for identical parameters, objective and validation metrics.\n'
    report.write_text(corrected,encoding='utf-8',newline='')
    oldmanifest=doc/'OUTPUT_MANIFEST.json'
    m.write(doc/'OUTPUT_MANIFEST_BEFORE_RESUME_CLARIFICATION.json',oldmanifest.read_text())
    namespace=Path('artifacts/options_train_only_netgate_20261017')
    paths=[p for p in [*doc.rglob('*'),*namespace.rglob('*')] if p.is_file() and '__pycache__' not in p.parts and p!=oldmanifest]
    hashes={str(p):m.sha256(p) for p in paths}
    oldmanifest.write_text(json.dumps(hashes,indent=2),encoding='utf-8',newline='')
    print('Runtime/commit lineage clarified; metrics and policy unchanged; manifest refreshed')


if __name__=='__main__':main()
