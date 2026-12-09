"""Execute the three round-5 independent experiments in an isolated directory."""
import argparse, hashlib, importlib.metadata as md, json, os, shutil, subprocess, sys
from pathlib import Path
from verify_replay import verify
HASHES={'data/final_project_predictions.npy':'4f4de2dfc3a6242f1d60759181726834a3a1e8853b6336a37726a1ac505c48c4','data/final_cohort_indices.npz':'c1dea8986a87af9a5db591ebfdf6e60e9a9cde9770a70692e0fcefa58a5cc520','mjd_analysis.py':'6bdda7a3468c9ea3e05b0ed936ff24933af93819033d2030783f720298a28a73'}
SCRIPTS=['calibrate_coverage.py','stress_coverage.py','bayes_sensitivity.py']
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('repo',type=Path);p.add_argument('out',type=Path);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    repo=a.repo.resolve();out=a.out.resolve();here=Path(__file__).resolve().parent
    for f,h in HASHES.items():assert hashlib.sha256((repo/f).read_bytes()).hexdigest()==h,f'baseline hash mismatch: {f}'
    versions={k:md.version(k) for k in ('numpy','scipy','numba','llvmlite')};print('Environment:',versions,flush=True)
    for f in ['validate_gof.py',*SCRIPTS]:compile((here/f).read_text(),f,'exec')
    print('Input hashes and script syntax: PASS',flush=True)
    if a.preflight:return
    out.mkdir(parents=True,exist_ok=False)
    for f in ['validate_gof.py',*SCRIPTS]:shutil.copy2(here/f,out/f)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for f in SCRIPTS:
        print('RUN',f,flush=True)
        with (out/(Path(f).stem+'.log')).open('w') as log:subprocess.run([sys.executable,str(out/f),str(repo)],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=verify(here/'evidence',out);(out/'replay_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
