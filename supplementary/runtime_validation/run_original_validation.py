"""Run frozen DSC291 revision in an isolated directory with actual project dependencies.
Usage: python run_original_validation.py BASELINE.zip OVERLAY.zip NEW_OUTPUT_DIR
Never modifies either input ZIP or uploads anything. Requires requirements.txt packages.
"""
import argparse, csv, hashlib, importlib.metadata as md, json, os, pathlib, shutil, subprocess, sys, zipfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline',type=pathlib.Path); p.add_argument('overlay',type=pathlib.Path); p.add_argument('out',type=pathlib.Path); p.add_argument('--preflight',action='store_true'); args=p.parse_args()
packages=['numpy','scipy','matplotlib','pandas','iminuit','emcee','nbformat','nbconvert','ipykernel']
missing=[]
for name in packages:
    try: print(name,md.version(name))
    except md.PackageNotFoundError: missing.append(name)
for path in (args.baseline,args.overlay):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None, f'corrupt ZIP: {path}'
        for f in z.infolist():
            q=pathlib.PurePosixPath(f.filename)
            if q.is_absolute() or '..' in q.parts: raise ValueError(f'unsafe ZIP path: {q}')
        print(path.name,'archive CRC passed', 'comment:',z.comment.decode(errors='replace'))
if missing: sys.exit('BLOCKED: missing '+', '.join(missing)+'; install project requirements before running.')
if args.preflight: sys.exit(0)
out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(args.baseline) as z: z.extractall(out/'baseline')
root=out/'baseline'/'DSC291Final-main'
assert root.is_dir(), 'unexpected baseline directory'
shutil.copytree(root,out/'work'); work=out/'work'
with zipfile.ZipFile(args.overlay) as z: z.extractall(work)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
expected={'final_project_predictions.npy':'4f4de2dfc3a6242f1d60759181726834a3a1e8853b6336a37726a1ac505c48c4','final_cohort_indices.npz':'c1dea8986a87af9a5db591ebfdf6e60e9a9cde9770a70692e0fcefa58a5cc520'}
for name,h in expected.items(): assert sha(work/'data'/name)==h, name
assert sha(work/'mjd_analysis.py')==sha(root/'mjd_analysis.py'), 'core changed unexpectedly'
(out/'environment.json').write_text(json.dumps({k:md.version(k) for k in packages}|{'python':sys.version,'executable':sys.executable},indent=2))
# Isolated kernel ensures notebook uses the very same Python interpreter.
ks=out/'jupyter'/'kernels'/'dsc291-validation'; ks.mkdir(parents=True)
(ks/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'DSC291 validation','language':'python'}))
env=dict(os.environ,JUPYTER_PATH=str(out/'jupyter')+os.pathsep+os.environ.get('JUPYTER_PATH',''),PYTHONPATH=str(work),MPLBACKEND='Agg')
def run(label,argv):
    print('RUN',label,flush=True)
    with (out/(label+'.log')).open('w') as f:
        subprocess.run([sys.executable,*argv],cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('FINISHED',label,flush=True)
run('build',['build_notebook.py'])
# Delete only archived generated figures/tables in this isolated work copy.
# This prevents stale outputs from being mistaken for successful regeneration.
expected_figures={p.name for p in (root/'figures').iterdir() if p.is_file() and p.suffix in ('.pdf','.csv')}
for name in expected_figures:
    (work/'figures'/name).unlink(missing_ok=True)
# Validation-only instrumentation: count every Minuit result returned by M.fit,
# including the internal fits inside sensitivity/profile-limit functions.
import nbformat
shutil.copy2(pathlib.Path(__file__).with_name('fit_audit.py'),work/'fit_audit.py')
nb_original=nbformat.read(work/'final_analysis.ipynb',as_version=4)
nb_audit=nbformat.read(work/'final_analysis.ipynb',as_version=4)
first=next(c for c in nb_audit.cells if c.cell_type=='code')
first.source=first.source.replace('import mjd_analysis as M','import mjd_analysis as M\nfrom fit_audit import install as _install_fit_audit\n_save_fit_audit = _install_fit_audit(M, '+repr(str(out/'fit_audit.json'))+')',1)
nb_audit.cells.append(nbformat.v4.new_code_cell('_save_fit_audit()'))
nbformat.write(nb_audit,work/'validation_analysis.ipynb')
run('notebook',['-m','nbconvert','--to','notebook','--execute','--inplace','--ExecutePreprocessor.timeout=-1','--ExecutePreprocessor.kernel_name=dsc291-validation','validation_analysis.ipynb'])
nb_executed=nbformat.read(work/'validation_analysis.ipynb',as_version=4)
# Retain the untouched audit notebook as evidence; produce a separate notebook
# with its original cell sources and actual execution outputs, pending review.
assert len(nb_executed.cells)==len(nb_original.cells)+1
for c,orig in zip(nb_executed.cells,nb_original.cells):
    c.source=orig.source
nb_executed.cells.pop()
nbformat.write(nb_executed,work/'final_analysis.ipynb')
missing_figures=sorted(name for name in expected_figures if not (work/'figures'/name).is_file() or (work/'figures'/name).stat().st_size==0)
assert not missing_figures, f'missing regenerated outputs: {missing_figures}'
fit_audit=json.loads((out/'fit_audit.json').read_text())
assert fit_audit['total']>0, 'fit instrumentation did not run'
print('Fit audit:',fit_audit,flush=True)
nb=json.loads((work/'final_analysis.ipynb').read_text())
for i,cell in enumerate(nb['cells']):
    if cell['cell_type']=='code':
        assert cell['execution_count'] is not None,f'cell {i} not executed'
        assert not any(o['output_type']=='error' for o in cell['outputs']),f'cell {i} error'
for s in ('diagnose','integer','paired'): run(s,['supplementary/'+s+'.py'])
shutil.copy2(pathlib.Path(__file__).with_name('original_multiseed.py'),work/'original_multiseed.py')
run('original_multiseed',['original_multiseed.py'])
def summary(path):
    with path.open(newline='',encoding='utf-8') as f:return {r['quantity']:r['value'] for r in csv.DictReader(f)}
a=summary(root/'figures'/'summary.csv'); b=summary(work/'figures'/'summary.csv')
(out/'summary_comparison.json').write_text(json.dumps({k:{'baseline':a.get(k),'rerun':b.get(k),'exact_display_match':a.get(k)==b.get(k)} for k in sorted(a.keys()|b.keys())},ensure_ascii=False,indent=2))
print('Execution completed; REVIEW logs, summary_comparison.json, systematics, fit validity and all regenerated figures before accepting. No automatic scientific acceptance or remote changes.')
