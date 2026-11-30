#!/usr/bin/env python3
"""Run a short demonstration or an original full coursework workflow."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT=Path(__file__).resolve().parent
PROJECTS={
    'reentry':'01-atmospheric-reentry',
    'electrostatics':'02-electrostatics',
    'traffic':'03-stochastic-traffic',
    'gauss':'04-gauss-map',
}

class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,text):
        for stream in self.streams: stream.write(text)
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()

def load_module(project):
    path=ROOT/PROJECTS[project]/'src/simulation.py'
    name='portfolio_'+project
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module,path

def demo(module,project):
    """Change only demonstration settings; retain the source algorithms."""
    if project=='reentry':
        module.validate_parameters()
        module.run_parts_a_b()
        return {'workflow':'trajectory comparison','DT':module.DT}
    if project=='electrostatics':
        module.N=20
        module.TOLERANCE=1e-6
        module.validate_parameters()
        module.run_geometry_plots()
        return {'workflow':'three SOR geometry plots','N':20,'tolerance':1e-6}
    if project=='traffic':
        module.L=100
        module.EQUILIBRATION_SWEEPS=2048
        module.MEASUREMENT_SWEEPS=8192
        module.RUN_SINGLE_SIMULATION=True
        module.RUN_PARTS_A_B=False
        module.RUN_PART_C=False
        module.RUN_PART_D=False
        module.RUN_EQUILIBRATION_CHECKS=False
        module.validate_parameters()
        result=module.run_single_simulation()
        Path('simulation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        assert result['conservation_error']==0
        return {'workflow':'single periodic-chain simulation','L':100,'equilibration':2048,'measurement_sweeps':8192,'seed':module.BASE_SEED}
    if project=='gauss':
        from functools import partial
        module.N_BETA=300
        module.TRANSIENT=400
        module.KEEP=64
        # The archived function binds its defaults at import time. Pass the
        # demo settings explicitly while leaving its implementation unchanged.
        module.trajectory=partial(module.trajectory,transient=400,keep=64)
        module.bifurcation(4.9)
        module.test_roots()
        return {'workflow':'reduced bifurcation diagram and root-solver validation','N_BETA':300,'TRANSIENT':400,'KEEP':64}
    raise ValueError(project)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',choices=PROJECTS)
    parser.add_argument('--mode',choices=['demo','full'],default='demo',help='demo is a short illustration; full runs the original coursework workflow')
    parser.add_argument('--show',action='store_true',help='open plot windows as well as saving files')
    args=parser.parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use('Agg')
    module,path=load_module(args.project)
    module.SHOW_PLOTS=args.show
    output=ROOT/'outputs'/PROJECTS[args.project]/args.mode
    output.mkdir(parents=True,exist_ok=True)
    previous=Path.cwd()
    started=time.perf_counter()
    record={'project':args.project,'mode':args.mode,'python':platform.python_version(),
            'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'versions':{}}
    for package in ('numpy','matplotlib','numba','mpmath'):
        try: record['versions'][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: pass
    os.chdir(output)
    # Existing coursework scripts use these relative paths for saved outputs.
    if args.project=='traffic':
        module.OUTPUT_DIRECTORY='.'
    elif args.project=='gauss':
        module.OUTPUT_DIR=output
    try:
        with (output/'console.txt').open('w',encoding='utf-8') as log:
            with redirect_stdout(Tee(sys.stdout,log)):
                print(f'Project: {args.project}; mode: {args.mode}')
                if args.mode=='demo':
                    print('Short demonstration: this does not reproduce the complete report or validation suite.')
                    record['settings']=demo(module,args.project)
                else:
                    print('Full original workflow. Larger parameter sweeps can take substantially longer.')
                    module.main()
                record['status']='completed'
    except BaseException as exc:
        record['status']='failed'
        record['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        record['runtime_seconds']=time.perf_counter()-started
        (output/'execution.json').write_text(json.dumps(record,indent=2)+'\n')
        os.chdir(previous)
    import matplotlib.pyplot as plt
    plt.close('all')
    print(f'Files saved in {output}')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
