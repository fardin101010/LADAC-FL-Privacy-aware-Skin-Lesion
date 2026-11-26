$ErrorActionPreference = 'Stop'
# Run from the existing project root. No original files are replaced.
$script = 'revision_v2\supplement.py'
$common = @('--methods','scaffold','adaptive','--rounds','30','--lr','0.003','--seeds','42','43','44','--final-test')
function Run-Experiment { param([string[]]$Extra) & python $script @common @Extra; if ($LASTEXITCODE -ne 0) { throw 'Experiment failed; inspect terminal before rerunning.' } }
Run-Experiment -Extra @('--alpha','0.5','--clients','10','--weighted')
Run-Experiment -Extra @('--alpha','0.1')
Run-Experiment -Extra @('--alpha','0.1','--weighted','--live-bn')
Run-Experiment -Extra @('--alpha','0.1','--weighted','--equal-steps')
& python revision_v2\privacy_demo.py
if ($LASTEXITCODE -ne 0) { throw 'Privacy demo failed' }
