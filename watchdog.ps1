# watchdog.ps1 -- THE SENTINEL. Zero Interruption Integrity for The Descent.
#
# Responsibilities:
#   1. Watch the training process. While it runs, do nothing but heartbeat.
#   2. If it DIES without the run having completed, restart it. The checkpoint
#      carries weights + optimizer + step, so the restart RESUMES -- a crash
#      costs at most one checkpoint interval, never the run.
#   3. Never crash-loop: max 5 restarts, then stand down loudly.
#
# Completion is detected by the driver's final line in descent.out ("learned:").
# The process exiting is NOT completion -- that is exactly the failure mode
# this script exists to catch.
#
# NOTE: pure ASCII on purpose. Windows PowerShell 5.1 reads .ps1 as ANSI, and
# fancy dashes corrupt into unparseable tokens.

$ErrorActionPreference = 'Stop'
$root      = 'e:\realssabot-main (1)\realssabot-main'
$pidFile   = Join-Path $root 'descent.pid'
$log       = Join-Path $root 'watchdog.log'
$maxRestart = 5
$restarts   = 0

# Prefer the instrumented build (telemetry sidecar CSV) if it exists; it lives
# in an alternate target dir because the original exe is locked while running.
# The checkpoint format is identical across both binaries -- resume is safe.
$binInstrumented = Join-Path $root 'target2\release\atlas_train.exe'
$binCurrent      = Join-Path $root 'target\release\atlas_train.exe'

$trainArgs = @(
    '--shard', 'data/corpus/wikitext103.shard.bin',
    '--vocab', 'data/corpus/wikitext_tok.bin',
    '--steps', '5000',
    '--lr', '0.0003',
    '--batch', '4',
    '--eval-every', '2000',
    '--val-windows', '512',
    '--checkpoint', 'checkpoints/descent.bin'
)

function Log([string]$msg) {
    $line = "[{0:HH:mm:ss}] {1}" -f (Get-Date), $msg
    Add-Content -Path $log -Value $line
}

function Get-TrainPid {
    if (Test-Path $pidFile) {
        $p = Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($p) { return [int]$p }
    }
    return $null
}

function Test-Completed {
    # The driver's last words. If they are in ANY output file, the run ended
    # cleanly and there is nothing to protect.
    $outFiles = Get-ChildItem -Path $root -Filter 'descent*.out' -ErrorAction SilentlyContinue
    foreach ($f in $outFiles) {
        if (Select-String -Path $f.FullName -Pattern 'learned:' -Quiet -ErrorAction SilentlyContinue) {
            return $true
        }
    }
    return $false
}

function Start-Train {
    $bin = if (Test-Path $binInstrumented) { $binInstrumented } else { $binCurrent }
    $tag = if ($bin -eq $binInstrumented) { 'instrumented' } else { 'current' }
    $n = $script:restarts + 1
    $out = Join-Path $root "descent.r$n.out"
    $err = Join-Path $root "descent.r$n.err"
    Log "restart #$n with $tag binary -> $out"
    $p = Start-Process -FilePath $bin -ArgumentList $trainArgs `
        -WorkingDirectory $root `
        -RedirectStandardOutput $out -RedirectStandardError $err `
        -PassThru
    try { $p.PriorityClass = 'High' } catch {}
    Set-Content -Path $pidFile -Value $p.Id
    Log "respawned as PID $($p.Id) (resumes from last checkpoint)"
    return $p.Id
}

Log "watchdog online -- max $maxRestart restarts, polling every 120s"

while ($true) {
    Start-Sleep -Seconds 120

    if (Test-Completed) {
        Log "RUN COMPLETE -- velocity table delivered. Watchdog standing down."
        Remove-Item $pidFile -ErrorAction SilentlyContinue
        exit 0
    }

    $tid = Get-TrainPid
    if (-not $tid) {
        Log "FATAL: no training PID recorded and run not complete. Standing down."
        exit 1
    }

    $proc = Get-Process -Id $tid -ErrorAction SilentlyContinue
    if ($proc) {
        # Heartbeat only. CPU seconds and working set are the pulse.
        Log ("alive PID {0} - cpu {1:N0}s ws {2:N0}MB" -f $tid, $proc.CPU, ($proc.WorkingSet64/1MB))
        continue
    }

    # The process is gone and the run is not complete. That is the event.
    Log "PID $tid DIED without completing"
    $ck = Join-Path $root 'checkpoints\descent.bin'
    if (Test-Path $ck) {
        Log ("checkpoint present: {0:N0} MB - resume will continue from there" -f ((Get-Item $ck).Length/1MB))
    } else {
        Log "WARNING: no checkpoint yet - a restart would begin from step 0"
    }

    if ($restarts -ge $maxRestart) {
        Log "FATAL: $restarts restarts exhausted. Standing down - human intervention required."
        exit 1
    }
    $script:restarts++
    Start-Sleep -Seconds 30   # settle: page file, disk, thermal
    Start-Train | Out-Null
}
