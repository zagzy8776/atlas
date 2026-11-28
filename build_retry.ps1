# build_retry.ps1 -- ASCII only (PowerShell 5.1 reads .ps1 as ANSI).
# Transient os-32 file locks (Defender/indexer racing cargo's temp .rcgu.o
# writes) kill a release build occasionally. Cargo is incremental: retrying
# converges. Up to 4 attempts, then give up loudly.
$ErrorActionPreference = 'Continue'
$root = 'e:\realssabot-main (1)\realssabot-main'
Set-Location $root
$env:CARGO_TARGET_DIR = 'target2'
for ($i = 1; $i -le 4; $i++) {
    Add-Content -Path build_instrumented.log -Value "=== attempt $i ==="
    & cargo build --release --bin atlas_train *>> build_instrumented.err
    if ($LASTEXITCODE -eq 0 -and (Test-Path 'target2\release\atlas_train.exe')) {
        Add-Content -Path build_instrumented.log -Value "=== SUCCESS on attempt $i ==="
        exit 0
    }
    Start-Sleep -Seconds 10
}
Add-Content -Path build_instrumented.log -Value "=== FAILED after 4 attempts ==="
exit 1
