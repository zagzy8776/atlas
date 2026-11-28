<#
    setup_local_memory.ps1
    ======================
    Moves ATLAS's memory off Neon and onto the PostgreSQL instance that is already
    installed on this machine.

    WHY THIS EXISTS
    ---------------
    ATLAS retrieves memory by opening six shard connections (NEON_DB_1..NEON_DB_6)
    and pulling up to 400 candidate rows per shard, scoring them in Rust. When those
    six URLs point at Neon, every chat turn pays a ~7,000 km round trip, and the
    serverless compute cold-starts per shard. Measured: a one-word "hello" turn cost
    151s wall / 9s CPU -- i.e. it was waiting on the network, not thinking.

    Pointing the same six variables at 127.0.0.1 removes that entirely. ATLAS's
    database layer is schema-tolerant by construction:

      * `NeonDbClient::connect()` (src/human_brain.rs) issues
        `CREATE TABLE IF NOT EXISTS human_learning_vectors (...)` itself, so a brand
        new empty database is a valid target -- no manual DDL required.
      * `MemorySchema::ensure_schema` (src/memory/schema.rs) wraps
        `CREATE EXTENSION pg_trgm` and `CREATE EXTENSION vector` in `.is_ok()`. If
        pgvector is absent it logs a warning and returns false; nothing hard-fails.
      * `HumanBrainEngine::read_embedding` (src/human_brain.rs) tries five column
        encodings in order (pgvector -> BYTEA -> JSON text -> REAL[] -> FLOAT8[]), so
        even a schema mismatch degrades instead of blacking out.
      * `insert_with_typed_embedding` asks Postgres the real column type before
        binding a value.

    Therefore pgvector is an OPTIMISATION here, not a prerequisite. It only measurably
    matters around ~1M rows, and even then the fallback is `LIMIT 400` + Rust cosine
    against a local socket, which is far faster than a remote ANN index was.

    SAFETY
    ------
    Creating the role and databases needs superuser rights, and this cluster uses
    `scram-sha-256`, so we cannot log in without a password. The script therefore
    temporarily adds a localhost-only `trust` rule to pg_hba.conf, does its work, and
    restores the original file in a `finally` block -- so the original is restored
    even if we throw partway through. The window only ever exposes 127.0.0.1/::1.

    ATLAS does NOT get your `postgres` superuser password. It gets its own `atlas`
    role, owning only its own six databases.

    IDEMPOTENT: safe to re-run. It reuses the password already recorded in .env
    unless you pass -Password.

    USAGE
    -----
        pwsh -File setup_local_memory.ps1                 # must be elevated
        pwsh -File setup_local_memory.ps1 -Password '...' # use a specific password
#>
[CmdletBinding()]
param(
    [string] $PgBin     = 'C:\Program Files\PostgreSQL\18\bin',
    [string] $PgData    = 'C:\Program Files\PostgreSQL\18\data',
    [int]    $PgPort    = 5432,
    [string] $PgHost    = '127.0.0.1',
    [string] $SuperUser = 'postgres',
    [string] $RoleName  = 'atlas',
    [string] $Password,
    [int]    $ShardCount = 6,
    [string] $DbPrefix   = 'atlas_shard_',
    [string] $EnvPath
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ScriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
if (-not $EnvPath) { $EnvPath = Join-Path $ScriptRoot '.env' }

$Psql   = Join-Path $PgBin 'psql.exe'
$PgCtl  = Join-Path $PgBin 'pg_ctl.exe'
$HbaPath = Join-Path $PgData 'pg_hba.conf'
$Marker  = '# === ATLAS TEMPORARY BOOTSTRAP'

function Write-Section { param([string] $Text) Write-Host "`n=== $Text ===" -ForegroundColor Cyan }
function Write-Ok      { param([string] $Text) Write-Host "  [ok]   $Text" -ForegroundColor Green }
function Write-Warn2   { param([string] $Text) Write-Host "  [warn] $Text" -ForegroundColor Yellow }
function Write-Fail    { param([string] $Text) Write-Host "  [fail] $Text" -ForegroundColor Red }

function Assert-Admin {
    $isAdmin = ([Security.Principal.WindowsPrincipal] `
        [Security.Principal.WindowsIdentity]::GetCurrent()
    ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin) {
        throw 'This script must run from an elevated (Administrator) PowerShell. pg_hba.conf lives under Program Files.'
    }
}

function Invoke-Psql {
    <#
        Runs one psql statement and throws on failure.
        PGPASSWORD is set for the child process and always restored.
    #>
    param(
        [Parameter(Mandatory)] [string] $Database,
        [Parameter(Mandatory)] [string] $Sql,
        [string] $User = $SuperUser,
        [string] $Pw   = ''
    )
    $previous = [Environment]::GetEnvironmentVariable('PGPASSWORD')
    [Environment]::SetEnvironmentVariable('PGPASSWORD', $Pw)
    try {
        # SQL goes in over stdin (-f -) rather than -c, for two reasons:
        #   1. the generated password never appears in the process command line,
        #   2. psql -c wraps multiple statements in ONE transaction, and
        #      CREATE DATABASE cannot run inside a transaction block.
        $psqlArgs = @(
            '-h', $PgHost, '-p', "$PgPort", '-U', $User, '-d', $Database,
            '-X', '-q', '-t', '-A', '-v', 'ON_ERROR_STOP=1', '-f', '-'
        )
        $output = $Sql | & $Psql @psqlArgs 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "psql failed (db=$Database user=$User):`n    " + ($output -join "`n    ")
        }
        return ($output -join "`n")
    } finally {
        [Environment]::SetEnvironmentVariable('PGPASSWORD', $previous)
    }
}

function New-UrlSafePassword {
    <#
        URL-safe alphabet on purpose: the password is embedded in a
        postgresql:// URL, so '@', ':', '/', '?', '#' and '%' would need escaping
        and would make the .env entry fragile to hand-edit.
    #>
    param([int] $Length = 40)
    $alphabet = 'abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789'.ToCharArray()
    -join (1..$Length | ForEach-Object { $alphabet | Get-Random })
}

function Get-AtlasPasswordFromEnv {
    <#
        Reuses the password a previous run recorded, so re-running this script does
        not silently invalidate a running ATLAS.
    #>
    param([string] $Path)
    if (-not (Test-Path $Path)) { return $null }
    $pattern = "^NEON_DB_1=postgresql://$([regex]::Escape($RoleName)):([^@]+)@"
    $match = Select-String -Path $Path -Pattern $pattern -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($match) { return $match.Matches[0].Groups[1].Value }
    return $null
}

function Set-EnvShardUrls {
    <#
        Rewrites NEON_DB_1..NEON_DB_N in place, preserving every other line and the
        file's original newline style. The variable NAMES stay NEON_DB_* deliberately
        -- src/human_brain.rs reads exactly those six names, so this is a pure
        configuration change with no code churn.
    #>
    param([string] $Path, [string[]] $Urls)

    $raw   = Get-Content -Path $Path -Raw
    $eol   = if ($raw -match "`r`n") { "`r`n" } else { "`n" }
    $lines = $raw -split "`r?`n"

    $written = New-Object 'System.Collections.Generic.HashSet[int]'
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^NEON_DB_(\d+)\s*=') {
            $index = [int] $Matches[1]
            if ($index -ge 1 -and $index -le $Urls.Count) {
                $lines[$i] = "NEON_DB_$index=$($Urls[$index - 1])"
                [void] $written.Add($index)
            }
        }
    }

    $missing = @()
    for ($index = 1; $index -le $Urls.Count; $index++) {
        if (-not $written.Contains($index)) { $missing += "NEON_DB_$index=$($Urls[$index - 1])" }
    }
    if ($missing.Count -gt 0) {
        if ($lines[-1] -ne '') { $lines += '' }
        $lines += '# --- Local memory shards, written by setup_local_memory.ps1 ---'
        $lines += $missing
    }

    Set-Content -Path $Path -Value ($lines -join $eol) -NoNewline -Encoding utf8
}

function Test-TcpPort {
    param([string] $TargetHost, [int] $Port, [int] $TimeoutMs = 2500)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $task = $client.ConnectAsync($TargetHost, $Port)
        if (-not $task.Wait($TimeoutMs)) { return $false }
        return $client.Connected
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

# ===========================================================================
# Main
# ===========================================================================
Assert-Admin
Write-Section 'Preconditions'

foreach ($tool in @($Psql, $PgCtl)) {
    if (-not (Test-Path $tool)) { throw "Missing PostgreSQL tool: $tool" }
}
if (-not (Test-Path $HbaPath)) {
    throw "Missing pg_hba.conf at $HbaPath - pass the correct -PgData."
}
Write-Ok "psql / pg_ctl found in $PgBin"
Write-Ok "data directory: $PgData"

$service = Get-Service -Name 'postgresql*' -ErrorAction SilentlyContinue |
    Where-Object { $_.Status -eq 'Running' } | Select-Object -First 1
if (-not $service) { throw 'No running postgresql service was found.' }
Write-Ok "service running: $($service.Name)"

if (-not (Test-TcpPort -TargetHost $PgHost -Port $PgPort)) {
    throw "Nothing is listening on ${PgHost}:$PgPort"
}
Write-Ok "TCP ${PgHost}:$PgPort reachable"

# Resolve the password: explicit -Password wins, else reuse whatever .env already
# records, else generate. Reuse is what makes a re-run non-destructive.
$reusedPassword = $false
if (-not $Password) {
    $Password = Get-AtlasPasswordFromEnv -Path $EnvPath
    if ($Password) { $reusedPassword = $true }
}
if (-not $Password) { $Password = New-UrlSafePassword -Length 40 }
if ($reusedPassword) {
    Write-Ok 'reusing the atlas password already recorded in .env'
} else {
    Write-Ok 'using a generated 40-character URL-safe password'
}

$backupPath   = "$HbaPath.atlas-original"
$originalHash = $null

try {
    # -----------------------------------------------------------------------
    # 1) Pristine backup. Created only once, so a re-run can never overwrite the
    #    true original with an already-patched file.
    # -----------------------------------------------------------------------
    Write-Section 'Patching pg_hba.conf (temporary, localhost only)'
    if (-not (Test-Path $backupPath)) {
        Copy-Item $HbaPath $backupPath -Force
        Write-Ok "backed up original -> $backupPath"
    } else {
        Write-Ok "pristine backup already present: $backupPath"
    }
    $originalHash = (Get-FileHash $backupPath -Algorithm SHA256).Hash
    Write-Ok "original sha256 = $originalHash"

    $hba = Get-Content -Path $HbaPath -Raw

    if ($hba -match [regex]::Escape($Marker)) {
        Write-Warn2 'temporary trust rule is already present; skipping the patch'
    } else {
        $eol = if ($hba -match "`r`n") { "`r`n" } else { "`n" }
        $block = @(
            "$Marker -- localhost-only, removed when this script exits ===
host    all             all             127.0.0.1/32            trust
host    all             all             ::1/128                 trust
# === END ATLAS TEMPORARY BOOTSTRAP ===
"
        ) -join ''
        $block = $block -replace "`r?`n", $eol

        # Anchor on the existing IPv4 host rule so ours lands as the FIRST match.
        # pg_hba.conf is first-match-wins, so line order is what grants access.
        $rx      = [regex]::new('(?m)^(\s*host\s+all\s+all\s+127\.0\.0\.1/32\s+\S+)')
        $patched = $rx.Replace($hba, ($block + '$1'), 1)
        if ($patched -eq $hba) {
            throw 'Could not find the IPv4 host rule in pg_hba.conf to anchor against.'
        }
        Set-Content -Path $HbaPath -Value $patched -NoNewline -Encoding ascii
        Write-Ok 'inserted the temporary localhost trust rule'
    }

    # 2) Reload. pg_hba.conf is re-read on SIGHUP, so no restart is needed.
    & $PgCtl reload -D $PgData *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Warn2 'pg_ctl reload failed; restarting the service instead'
        Restart-Service $service.Name -Force
    }
    Start-Sleep -Milliseconds 800
    Write-Ok 'server reloaded'

    # -----------------------------------------------------------------------
    # 3) Role. ATLAS gets its own account rather than the postgres superuser.
    # -----------------------------------------------------------------------
    Write-Section "Provisioning role '$RoleName'"
    $escapedPw = $Password.Replace("'", "''")

    $roleExists = (Invoke-Psql -Database 'postgres' `
        -Sql "SELECT 1 FROM pg_roles WHERE rolname = '$RoleName'").Trim()

    if ($roleExists -eq '1') {
        Invoke-Psql -Database 'postgres' -Sql "ALTER ROLE $RoleName WITH LOGIN" | Out-Null
        Write-Ok "role '$RoleName' already existed"
    } else {
        Invoke-Psql -Database 'postgres' -Sql "CREATE ROLE $RoleName LOGIN" | Out-Null
        Write-Ok "created role '$RoleName'"
    }
    Invoke-Psql -Database 'postgres' `
        -Sql "ALTER ROLE $RoleName WITH LOGIN PASSWORD '$escapedPw'" | Out-Null
    Write-Ok 'password set'

    # -----------------------------------------------------------------------
    # 4) One database per shard. Six, because src/human_brain.rs indexes shards
    #    as byte-sum(phrase) % 6 and refuses to start on a partial set. Keeping
    #    them as six separate databases preserves that sharding semantically.
    # -----------------------------------------------------------------------
    Write-Section "Provisioning $ShardCount shard databases"
    for ($index = 1; $index -le $ShardCount; $index++) {
        $dbName = "$DbPrefix$index"

        $dbExists = (Invoke-Psql -Database 'postgres' `
            -Sql "SELECT 1 FROM pg_database WHERE datname = '$dbName'").Trim()
        if ($dbExists -eq '1') {
            Write-Ok "$dbName already exists"
        } else {
            Invoke-Psql -Database 'postgres' `
                -Sql "CREATE DATABASE $dbName OWNER $RoleName" | Out-Null
            Write-Ok "$dbName created (owner $RoleName)"
        }
    }
} finally {
    # -----------------------------------------------------------------------
    # ALWAYS restore, even on failure. This is the entire reason the script has
    # this shape: the trust rule must never outlive the run.
    # -----------------------------------------------------------------------
    if (Test-Path $backupPath) {
        Write-Section 'Restoring pg_hba.conf'
        Copy-Item $backupPath $HbaPath -Force
        & $PgCtl reload -D $PgData *> $null
        if ($LASTEXITCODE -ne 0) {
            Restart-Service $service.Name -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Milliseconds 600
        $restoredHash = (Get-FileHash $HbaPath -Algorithm SHA256).Hash
        if ($restoredHash -eq $originalHash) {
            Write-Ok "restored and verified byte-for-byte (sha256 $restoredHash)"
        } else {
            Write-Fail "RESTORE MISMATCH - expected $originalHash, got $restoredHash"
            Write-Fail "restore manually: Copy-Item '$backupPath' '$HbaPath' -Force"
        }
    }
}

# ---------------------------------------------------------------------------
# 5) Prove the role can actually log in, one database at a time. This exercises
#    the exact protocol ATLAS uses: scram-sha-256 over TCP.
# ---------------------------------------------------------------------------
Write-Section "Verifying $RoleName can log in"

$urls = @()
foreach ($index in 1..$ShardCount) {
    $dbName   = "$DbPrefix$index"
    $identity = Invoke-Psql -Database $dbName -User $RoleName -Pw $Password `
        -Sql "SELECT current_user || '@' || current_database()"
    Write-Ok "$dbName -> $($identity.Trim())"

    $urls += "postgresql://${RoleName}:$Password@${PgHost}:${PgPort}/${dbName}?sslmode=disable"
}

# ---------------------------------------------------------------------------
# 6) Point ATLAS at them. Variable names stay NEON_DB_* because that is what
#    src/human_brain.rs reads; renaming would be code churn for no benefit.
# ---------------------------------------------------------------------------
Write-Section 'Updating .env'
if (-not (Test-Path $EnvPath)) {
    throw "No .env found at $EnvPath - refusing to guess. Create it first."
}
Copy-Item $EnvPath "$EnvPath.atlas-backup" -Force
Write-Ok ".env backed up -> $EnvPath.atlas-backup"

Set-EnvShardUrls -Path $EnvPath -Urls $urls
Write-Ok "NEON_DB_1..NEON_DB_$ShardCount now point at ${PgHost}:${PgPort}"

# ---------------------------------------------------------------------------
# 7) Summary
# ---------------------------------------------------------------------------
Write-Section 'Done'
Write-Host "  ATLAS memory is now local PostgreSQL 18 at ${PgHost}:${PgPort}." -ForegroundColor White
Write-Host "  Role       : $RoleName  (NOT the postgres superuser)"
Write-Host "  Databases  : ${DbPrefix}1 .. ${DbPrefix}$ShardCount"
Write-Host ''
Write-Host '  Talk to it with:' -ForegroundColor White
Write-Host '      cargo run --bin realssa-engine -- --chat'
Write-Host ''
Write-Host '  The tables are created by ATLAS itself on first connect' -ForegroundColor DarkGray
Write-Host '  (CREATE TABLE IF NOT EXISTS inside NeonDbClient::connect), so the' -ForegroundColor DarkGray
Write-Host '  databases legitimately start empty and fill as the brain remembers.' -ForegroundColor DarkGray
Write-Host ''
Write-Host '  pgvector is NOT installed in this cluster. That is handled:' -ForegroundColor Yellow
Write-Host '  MemorySchema::ensure_schema logs a warning and returns false, and' -ForegroundColor Yellow
Write-Host '  retrieval uses the LIMIT 400 + in-Rust cosine scan path. Over a local' -ForegroundColor Yellow
Write-Host '  socket that is sub-millisecond. Add pgvector only past ~1M rows.' -ForegroundColor Yellow
Write-Host ''
Write-Host '  ATTENTION: ATLAS_INGESTION is currently frozen, so the brain will' -ForegroundColor Yellow
Write-Host '  refuse to WRITE new memories. It will talk, but not learn, until you' -ForegroundColor Yellow
Write-Host '  set ATLAS_INGESTION=open in .env. That gate was set deliberately.' -ForegroundColor Yellow



