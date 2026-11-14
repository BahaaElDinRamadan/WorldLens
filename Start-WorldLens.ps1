[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$python = Join-Path $project '.venv/Scripts/python.exe'
$entry = Join-Path $project 'run.py'
$mysqlIni = Join-Path $project 'data/mysql.ini'
$origin = 'http://127.0.0.1:8000'

Push-Location $project
try {
    $settings = & $python -c "import json; from server.config import Settings; s=Settings(); print(json.dumps([s.mysql_host,s.mysql_port]))" | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { throw 'Could not read project settings.' }
    function Test-Database {
        & $python -c @'
import pymysql
from server.config import Settings
s = Settings()
try:
    pymysql.connect(host=s.mysql_host, port=s.mysql_port, user=s.mysql_user,
                    password=s.mysql_password, database=s.mysql_database, connect_timeout=2).close()
except pymysql.OperationalError as exc:
    if exc.args[0] == 2003:
        raise SystemExit(1)
    raise
'@
        return $LASTEXITCODE -eq 0
    }
    if (!(Test-Database)) {
        if ($settings[0] -ne '127.0.0.1' -or $settings[1] -ne 33316 -or !(Test-Path $mysqlIni)) {
            throw 'Cannot connect to the configured MySQL database. Check the MYSQL_* settings.'
        }
        $binary = 'C:/Program Files/MySQL/MySQL Server 9.6/bin/mysqld.exe'
        Start-Process $binary -ArgumentList ('"--defaults-file=' + $mysqlIni + '"') -WindowStyle Hidden
        for ($i = 0; $i -lt 10; $i++) {
            Start-Sleep -Seconds 1
            if (Test-Database) { break }
        }
        if (!(Test-Database)) { throw 'MySQL startup failed. See data/mysql-error.log.' }
    }
    $codeFile = Join-Path $project 'data/.access-code'
    try { $existing = Invoke-RestMethod "$origin/openapi.json" -TimeoutSec 2 } catch { $existing = $null }
    if ($existing -and $existing.info.title -ne 'World Lens') { throw 'Another application is listening on port 8000.' }
    if (!$existing) {
        $proc = Start-Process $python -ArgumentList ('"' + $entry + '"') -WorkingDirectory $project -WindowStyle Hidden -PassThru -RedirectStandardOutput "$project/data/server.log" -RedirectStandardError "$project/data/server-error.log"
        for ($i = 0; $i -lt 30; $i++) {
            if ($proc.HasExited) { throw 'World Lens exited. See data/server-error.log.' }
            try { $existing = Invoke-RestMethod "$origin/openapi.json" -TimeoutSec 2; break } catch { Start-Sleep -Seconds 1 }
        }
        if ($existing.info.title -ne 'World Lens') { throw 'World Lens failed to start. See data/server-error.log.' }
    }
    $adb = Join-Path $env:LOCALAPPDATA 'Android/Sdk/platform-tools/adb.exe'
    if (Test-Path $adb) {
        $phones = @(& $adb devices | Where-Object { $_ -match '\sdevice$' })
        if ($phones.Count -eq 1) {
            & $adb reverse tcp:8000 tcp:8000 | Out-Null
            if ($LASTEXITCODE -eq 0) { Write-Host 'USB API forwarding enabled.' }
        }
    }
    Write-Host "Dashboard: $origin/dashboard"
    Write-Host "Access code: APP_TOKEN in .env, or $codeFile when APP_TOKEN is empty."
} finally {
    Pop-Location
}
