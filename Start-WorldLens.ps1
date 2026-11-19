[CmdletBinding()]
param()
# Starts World Lens in the background (HTTPS on all networks; run.py also starts the project MySQL) and,
# if exactly one phone is attached over USB, forwards port 8000 to it. Phones pair from the dashboard.

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$python = Join-Path $project '.venv/Scripts/python.exe'
$entry = Join-Path $project 'run.py'
$origin = 'https://127.0.0.1:8000'

function Test-WorldLens {
    # curl.exe -k: only checks that World Lens answers; the browser and phones verify the certificate.
    $reply = & curl.exe -sk --max-time 2 "$origin/api/ping" 2>$null
    return ($reply -match '"app":"worldlens"')
}

Push-Location $project
try {
    if (!(Test-WorldLens)) {
        $busy = & curl.exe -sk --max-time 2 -o NUL -w '%{http_code}' 'http://127.0.0.1:8000/' 2>$null
        if ($busy -match '^[1-5]') { throw 'Another program (or World Lens started with --local) is using port 8000. Stop it first.' }
        $proc = Start-Process $python -ArgumentList ('"' + $entry + '"') -WorkingDirectory $project -WindowStyle Hidden -PassThru -RedirectStandardOutput "$project/data/server.log" -RedirectStandardError "$project/data/server-error.log"
        for ($i = 0; $i -lt 60; $i++) {
            if ($proc.HasExited) { throw 'World Lens exited. See data/server-error.log.' }
            if (Test-WorldLens) { break }
            Start-Sleep -Seconds 1
        }
        if (!(Test-WorldLens)) { throw 'World Lens failed to start. See data/server-error.log.' }
    }
    $adb = Join-Path $env:LOCALAPPDATA 'Android/Sdk/platform-tools/adb.exe'
    if (Test-Path $adb) {
        $phones = @(& $adb devices | Where-Object { $_ -match '\sdevice$' })
        if ($phones.Count -eq 1) {
            & $adb reverse tcp:8000 tcp:8000 | Out-Null
            if ($LASTEXITCODE -eq 0) { Write-Host 'USB forwarding enabled (the phone can also use Wi-Fi).' }
        }
    }
    Write-Host "Dashboard: $origin/dashboard"
    Write-Host 'Admin code: APP_TOKEN in .env, or data/.access-code when APP_TOKEN is empty.'
    Write-Host 'Pair a phone: Dashboard -> Users -> Pair a phone, then scan the code in the app.'
} finally {
    Pop-Location
}
