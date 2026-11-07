[CmdletBinding()]
param([Parameter(Mandatory=$true)][ipaddress]$Address)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & .\Start-WorldLens.ps1
    & .\.venv\Scripts\python.exe scripts/wifi_gateway.py $Address --prepare
    if ($LASTEXITCODE) { throw 'Wi-Fi certificate preparation failed.' }
    Write-Host "Tester phone address: https://${Address}:8443"
    Write-Host 'Keep this terminal open during the test. Press Ctrl+C to end Wi-Fi access.'
    & .\.venv\Scripts\python.exe scripts/wifi_gateway.py $Address
} finally { Pop-Location }
