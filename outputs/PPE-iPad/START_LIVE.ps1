param([Parameter(Mandatory)][System.Net.IPAddress]$iPadAddress, [int]$Port = 8766,
      [string]$Address, [string]$CertificateDirectory)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$desktop = [Environment]::GetFolderPath('Desktop')
$python = Join-Path $desktop 'PPE_team\runtime\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'PPE_team runtime not found on the Desktop.' }
if (!$Address) { $Address = & $python -B -c 'import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(("192.0.2.1",9)); print(s.getsockname()[0]); s.close()' }
if (!$CertificateDirectory) { $CertificateDirectory = Join-Path $env:TEMP 'PPE-iPad\https' }
$main = Join-Path $PSScriptRoot 'server.py'
$pin = Join-Path $CertificateDirectory 'address.txt'
$expires = Join-Path $CertificateDirectory 'expires.txt'
$ca = Join-Path $CertificateDirectory 'ipad-certificate.cer'
$cert = Join-Path $CertificateDirectory 'server.pem'
$key = Join-Path $CertificateDirectory 'server-key.pem'
$ready = (Test-Path -LiteralPath $pin) -and (Test-Path -LiteralPath $expires) -and (Test-Path -LiteralPath $cert) -and (Test-Path -LiteralPath $key) -and (Test-Path -LiteralPath $ca)
if (!$ready -or (Get-Content -LiteralPath $pin -Raw) -ne $Address -or [DateTimeOffset]::UtcNow -gt [DateTimeOffset]::Parse((Get-Content -LiteralPath $expires -Raw)).AddHours(-1)) {
  & (Join-Path $PSScriptRoot 'New-LocalCertificate.ps1') -Address $Address -Destination $CertificateDirectory
}
Write-Host "iPad certificate file: $ca"
& $python $main --client-ip $iPadAddress --port $Port --cert $cert --key $key
exit $LASTEXITCODE
