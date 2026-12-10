param(
  [Parameter(Mandatory)][System.Net.IPAddress]$Address,
  [Parameter(Mandatory)][string]$Destination
)

$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'Run this script in PowerShell 7.' }
$directory = (New-Item -ItemType Directory -Path $Destination -Force).FullName
$id = [Guid]::NewGuid().ToString('N').Substring(0, 8)
$rootKey = [System.Security.Cryptography.RSA]::Create(2048)
$serverKey = [System.Security.Cryptography.RSA]::Create(2048)
$sha256 = [System.Security.Cryptography.HashAlgorithmName]::SHA256
$padding = [System.Security.Cryptography.RSASignaturePadding]::Pkcs1
$notBefore = [DateTimeOffset]::UtcNow.AddDays(-1)
$notAfter = [DateTimeOffset]::UtcNow.AddDays(7)

try {
  $root = [System.Security.Cryptography.X509Certificates.CertificateRequest]::new("CN=PPE Lab $id", $rootKey, $sha256, $padding)
  $root.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509BasicConstraintsExtension]::new($true, $true, 0, $true))
  $rootUsage = [System.Security.Cryptography.X509Certificates.X509KeyUsageFlags]::KeyCertSign -bor [System.Security.Cryptography.X509Certificates.X509KeyUsageFlags]::CrlSign
  $root.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509KeyUsageExtension]::new($rootUsage, $true))
  $root.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509SubjectKeyIdentifierExtension]::new($root.PublicKey, $false))
  $authority = $root.CreateSelfSigned($notBefore, $notAfter)
  $server = [System.Security.Cryptography.X509Certificates.CertificateRequest]::new("CN=$Address", $serverKey, $sha256, $padding)
  $server.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509BasicConstraintsExtension]::new($false, $false, 0, $true))
  $serverUsage = [System.Security.Cryptography.X509Certificates.X509KeyUsageFlags]::DigitalSignature -bor [System.Security.Cryptography.X509Certificates.X509KeyUsageFlags]::KeyEncipherment
  $server.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509KeyUsageExtension]::new($serverUsage, $true))
  $purposes = [System.Security.Cryptography.OidCollection]::new()
  [void]$purposes.Add([System.Security.Cryptography.Oid]::new('1.3.6.1.5.5.7.3.1'))
  $server.CertificateExtensions.Add([System.Security.Cryptography.X509Certificates.X509EnhancedKeyUsageExtension]::new($purposes, $false))
  $san = [System.Security.Cryptography.X509Certificates.SubjectAlternativeNameBuilder]::new()
  $san.AddIpAddress($Address)
  $san.AddIpAddress([System.Net.IPAddress]::Loopback)
  $san.AddDnsName('localhost')
  $server.CertificateExtensions.Add($san.Build())
  $serial = [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(16)
  $signed = $server.Create($authority, $notBefore, $notAfter, $serial)
  [IO.File]::WriteAllText((Join-Path $directory 'server.pem'), $signed.ExportCertificatePem())
  [IO.File]::WriteAllText((Join-Path $directory 'server-key.pem'), $serverKey.ExportPkcs8PrivateKeyPem())
  [IO.File]::WriteAllBytes((Join-Path $directory 'ipad-certificate.cer'), $authority.RawData)
  [IO.File]::WriteAllText((Join-Path $directory 'address.txt'), [string]$Address)
  [IO.File]::WriteAllText((Join-Path $directory 'expires.txt'), $notAfter.ToString('o'))
} finally {
  if ($signed) { $signed.Dispose() }
  if ($authority) { $authority.Dispose() }
  $serverKey.Dispose()
  $rootKey.Dispose()
}
