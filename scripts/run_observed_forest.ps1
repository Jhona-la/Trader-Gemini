param(
    [Parameter(Mandatory=$true)][string]$Binary,
    [Parameter(Mandatory=$true)][string]$Contract,
    [Parameter(Mandatory=$true)][UInt64]$ManifestBudgetBytes,
    [Parameter(Mandatory=$true)][string]$Symbol,
    [Parameter(Mandatory=$true)][string]$Train,
    [Parameter(Mandatory=$true)][string]$EarlyStop,
    [Parameter(Mandatory=$true)][string]$Selection,
    [Parameter(Mandatory=$true)][string]$Test,
    [Parameter(Mandatory=$true)][string]$WorkDir,
    [Parameter(Mandatory=$true)][string]$OutDir
)
$ErrorActionPreference = 'Stop'
$contractFile = Get-Item -LiteralPath $Contract
if ($contractFile.Length -gt $ManifestBudgetBytes) { throw 'Contrato fuera del presupuesto declarado' }
$definition = [IO.File]::ReadAllText($contractFile.FullName) | ConvertFrom-Json
$format = $definition.format
if ($format -isnot [string] -or $definition.capability -isnot [string]) { throw 'Contrato/capacidad no soportado' }
$capability = switch -CaseSensitive ($format) {
    'observed-events-v1' { 'observed-events-v1/snapshot_depth_l1/group-close/vol' }
    'observed-events-v2' { 'observed-events-v2/snapshot_depth_l1/group-close/vol/depth-anchor-v1' }
    default { throw 'Contrato/capacidad no soportado' }
}
if ($definition.capability -cne $capability) { throw 'Contrato/capacidad no soportado' }
$executable = (Get-Item -LiteralPath $Binary).FullName
$binaryHash = (Get-FileHash -LiteralPath $executable -Algorithm SHA256).Hash.ToLowerInvariant()
if ($binaryHash -ne $definition.binary.sha256 -or (Get-Item -LiteralPath $executable).Length -ne $definition.binary.bytes) { throw 'Identidad del binario discrepante' }
# Un binario antiguo debe fallar aqui, antes de recibir rutas de datos/salida.
$advertised = & $executable --capabilities
if ($LASTEXITCODE -ne 0) { throw 'El binario no declara capacidades' }
$advertised = ($advertised -join "`n") | ConvertFrom-Json
if ($advertised.binary_sha256 -ne $binaryHash -or $advertised.capabilities -isnot [array] -or
    $advertised.capabilities -cnotcontains $capability) { throw 'Capacidad observada ausente o binario distinto' }
if ((Get-FileHash -LiteralPath $executable -Algorithm SHA256).Hash.ToLowerInvariant() -ne $binaryHash) { throw 'El binario cambio durante el preflight' }
$trainerArgs = @($Symbol, '--input-format', $format, '--in', $Train,
    '--early-stop-in', $EarlyStop, '--val-in', $Selection, '--test-in', $Test, '--label', 'vol',
    '--observed-contract', $Contract, '--manifest-budget-bytes', "$ManifestBudgetBytes",
    '--observed-work-dir', $WorkDir, '--out-dir', $OutDir)
& $executable @trainerArgs
if ($LASTEXITCODE -ne 0) { throw "Entrada observada rechazada, exit=$LASTEXITCODE; conservar candidatos y diagnosticos" }
