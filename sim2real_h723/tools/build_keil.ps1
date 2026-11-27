param(
    [string]$KeilRoot = 'R:/Keil_v5',
    [ValidateSet('all','fudan_auto','fudan_manual','scut_auto','scut_manual')]
    [string]$Target = 'all',
    [string]$AiManifest = '',
    [string]$PythonExe = '',
    [int]$TimeoutSeconds = 1800
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if (!$PythonExe) { $PythonExe = Join-Path $project '.venv/Scripts/python.exe' }
if (!$AiManifest) { $AiManifest = Join-Path $project 'models/st_build_20261127_c/ai_manifest.json' }
$uv4 = Join-Path $KeilRoot 'UV4/UV4.exe'
foreach ($required in @($PythonExe,$uv4,$AiManifest)) {
    if (!(Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Missing required build input: $required. No substitute AI implementation or firmware is generated."
    }
}
& $PythonExe (Join-Path $PSScriptRoot 'generate_keil.py') --ai-manifest $AiManifest
if ($LASTEXITCODE -ne 0) { throw "Keil project/AI identity validation failed: $LASTEXITCODE" }
$ai = Get-Content -LiteralPath $AiManifest -Raw | ConvertFrom-Json
$bundlePath = $ai.bundle.path
if (!$bundlePath -or !(Test-Path -LiteralPath $bundlePath -PathType Leaf)) {
    throw 'AI manifest has no existing source model bundle.'
}
$bundleFile = Get-Item -LiteralPath $bundlePath
if ($bundleFile.Length -ne $ai.bundle.bytes -or
    (Get-FileHash -LiteralPath $bundlePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $ai.bundle.sha256) {
    throw 'AI source model bundle identity changed.'
}
& $PythonExe (Join-Path $PSScriptRoot 'prepare_firmware_assets.py') --bundle (Split-Path -Parent $bundlePath) --ai-manifest $AiManifest --check
if ($LASTEXITCODE -ne 0) { throw 'Firmware embedded assets are missing or stale; refusing build.' }
$mdk = Join-Path $project 'firmware/MDK-ARM'
$generated = Get-Content -LiteralPath (Join-Path $mdk 'generation.json') -Raw | ConvertFrom-Json
if (!$generated.ai_ready -or $generated.missing_common_files.Count -ne 0) {
    throw 'Project source list is incomplete; refusing build.'
}
function FileRecord([string]$path) {
    $file = Get-Item -LiteralPath $path
    return @{path=$file.FullName; bytes=$file.Length;
        sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
}
$buildInputPaths = @($PSCommandPath,$AiManifest,$bundlePath,$uv4,
    (Join-Path $PSScriptRoot 'generate_keil.py'),
    (Join-Path $PSScriptRoot 'prepare_firmware_assets.py'),
    (Join-Path $mdk 'sim2real_h723.uvprojx'),
    (Join-Path $mdk 'sim2real_h723.uvoptx'),
    (Join-Path $mdk 'reference_dev.uvprojx'),
    (Join-Path $mdk 'reference_dev.uvoptx'),
    (Join-Path $mdk 'sim2real_h723.sct'),
    (Join-Path $mdk 'startup_stm32h723xx.s'),
    (Join-Path $mdk 'Flash/STM32H72x-73x_1024.FLM'),
    (Join-Path $project 'toolchain/packages/Keil.STM32H7xx_DFP.4.1.3/Keil.STM32H7xx_DFP.pdsc'),
    (Join-Path $project 'firmware/generated-assets/provenance.json'),
    (Join-Path $KeilRoot 'ARM/ARMCLANG/bin/armclang.exe'),
    (Join-Path $KeilRoot 'ARM/ARMCLANG/bin/armasm.exe'),
    (Join-Path $KeilRoot 'ARM/ARMCLANG/bin/armlink.exe'))
foreach ($family in @('fudan','scut')) {
    foreach ($entry in $ai.families.$family.sha256.PSObject.Properties) {
        $buildInputPaths += Join-Path (Split-Path -Parent $project) $entry.Name
    }
}
foreach ($variant in @('fudan_auto','fudan_manual','scut_auto','scut_manual')) {
    $buildInputPaths += Join-Path $project "firmware/generated-assets/$variant/h723_assets.s"
    $buildInputPaths += Join-Path $project "firmware/generated-assets/$variant/manifest.json"
}
$buildInputs = @($buildInputPaths | Sort-Object -Unique | ForEach-Object { FileRecord $_ })
$variants = if ($Target -eq 'all') { @('fudan_auto','fudan_manual','scut_auto','scut_manual') } else { @($Target) }
$results = @()
foreach ($variant in $variants) {
    $output = Join-Path $project "build/keil/$variant"
    New-Item -ItemType Directory -Force -Path $output | Out-Null
    $log = Join-Path $output 'keil_build.log'
    $started = [DateTime]::UtcNow
    @{target=$variant;completed=$false;linked=$false;started_utc=$started.ToString('o');
        build_inputs=$buildInputs;download_requested=$false} | ConvertTo-Json -Depth 8 |
        Set-Content -LiteralPath (Join-Path $output 'build_result.json') -Encoding utf8
    $args = @('-b',('"'+(Join-Path $mdk 'sim2real_h723.uvprojx')+'"'),'-t',$variant,'-o',('"'+$log+'"'))
    $process = Start-Process -FilePath $uv4 -ArgumentList $args -PassThru -WindowStyle Hidden
    while (!$process.WaitForExit(1000)) {
        if (([DateTime]::UtcNow - $started).TotalSeconds -gt $TimeoutSeconds) {
            $process.Kill()
            throw "Keil timed out building $variant"
        }
    }
    $process.Refresh()
    $exitCode = $process.ExitCode
    if ($exitCode -ne 0) { throw "Keil $variant failed/has warnings, exit $exitCode. See $log" }
    if (!(Test-Path -LiteralPath $log)) { throw "Keil produced no build log: $variant" }
    $logText = Get-Content -LiteralPath $log -Raw
    if ($logText -notmatch '0 Error\(s\)' -or $logText -notmatch '0 Warning\(s\)') {
        throw "Keil log does not confirm zero errors/warnings: $variant"
    }
    $artifacts = @()
    foreach ($extension in @('hex','axf','map')) {
        $file = Get-Item -LiteralPath (Join-Path $output "$variant.$extension")
        if ($file.Length -eq 0 -or $file.LastWriteTimeUtc -lt $started.AddSeconds(-2)) {
            throw "Missing, empty or stale build artifact: $($file.FullName)"
        }
        $artifact = FileRecord $file.FullName
        $artifacts += $artifact
    }
    & $PythonExe (Join-Path $PSScriptRoot 'prepare_firmware_assets.py') --bundle (Split-Path -Parent $bundlePath) --ai-manifest $AiManifest --check
    if ($LASTEXITCODE -ne 0) { throw 'Firmware source/assets changed during build; rejecting artifacts.' }
    foreach ($inputRecord in $buildInputs) {
        $current = FileRecord $inputRecord.path
        if ($current.bytes -ne $inputRecord.bytes -or $current.sha256 -ne $inputRecord.sha256) {
            throw "Build dependency changed during compilation: $($inputRecord.path)"
        }
    }
    foreach ($artifact in $artifacts) {
        $artifact | ConvertTo-Json | Set-Content -LiteralPath ($artifact.path+'.sha256.json') -Encoding utf8
    }
    $results += @{target=$variant; completed=$true;linked=$true;started_utc=$started.ToString('o');
        finished_utc=[DateTime]::UtcNow.ToString('o'); exit_code=$exitCode; artifacts=$artifacts;
        compiler='Arm Compiler6'; download_requested=$false; hardware_connected=$false;
        ai_manifest_sha256=(Get-FileHash -LiteralPath $AiManifest -Algorithm SHA256).Hash.ToLowerInvariant();
        model_bundle_sha256=$ai.bundle.sha256; build_inputs=$buildInputs;
        embedded_manifest=(FileRecord (Join-Path $project "firmware/generated-assets/$variant/manifest.json"))}
    $results[-1] | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $output 'build_result.json')
}
$results | ConvertTo-Json -Depth 9
