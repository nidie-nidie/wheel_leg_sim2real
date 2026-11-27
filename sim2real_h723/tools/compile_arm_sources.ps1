param(
    [string]$KeilRoot = 'R:/Keil_v5',
    [ValidateSet('all','fudan_auto','fudan_manual','scut_auto','scut_manual')]
    [string]$Target = 'all',
    [string]$FilePattern = '.*',
    [switch]$ExcludeUnavailableAi
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$mdk = Join-Path $project 'firmware/MDK-ARM'
$compiler = Join-Path $KeilRoot 'ARM/ARMCLANG/bin/armclang.exe'
if (!(Test-Path -LiteralPath $compiler)) { throw "Missing Arm Compiler6: $compiler" }
[xml]$xml = Get-Content -LiteralPath (Join-Path $mdk 'sim2real_h723.uvprojx') -Raw
$reports = @()
foreach ($node in $xml.Project.Targets.Target) {
    $name = [string]$node.TargetName
    if ($Target -ne 'all' -and $Target -ne $name) { continue }
    $output = Join-Path $project "build/arm_sources/$name"
    New-Item -ItemType Directory -Force -Path $output | Out-Null
    $arguments = @('--target=arm-arm-none-eabi','-mcpu=cortex-m7','-mfpu=fpv5-sp-d16',
        '-mfloat-abi=hard','-std=c11','-fshort-enums','-fshort-wchar','-Wall','-Wextra','-Werror','-ffp-mode=full','-ffp-contract=off')
    foreach ($define in $node.TargetOption.TargetArmAds.Cads.VariousControls.Define.Split(',')) {
        if ($define) { $arguments += "-D$define" }
    }
    foreach ($include in $node.TargetOption.TargetArmAds.Cads.VariousControls.IncludePath.Split(';')) {
        if ($include) { $arguments += @('-I',[IO.Path]::GetFullPath((Join-Path $mdk $include))) }
    }
    $records = @()
    $index = 0
    $activeGroups = @($node.Groups.Group | Where-Object {
        [string]$_.GroupOption.CommonProperty.IncludeInBuild -ne '0'
    })
    foreach ($file in $activeGroups.Files.File) {
        if ($file.FileType -ne '1') { continue }
        $source = [IO.Path]::GetFullPath((Join-Path $mdk $file.FilePath))
        if ($source -notmatch $FilePattern) { continue }
        if ($ExcludeUnavailableAi -and [IO.Path]::GetFileName($source) -eq 'h723_ai.c') { continue }
        $index++
        $stem = '{0:D3}_{1}' -f $index,[IO.Path]::GetFileNameWithoutExtension($source)
        $object = Join-Path $output "$stem.o"
        $log = Join-Path $output "$stem.log"
        $started = [DateTime]::UtcNow.ToString('o')
        $hash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
        $fileArguments = @($arguments)
        if ($source -match '[/\\]board[/\\](Drivers|Middlewares)[/\\]') {
            # Disabled vendor/CMSIS feature branches retain unused API parameters.
            $fileArguments += '-Wno-unused-parameter'
        }
        & $compiler @fileArguments -c $source -o $object 2>&1 | Tee-Object -FilePath $log
        $code = $LASTEXITCODE
        $records += @{source=$source; source_sha256=$hash; started_utc=$started; exit_code=$code; object=$object; log=$log; arguments=$fileArguments}
        if ($code -ne 0) {
            @{target=$name; status='failed'; linked=$false; entries=$records} | ConvertTo-Json -Depth 5 |
                Set-Content -LiteralPath (Join-Path $output 'compile_result.json')
            throw "Arm compile failed: $name / $source"
        }
    }
    $report = @{target=$name; status='objects_compiled'; linked=$false;
        excluded_ai=[bool]$ExcludeUnavailableAi; file_pattern=$FilePattern; entries=$records}
    $report | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $output 'compile_result.json')
    $reports += @{target=$name; compiled_files=$records.Count; linked=$false; excluded_ai=[bool]$ExcludeUnavailableAi}
}
$reports | ConvertTo-Json -Depth 3
