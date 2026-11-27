param(
    [string]$VsRoot='E:/pow-mining-lab/.toolchain/vs2022',
    [string]$KeilRoot='R:/Keil_v5'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot -Parent
$build=Join-Path $projectRoot 'build/numeric'
New-Item -ItemType Directory -Path $build -Force | Out-Null
$sources=@('h723_geometry','h723_response','h723_observation','h723_controller','h723_estimator','h723_health')
$sourceArgs=($sources | ForEach-Object {'"'+(Join-Path $projectRoot "src/$_.c")+'"'}) -join ' '
$vcvars=Join-Path $VsRoot 'VC/Auxiliary/Build/vcvars64.bat'
$include=Join-Path $projectRoot 'include'
$toolVersionPath=Join-Path $VsRoot 'VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt'
$toolVersion=(Get-Content -LiteralPath $toolVersionPath -Raw).Trim()
$cl=Join-Path $VsRoot "VC/Tools/MSVC/$toolVersion/bin/Hostx64/x64/cl.exe"
$link=Join-Path $VsRoot "VC/Tools/MSVC/$toolVersion/bin/Hostx64/x64/link.exe"
$armclang=Join-Path $KeilRoot 'ARM/ARMCLANG/bin/armclang.exe'
$evidence=Join-Path $build ('evidence/'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmss_fffffffZ'))
New-Item -ItemType Directory -Path $evidence | Out-Null
function FileRecord([string]$path) {
    $file=Get-Item -LiteralPath $path
    return @{path=$file.FullName;bytes=$file.Length;sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
}
$inputPaths=@($PSCommandPath,$toolVersionPath)
$inputPaths+=@($sources | ForEach-Object {Join-Path $projectRoot "src/$_.c"})
$inputPaths+=@((Join-Path $projectRoot 'tests/test_numeric.c'),(Join-Path $projectRoot 'tests/numeric_ffi.c'))
$inputPaths+=@(Get-ChildItem -LiteralPath $include -Filter '*.h' -File -Recurse | ForEach-Object {$_.FullName})
$inputs=@($inputPaths | Sort-Object -Unique | ForEach-Object {FileRecord $_})
$commands=[System.Collections.Generic.List[object]]::new()
function InvokeRecorded([string]$executable,[string[]]$commandArguments,[string]$name) {
    $started=[DateTime]::UtcNow.ToString('o')
    $log=Join-Path $evidence "$name.log"
    New-Item -ItemType File -Path $log | Out-Null
    & $executable @commandArguments 2>&1 | Tee-Object -FilePath $log
    $code=$LASTEXITCODE
    $commands.Add(@{executable=$executable;arguments=$commandArguments;started_utc=$started;exit_code=$code;log=(FileRecord $log)})
    if($code -ne 0) {throw "Numeric build command failed: $name ($code)"}
}
$common='/nologo /utf-8 /std:c11 /W4 /WX /fp:strict /I "'+$include+'" '+$sourceArgs+' /Fo:"'+$build+'/"'
$test=Join-Path $projectRoot 'tests/test_numeric.c'
$ffi=Join-Path $projectRoot 'tests/numeric_ffi.c'
$exe=Join-Path $build 'test_numeric.exe'
$dll=Join-Path $build 'numeric.dll'
try {
    InvokeRecorded 'cmd.exe' @('/d','/s','/c',('"'+$vcvars+'" >nul && "'+$cl+'" '+$common+' "'+$test+'" /Fe:"'+$exe+'" /link /INCREMENTAL:NO')) 'host_build'
    InvokeRecorded $exe @() 'host_invariants'
    InvokeRecorded 'cmd.exe' @('/d','/s','/c',('"'+$vcvars+'" >nul && "'+$cl+'" '+$common+' "'+$ffi+'" /LD /Fe:"'+$dll+'" /link /INCREMENTAL:NO')) 'host_ffi'
    foreach($source in $sources) {
        InvokeRecorded $armclang @('--target=arm-arm-none-eabi','-mcpu=cortex-m7','-mfpu=fpv5-sp-d16','-mfloat-abi=hard','-std=c11','-O2','-ffp-mode=full','-ffp-contract=off','-Wall','-Wextra','-Werror','-I',$include,'-c',(Join-Path $projectRoot "src/$source.c"),'-o',(Join-Path $build "$source.o")) "arm_$source"
    }
    foreach($buildInput in $inputs) {
        $current=FileRecord $buildInput.path
        if($current.sha256 -ne $buildInput.sha256 -or $current.bytes -ne $buildInput.bytes) {throw "Production input changed during numeric build: $($buildInput.path)"}
    }
    $manifest=@{schema='H723NumericBuildV1';completed=$true;created_utc=[DateTime]::UtcNow.ToString('o');
        input_scope='all compiled project C files, all project public headers, test and FFI C, build script and toolchain version selector; compiler system headers are toolchain dependencies';
        inputs=$inputs;toolchain=@{cl=(FileRecord $cl);link=(FileRecord $link);armclang=(FileRecord $armclang);vcvars=(FileRecord $vcvars)};
        commands=$commands.ToArray();library=(FileRecord $dll);host_test=(FileRecord $exe);
        arm_objects=@($sources | ForEach-Object {FileRecord (Join-Path $build "$_.o")});
        arm_execution_verified=$false;st_execution_verified=$false;hardware_verified=$false}
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $evidence 'build_manifest.json') -Encoding utf8
    Copy-Item -LiteralPath (Join-Path $evidence 'build_manifest.json') -Destination (Join-Path $build 'build_manifest.json') -Force
} catch {
    @{completed=$false;error=$_.Exception.Message;inputs=$inputs;commands=$commands.ToArray()} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $evidence 'failure.json') -Encoding utf8
    throw
}
Write-Output 'Numeric host execution and AC6 compilation passed'
