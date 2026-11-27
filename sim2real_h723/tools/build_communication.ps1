param(
    [string]$VisualStudioRoot = 'E:/pow-mining-lab/.toolchain/vs2022',
    [string]$KeilRoot = 'R:/Keil_v5'
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$hostOut = Join-Path $project 'build/communication_host'
$armOut = Join-Path $project 'build/communication_arm'
$vcvars = Join-Path $VisualStudioRoot 'VC/Auxiliary/Build/vcvars64.bat'
$armclang = Join-Path $KeilRoot 'ARM/ARMCLANG/bin/armclang.exe'
foreach ($tool in @($vcvars, $armclang)) {
    if (!(Test-Path -LiteralPath $tool -PathType Leaf)) { throw "Missing compiler: $tool" }
}
New-Item -ItemType Directory -Force -Path $hostOut,$armOut | Out-Null
$names = @('h723_axis_map','h723_protocol','h723_remote','h723_can_owner')
$files = @($names | ForEach-Object { Join-Path $project "src/$_.c" })
$include = Join-Path $project 'include'
$test = Join-Path $project 'tests/test_communication.c'
$exe = Join-Path $hostOut 'test_communication.exe'
$quoted = @($files + @($test) | ForEach-Object { '"' + $_ + '"' }) -join ' '
$command = '"' + $vcvars + '" >nul && cl /nologo /utf-8 /std:c11 /W4 /WX /fp:strict /I"' +
    $include + '" ' + $quoted + ' /Fe:"' + $exe + '" /Fo:"' +
    $hostOut + '/" /link /INCREMENTAL:NO'
$started = [DateTime]::UtcNow.ToString('o')
& cmd.exe /d /s /c $command 2>&1 | Tee-Object -FilePath (Join-Path $hostOut 'compile.log')
if ($LASTEXITCODE -ne 0) { throw "MSVC failed: $LASTEXITCODE" }
& $exe 2>&1 | Tee-Object -FilePath (Join-Path $hostOut 'test.log')
if ($LASTEXITCODE -ne 0) { throw "Production C tests failed: $LASTEXITCODE" }
& $armclang --version 2>&1 | Set-Content -LiteralPath (Join-Path $armOut 'compiler.log')
if ($LASTEXITCODE -ne 0) { throw 'armclang version command failed' }
$armLog = Join-Path $armOut 'compile.log'
Set-Content -LiteralPath $armLog -Value ''
foreach ($name in $names) {
    & $armclang --target=arm-arm-none-eabi -mcpu=cortex-m7 -mfpu=fpv5-sp-d16 `
        -mfloat-abi=hard -std=c11 -Wall -Wextra -Werror -ffp-mode=full -ffp-contract=off `
        -I $include -c (Join-Path $project "src/$name.c") `
        -o (Join-Path $armOut "$name.o") 2>&1 | Tee-Object -FilePath $armLog -Append
    if ($LASTEXITCODE -ne 0) { throw "Arm compile failed for $name`: $LASTEXITCODE" }
}
$inputs = @($files + @($test) + @(Get-ChildItem -LiteralPath $include -Filter 'h723*' | Select-Object -ExpandProperty FullName))
$hashes = @($inputs | ForEach-Object {
    $hash = Get-FileHash -LiteralPath $_ -Algorithm SHA256
    @{path=$hash.Path; sha256=$hash.Hash.ToLowerInvariant()}
})
@{schema='h723_communication_checks_v1'; started_utc=$started;
    finished_utc=[DateTime]::UtcNow.ToString('o'); host='MSVC C11 /W4 /WX /fp:strict';
    arm='Arm Compiler6 Cortex-M7 fpv5-sp-d16 hard-float'; inputs=$hashes;
    hal_fake=$false; hardware_connected=$false; arm_linked=$false;
    test_output=(Get-Content -LiteralPath (Join-Path $hostOut 'test.log') -Raw).Trim()
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $hostOut 'verification.json')
