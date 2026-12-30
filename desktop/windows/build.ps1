$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$bin = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Path $bin -Force | Out-Null
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$csc = Join-Path $framework 'csc.exe'
$project = $PSScriptRoot
$hashes = [ordered]@{}
$spec = Get-Content -LiteralPath "$project\SteamHashes.cs" -Raw -Encoding utf8
foreach ($pair in [regex]::Matches($spec, 'string (\w+) = "([0-9a-f]{64})"')) {
    $hashes[$pair.Groups[1].Value] = $pair.Groups[2].Value
}
if ($hashes.Count -ne 5) { throw "Invalid SteamHashes.cs" }
foreach ($file in 'Speed.zip','CheckLibrary.class') {
    $item = Join-Path $project "resources\$file"
    $expected = if ($file -eq 'Speed.zip') { 'a39267f08d0c6badfe1325945cdcafed278d363d23b244af10fdd3df74b65f58' } else { '4224374943993a5901ef9c2c7ac745a03fd2bd9de7d8e7c5a231741ca50a01e9' }
    if ((Get-FileHash -LiteralPath $item).Hash.ToLowerInvariant() -ne $expected) { throw "Invalid $file" }
}
function Write-HashSource([string]$name, $data) {
    $src = "static class $name {"
    foreach ($key in $data.Keys) {
        if ($data[$key] -notmatch '^[0-9a-f]{64}$') {throw "Invalid digest for $key"}
        $src += "public const string $key = ""$($data[$key])""; "
    }
    $src + '}' | Set-Content -Encoding ascii -LiteralPath (Join-Path $bin "$name.cs")
}
$flags = @('/nologo','/optimize+','/target:winexe','/platform:x64','/codepage:65001','/define:STEAM_LOOKUP,SPEED20,SETTLEMENT,MODEL_PICK,ENERGY_FIX,SEED_PICK,STABLE_VIEW','/r:System.Xaml.dll',
"/r:$framework\WPF\WindowsBase.dll","/r:$framework\WPF\PresentationCore.dll","/r:$framework\WPF\PresentationFramework.dll")
foreach ($name in '一键实战','演示中心') {
    & $csc @flags "/out:$bin\$name.exe" "/win32icon:$project\$name.ico" "/resource:$project\Launcher.xaml,Launcher.xaml" "/resource:$PSScriptRoot\resources\CheckLibrary.class,CheckLibrary.class" /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll "$project\Launcher.cs" "$project\BuildInfo.cs" "$project\SteamLookup.cs" ".\SteamHashes.cs" ".\SpeedUI.cs" ".\ModelUI.cs" ".\SpeedInfo.cs" ".\SeedUI.cs" "/resource:$PSScriptRoot\resources\Speed.zip,Speed.zip"
    if ($LASTEXITCODE -ne 0) { throw "Compile failed for $name" }
}
$hashes.Center = (Get-FileHash -LiteralPath "$bin\演示中心.exe").Hash
$hashes.Live = (Get-FileHash -LiteralPath "$bin\一键实战.exe").Hash
Write-HashSource 'Pinned' $hashes
& $csc @flags "/out:$bin\换机检查.exe" "/win32icon:$project\演示中心.ico" "/resource:$project\CheckPC.xaml,CheckPC.xaml" "$project\CheckPC.cs" "$bin\Pinned.cs"
if ($LASTEXITCODE -ne 0) { throw 'CheckPC compile failed' }
Get-ChildItem -LiteralPath $bin -File | Select-Object Name,Length
