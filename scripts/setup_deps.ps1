<#
.SYNOPSIS
    Fetches upstream Rendering with Natural Light (RNL) scene assets from Paul E. Debevec's
    website and clones/verifies required external SDKs in third_party/.
#>
[CmdletBinding()]
param(
    [switch]$IncludeReferenceImages,
    [ValidateSet("arm64", "x64", "all")]
    [string]$Arch = "arm64"
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== Rendering with Natural Light (RNL) - RTX Setup ===" -ForegroundColor Cyan

# 1. Fetch original RNL scene files directly from Paul E. Debevec's official site
$RnlSourceDir = Join-Path $RepoRoot "rnl_source"
$RnlArchive = Join-Path $RepoRoot "rnl_source.tgz"
if (-not (Test-Path (Join-Path $RnlSourceDir "rnl_scene.rad"))) {
    Write-Host "Downloading RNL source files from https://www.pauldebevec.com/RNL/Source/rnl_source.tgz ..."
    Invoke-WebRequest -UseBasicParsing -Uri "https://www.pauldebevec.com/RNL/Source/rnl_source.tgz" -OutFile $RnlArchive
    New-Item -ItemType Directory -Force -Path $RnlSourceDir | Out-Null
    tar -xzf $RnlArchive -C $RnlSourceDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to extract rnl_source.tgz" }
    Write-Host "Extracted original RNL source files to rnl_source/" -ForegroundColor Green
} else {
    Write-Host "[OK] rnl_source/ already present." -ForegroundColor Green
}

if ($IncludeReferenceImages) {
    $RnlRefDir = Join-Path $RepoRoot "rnl_reference"
    New-Item -ItemType Directory -Force -Path $RnlRefDir | Out-Null
    $RefFiles = @("index.html", "step5.gif", "step6.gif", "step7.jpg", "step8a.jpg", "step8b.jpg", "step8c.jpg", "step8d.jpg", "step8e.jpg")
    foreach ($f in $RefFiles) {
        $dst = Join-Path $RnlRefDir $f
        if (-not (Test-Path $dst)) {
            Write-Host "Downloading reference $f ..."
            Invoke-WebRequest -UseBasicParsing -Uri "https://www.pauldebevec.com/RNL/Source/$f" -OutFile $dst
        }
    }
    Write-Host "[OK] rnl_reference/ ready." -ForegroundColor Green
}

# 2. Clone NVIDIA RTXNS (pinned commit used for Cooperative Vector NRC Slang shaders)
$RtxnsDir = Join-Path $RepoRoot "third_party\rtxns"
$RtxnsCommit = "cf17371cd6bf5bfa90f825f95549489ad4e3d141"
if (-not (Test-Path (Join-Path $RtxnsDir "src\NeuralShading_Shaders"))) {
    Write-Host "Cloning NVIDIA-RTX/RTXNS into third_party/rtxns ..."
    New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "third_party") | Out-Null
    git clone https://github.com/NVIDIA-RTX/RTXNS.git $RtxnsDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone NVIDIA-RTX/RTXNS" }
    git -C $RtxnsDir checkout $RtxnsCommit
    if ($LASTEXITCODE -ne 0) { throw "Failed to checkout RTXNS commit $RtxnsCommit" }
    Write-Host "[OK] NVIDIA RTXNS cloned at $RtxnsCommit." -ForegroundColor Green
} else {
    $CurHead = (git -C $RtxnsDir rev-parse HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and $CurHead -and ($CurHead.Trim() -ne $RtxnsCommit)) {
        Write-Warning "third_party/rtxns is at '$($CurHead.Trim())', expected pinned commit '$RtxnsCommit'. Checking out pinned commit..."
        git -C $RtxnsDir checkout $RtxnsCommit
        if ($LASTEXITCODE -ne 0) { throw "Failed to checkout RTXNS commit $RtxnsCommit" }
    }
    Write-Host "[OK] third_party/rtxns/ ready at $RtxnsCommit." -ForegroundColor Green
}

# 3. Verify prebuilt external toolchains / SDKs
$VulkanSdkDir = if ($env:VULKAN_SDK) { $env:VULKAN_SDK } else { "C:\VulkanSDK\1.4.370.0" }
$Checks = @(
    @{ Name = "Shader Slang (third_party/slang)"; Path = "third_party\slang\bin\slangc.exe"; Url = "https://github.com/shader-slang/slang/releases (v2026.24.1)" },
    @{ Name = "LunarG Vulkan SDK"; Path = (Join-Path $VulkanSdkDir "Bin\spirv-val.exe"); Url = "https://vulkan.lunarg.com/sdk/home (1.4.370.0+)" }
)
if ($Arch -in @("arm64", "all")) {
    $Checks += @{ Name = "NVIDIA Streamline ARM64 (third_party/streamline)"; Path = "third_party\streamline\lib\arm64\sl.interposer.lib"; Url = "https://github.com/NVIDIA-RTX/Streamline (v2.14+ Windows ARM64)" }
    $Checks += @{ Name = "FFmpeg ARM64"; Path = "C:\tools\ffmpeg\lib\avformat.lib"; Url = "https://www.gyan.dev/ffmpeg/builds/ or ARM64 dev package at C:\tools\ffmpeg" }
}
if ($Arch -in @("x64", "all")) {
    $Checks += @{ Name = "NVIDIA Streamline x64 (third_party/streamline)"; Path = "third_party\streamline\lib\x64\sl.interposer.lib"; Url = "https://github.com/NVIDIA-RTX/Streamline (v2.14+ Windows x64)" }
    $Checks += @{ Name = "FFmpeg x64"; Path = "C:\tools\ffmpeg-x64\lib\avformat.lib"; Url = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases (win64-gpl-shared at C:\tools\ffmpeg-x64)" }
}

$Missing = 0
foreach ($c in $Checks) {
    $p = if ([System.IO.Path]::IsPathRooted($c.Path)) { $c.Path } else { Join-Path $RepoRoot $c.Path }
    if (Test-Path $p) {
        Write-Host "[OK] $($c.Name)" -ForegroundColor Green
    } else {
        Write-Warning "Missing $($c.Name) at '$p'. Install/extract from: $($c.Url)"
        $Missing++
    }
}

if ($Missing -gt 0) {
    Write-Host "`nNote: You can override VULKAN_SDK_DIR, FFMPEG_ROOT, STREAMLINE_ROOT, and SLANG_ROOT via CMake cache variables." -ForegroundColor Yellow
    exit 1
} else {
    Write-Host "`nAll dependencies verified!" -ForegroundColor Cyan
    if ($Arch -in @("arm64", "all")) {
        Write-Host "  ARM64 (via vcvarsarm64.bat):" -ForegroundColor Cyan
        Write-Host '    cmake --preset arm64-release'
        Write-Host '    cmake --build build/arm64-release --parallel'
        Write-Host '    ctest --test-dir build/arm64-release --output-on-failure'
    }
    if ($Arch -in @("x64", "all")) {
        Write-Host "  x64 (via vcvars64.bat):" -ForegroundColor Cyan
        Write-Host '    cmake --preset x64-release'
        Write-Host '    cmake --build build/x64-release --parallel'
        Write-Host '    ctest --test-dir build/x64-release --output-on-failure'
    }
}
