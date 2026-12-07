<#
Sets up everything MIA needs before it can be built in Visual Studio
(step by step: docs/building-with-visual-studio.md):

  - external\Python313   headers and import library of your Python 3.13
  - external\pybind11    pybind11 3.0.0 (C++ <-> Python)
  - external\spdlog      spdlog 1.15.3 (logging)
  - external\json.hpp    nlohmann/json 3.12.0
  - external\renderdoc_app.h
  - build\python         the Python 3.13.5 that MIA ships with, with its packages installed
  - C:\Qt\6.9.1\msvc2022_64   Qt 6.9.1, installed with aqtinstall (no Qt account needed)

Run it from the repository folder in PowerShell:

    powershell -ExecutionPolicy Bypass -File scripts\setup-build.ps1

Steps that are already done are skipped, so it is safe to run again after a failure.
Downloads are kept in intermediate\downloads (ignored by git).
#>
param(
    [string] $QtDirectory = "C:\Qt",
    [switch] $SkipQt
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"     # Invoke-WebRequest is very slow with its progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
$External = Join-Path $Root "external"
$Build = Join-Path $Root "build"
$EmbeddedPython = Join-Path $Build "python"
$Downloads = Join-Path $Root "intermediate\downloads"
New-Item -ItemType Directory -Force -Path $External, $EmbeddedPython, $Downloads | Out-Null

function Write-Step([string] $Text) {
    Write-Host ""
    Write-Host "== $Text" -ForegroundColor Cyan
}

function Write-Done([string] $Text = "already there") {
    Write-Host "   $Text" -ForegroundColor Green
}

# Downloads once into intermediate\downloads and returns the file's path
function Get-Download([string] $Url, [string] $Name) {
    $Path = Join-Path $Downloads $Name
    if (-not (Test-Path $Path)) {
        Write-Host "   downloading $Url"
        Invoke-WebRequest -Uri $Url -OutFile "$Path.part" -UseBasicParsing
        Move-Item -Path "$Path.part" -Destination $Path
    }
    return $Path
}

# Extracts a zip once into intermediate\downloads\<name> and returns that folder
function Expand-Download([string] $Zip, [string] $Name) {
    $Folder = Join-Path $Downloads $Name
    if (-not (Test-Path $Folder)) {
        Expand-Archive -Path $Zip -DestinationPath $Folder
    }
    return $Folder
}

# Runs a program (not a PowerShell command) and stops if it fails
function Invoke-Program([scriptblock] $Command, [string] $Failure) {
    $Previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"      # programs write warnings to stderr; that is fine
    try { & $Command } finally { $ErrorActionPreference = $Previous }
    if ($LASTEXITCODE -ne 0) { throw $Failure }
}

# ----- Python headers and import library ----- #

Write-Step "Python 3.13 headers and library -> external\Python313"
$PythonTarget = Join-Path $External "Python313"
if (Test-Path (Join-Path $PythonTarget "libs\python313.lib")) {
    Write-Done
}
else {
    $PythonHome = $null
    try {
        $PreviousPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $PythonHome = (& py -3.13 -c "import sys; print(sys.base_prefix)" 2>$null | Select-Object -First 1)
    }
    catch { }
    finally { $ErrorActionPreference = $PreviousPreference }

    if (-not $PythonHome -or -not (Test-Path (Join-Path $PythonHome.Trim() "libs\python313.lib"))) {
        throw "Python 3.13 (64-bit) was not found. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this script again."
    }
    $PythonHome = $PythonHome.Trim()
    New-Item -ItemType Directory -Force -Path (Join-Path $PythonTarget "include"), (Join-Path $PythonTarget "libs") | Out-Null
    Copy-Item -Path (Join-Path $PythonHome "include\*") -Destination (Join-Path $PythonTarget "include") -Recurse -Force
    Copy-Item -Path (Join-Path $PythonHome "libs\*") -Destination (Join-Path $PythonTarget "libs") -Recurse -Force
    Write-Done "copied from $PythonHome"
}

# ----- Header-only libraries ----- #

Write-Step "pybind11 3.0.0 -> external\pybind11"
if (Test-Path (Join-Path $External "pybind11\embed.h")) {
    Write-Done
}
else {
    $Zip = Get-Download "https://github.com/pybind/pybind11/archive/refs/tags/v3.0.0.zip" "pybind11-3.0.0.zip"
    $Folder = Expand-Download $Zip "pybind11-3.0.0"
    Copy-Item -Path (Join-Path $Folder "pybind11-3.0.0\include\pybind11") -Destination $External -Recurse -Force
    Write-Done "done"
}

Write-Step "spdlog 1.15.3 -> external\spdlog"
if (Test-Path (Join-Path $External "spdlog\spdlog.h")) {
    Write-Done
}
else {
    $Zip = Get-Download "https://github.com/gabime/spdlog/archive/refs/tags/v1.15.3.zip" "spdlog-1.15.3.zip"
    $Folder = Expand-Download $Zip "spdlog-1.15.3"
    Copy-Item -Path (Join-Path $Folder "spdlog-1.15.3\include\spdlog") -Destination $External -Recurse -Force
    Write-Done "done"
}

Write-Step "nlohmann/json 3.12.0 -> external\json.hpp"
if (Test-Path (Join-Path $External "json.hpp")) {
    Write-Done
}
else {
    $File = Get-Download "https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp" "json-3.12.0.hpp"
    Copy-Item -Path $File -Destination (Join-Path $External "json.hpp")
    Write-Done "done"
}

Write-Step "RenderDoc API header -> external\renderdoc_app.h"
if (Test-Path (Join-Path $External "renderdoc_app.h")) {
    Write-Done
}
else {
    $File = Get-Download "https://raw.githubusercontent.com/baldurk/renderdoc/v1.x/renderdoc/api/app/renderdoc_app.h" "renderdoc_app.h"
    Copy-Item -Path $File -Destination (Join-Path $External "renderdoc_app.h")
    Write-Done "done"
}

# ----- The Python that MIA ships with ----- #

Write-Step "Embedded Python 3.13.5 -> build\python"
if (Test-Path (Join-Path $EmbeddedPython "python.exe")) {
    Write-Done
}
else {
    $Zip = Get-Download "https://www.python.org/ftp/python/3.13.5/python-3.13.5-embed-amd64.zip" "python-3.13.5-embed-amd64.zip"
    Expand-Archive -Path $Zip -DestinationPath $EmbeddedPython -Force
    Write-Done "done"
}

# MIA installs its Python packages into build\python\Lib\site-packages on its first start
$PathFile = Join-Path $EmbeddedPython "python313._pth"
$PathLines = @(Get-Content -Path $PathFile)
if ($PathLines -notcontains "Lib/site-packages") {
    Set-Content -Path $PathFile -Value ($PathLines + "Lib/site-packages") -Encoding Ascii
}
Copy-Item -Path (Join-Path $EmbeddedPython "python3.dll"), (Join-Path $EmbeddedPython "python313.dll") -Destination $Build -Force

$GetPip = Join-Path $EmbeddedPython "get-pip.py"
if (-not (Test-Path $GetPip)) {
    Copy-Item -Path (Get-Download "https://bootstrap.pypa.io/get-pip.py" "get-pip.py") -Destination $GetPip
}
Write-Done "python313._pth, DLLs and get-pip.py in place"

Write-Step "MIA's Python packages -> build\python\Lib\site-packages"
if (Test-Path (Join-Path $EmbeddedPython "Lib\site-packages\umap")) {
    Write-Done
}
else {
    $EmbeddedPythonExe = Join-Path $EmbeddedPython "python.exe"
    if (-not (Test-Path (Join-Path $EmbeddedPython "Lib\site-packages\pip"))) {
        Invoke-Program { & $EmbeddedPythonExe $GetPip --no-warn-script-location } "Installing pip into the embedded Python failed (see above)."
    }
    Write-Host "   installing the packages in build\python\requirements.txt (a few minutes)"
    Invoke-Program { & $EmbeddedPythonExe -m pip install --no-warn-script-location --requirement (Join-Path $EmbeddedPython "requirements.txt") } "Installing MIA's Python packages failed (see above)."
    Write-Done "done"
}

# ----- Qt ----- #

$QtPath = Join-Path $QtDirectory "6.9.1\msvc2022_64"
if ($SkipQt) {
    Write-Step "Qt skipped (-SkipQt)"
}
else {
    Write-Step "Qt 6.9.1 for MSVC 64-bit -> $QtPath"
    if (Test-Path (Join-Path $QtPath "bin\qmake.exe")) {
        Write-Done
    }
    else {
        Write-Host "   installing aqtinstall (a Qt downloader) into your Python 3.13"
        Invoke-Program { py -3.13 -m pip install --user --upgrade aqtinstall } "Installing aqtinstall failed (see above)."
        Write-Host "   downloading Qt (about 1 GB, this takes a while)"
        Invoke-Program { py -3.13 -m aqt install-qt windows desktop 6.9.1 win64_msvc2022_64 --outputdir $QtDirectory } "Installing Qt failed (see above)."
        Write-Done "done"
    }
}

# ----- Next steps ----- #

Write-Host ""
Write-Host "All set. Next, in Visual Studio (details in docs\building-with-visual-studio.md):" -ForegroundColor Cyan
Write-Host "  1. Extensions > Manage Extensions: install 'Qt Visual Studio Tools', restart Visual Studio."
Write-Host "  2. Extensions > Qt VS Tools > Qt Versions: add $QtPath\bin\qmake.exe and make it the default."
Write-Host "  3. File > Open > Project/Solution: multiscale-image-analysis.sln; choose Release and x64."
Write-Host "  4. Build > Build Solution, then Debug > Start Without Debugging."
